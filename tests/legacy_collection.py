"""Collect SOCRATES events and their original CelesTrak TLE lines."""
import argparse
from collections import Counter
import hashlib
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time

from lxml import html, etree
from types import SimpleNamespace
from requests import RequestException

# Frozen v4 comparator. No network transport, even when called outside tests.
requests = SimpleNamespace(get=None, RequestException=RequestException)
from sgp4.earth_gravity import wgs72
from sgp4.io import twoline2rv, verify_checksum

import sampling as sm
from sampling import BINS, pair
from train.paths import Paths, checked_name, read_config

MIN_RELATIVE_SPEED_KM_S = 1.0
TABLE = "https://celestrak.org/SOCRATES/table-socrates.php?"
SEEDS = TABLE + "NAME=,&ORDER=MAXPROB&MAX=5000"
TLE = "https://celestrak.org/NORAD/elements/gp.php?CATNR={}&FORMAT=TLE"


class CollectionError(RuntimeError):
    """The current request is incomplete. Resume from the last checkpoint."""


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False,
                                     mode='w', encoding='utf8') as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def publish_exclusive(src, dst):
    # Windows rename fails if dst exists. POSIX rename would overwrite it.
    if os.name == 'nt':
        os.rename(src, dst)
    else:
        os.link(src, dst)


def claim_holdout(marker, name):
    """Publish an fsynced owner without replacing an existing UTC day claim."""
    if marker.exists():
        if marker.read_text(encoding='utf8') != name:
            raise FileExistsError(marker)
        return
    fd, tmp_name = tempfile.mkstemp(dir=marker.parent, suffix='.tmp')
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(name.encode('utf8'))
            f.flush()
            os.fsync(f.fileno())
        try:
            publish_exclusive(tmp, marker)
        except FileExistsError:
            if marker.read_text(encoding='utf8') != name:
                raise
    finally:
        tmp.unlink(missing_ok=True)


def parse_page(text, requested=None):
    """Validate the two header rows and paired body rows before accepting a page."""
    try:
        doc = html.fromstring(text)
    except (etree.ParserError, ValueError) as exc:
        raise CollectionError('Invalid HTML') from exc

    def cells(row, tag):
        return [' '.join(' '.join(c.itertext()).split()) for c in row.findall(tag)]

    tables = []
    for table in doc.xpath('//table'):
        rows = table.xpath('./tr|./thead/tr|./tbody/tr')
        if len(rows) < 2:
            continue
        top, bottom = (cells(row, 'th') for row in rows[:2])
        if (top[1:7] == ['NORAD Catalog Number', 'Name [Ops Status]', 'Days Since Epoch',
                         'TCA (UTC)', 'Min Range (km)', 'Relative Speed (km/sec)']
                and bottom[:1] == ['Max Probability']):
            # The live site repeats both header rows every ten events.
            body = []
            for index in range(2, len(rows), 2):
                group = rows[index:index+2]
                if [cells(r, 'th') for r in group] != [top, bottom]:
                    body.extend(group)
            tables.append((body, len(top)))
    if len(tables) != 1:
        raise CollectionError('Expected one SOCRATES table with matching headers')
    rows, width = tables[0]
    count = re.search(r'(\d[\d,]*)\s+records? found', doc.text_content(), re.I)
    if len(rows) % 2 or (count and int(count[1].replace(',', '')) != len(rows) // 2):
        raise CollectionError('Incomplete SOCRATES page')
    events = []
    for i in range(0, len(rows), 2):
        first, second = rows[i:i+2]
        a, b = cells(first, 'td'), cells(second, 'td')
        if len(a) != width or len(b) != width-1 or first.findall('td')[4].get('rowspan') != '2':
            raise CollectionError(f'Invalid paired columns at event {i//2+1}')
        ids = [a[1], b[1]]
        if any(not re.fullmatch('[0-9]{1,9}', sid) or not int(sid) for sid in ids):
            raise CollectionError(f'Invalid NORAD numbers {ids}')
        ids = [str(int(sid)) for sid in ids]
        if ids[0] == ids[1] or (requested and requested not in ids) or not a[2] or not b[2]:
            raise CollectionError(f'Inconsistent SOCRATES pair {ids}')
        try:
            datetime.strptime(a[4], '%Y-%m-%d %H:%M:%S.%f')
            pc = float(b[4])
            if not 0 <= pc <= 1:
                raise ValueError
        except ValueError as exc:
            raise CollectionError(f'Invalid TCA or Pc at event {i//2+1}') from exc
        try:
            speed = float(a[6])
            if not math.isfinite(speed) or speed < 0:
                raise ValueError
        except ValueError as exc:
            raise CollectionError(f'Invalid relative speed at event {i//2+1}') from exc
        events.append(dict(norad_id_1=ids[0], norad_id_2=ids[1], sat_name_1=a[2],
                           sat_name_2=b[2], TCA=a[4], Pc_gt=pc, raw_pc=b[4], relative_speed_km_s=speed))
    return events


def validate_tle(lines, sid):
    if (len(lines) != 2 or any(len(line) != 69 or not line.startswith(f'{n} ')
                                or not line[-1].isdigit() for n, line in enumerate(lines, 1))):
        raise CollectionError(f'Malformed TLE for {sid}')
    try:
        verify_checksum(*lines)
        sat = twoline2rv(*lines, wgs72)
        if sat.satnum != int(sid) or lines[0][2:7] != lines[1][2:7]:
            raise CollectionError(f'TLE identity mismatch for {sid}')
        if not (0 <= sat.ecco < 1 and sat.no_kozai > 0 and not sat.error):
            raise ValueError('invalid orbit')
    except (ValueError, ArithmeticError, IndexError, TypeError) as exc:
        raise CollectionError(f'Invalid TLE for {sid}: {exc}') from exc
    return lines


def retry_delay(value):
    if not value:
        return 0
    if value.isdecimal():
        return int(value)
    try:
        return max(0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return 0


def digest(data):
    if not isinstance(data, bytes):
        data = json.dumps(data, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def split(at):
    if at < sm.time_utc('2027-01-01'):
        return 'train'
    return 'validation' if at < sm.time_utc('2027-02-01') else 'test'


def verified(path):
    obj = json.loads(path.read_bytes())
    if obj.pop('sha256', None) != digest(obj):
        raise ValueError(f'Invalid digest: {path}')
    return obj


def publish(path, data, verify_only=False):
    if verify_only or path.exists():
        if digest(json.loads(path.read_bytes())) != digest(data):
            raise FileExistsError(f'Refusing to overwrite {path}')
    else:
        write_json(path, data)


DEFAULTS = dict(min_samples_per_bin=30, batch_size=4, max_iterations=8, max_results_per_query=100,
                http_budget=16, expansion_budget=2, seed=42)


class DataCollectionPipeline:
    def __init__(self, config, holdout=False, clock=None):
        self.raw_dir = Paths.from_config(config).raw
        self.now = clock or (lambda: datetime.now(timezone.utc))
        cfg = config.get('data_collection', config)
        options = {key: cfg.get(key, value) for key, value in DEFAULTS.items()}
        if any(type(v) is not int or v < 0 for v in options.values()):
            raise ValueError('Expected non-negative integer collection settings')
        self.settings = dict(version=4, raw=str(self.raw_dir.resolve()), holdout=holdout, **options)
        self.checkpoint = None
        self.stage = 'initial'
        self.requests = []
        self.stats = Counter(norad_filtered=0, speed_filtered=0, pc_filtered=0, duplicates=0,
                             requests=0, expansion_requests=0, received=0)
        self.layers = [Counter() for _ in BINS]
        self.next_request = 0
        self.iteration = self.stale = 0
        self.pending, self.reserve, self.queried = [], [], []
        self.seed_pool = set()
        self.all_data, self.audit, self.failures = [], [], []
        self.tle_cache, self.fetched, self.unavailable = {}, {}, {}
        self.history, self.selected, self.active = [], [], None
        self.quota = [0]*len(BINS)
        self.stop_reason = ''
        self.name = ''
        self.anchors = sm.Anchors([])

    def _get_with_retry(self, url):
        for attempt in range(3):
            expanding = url.startswith(TABLE) and url != SEEDS
            if self.stats['requests'] >= self.settings['http_budget'] or (
                    expanding and self.stats['expansion_requests'] >= self.settings['expansion_budget']):
                raise CollectionError(f'Budget reached: {url}')
            wait = self.next_request - time.time()
            if wait > 60:
                raise CollectionError(f'Cooldown in effect for {wait:.0f}s')
            if wait > 0:
                time.sleep(wait)
            if self.checkpoint:
                self._check_boundary()
            self.next_request = time.time() + 14
            self.stats['requests'] += 1
            self.stats['expansion_requests'] += int(expanding)
            request = dict(url=url, started=self.now().isoformat())
            self.requests.append(request)
            if self.checkpoint:
                self._save()
            try:
                resp = requests.get(url, timeout=(10, 30), allow_redirects=False)
            except requests.RequestException as exc:
                reason = type(exc).__name__
            else:
                code = resp.status_code
                raw = resp.content if isinstance(resp.content, bytes) else resp.text.encode()
                request.update(status=code, received=self.now().isoformat(), sha256=digest(raw))
                if code == 200 or (code == 404 and url.endswith('&FORMAT=TLE')
                                   and resp.text.strip().lower().rstrip('.') == 'no gp data found'):
                    return resp
                reason = f'HTTP {code}'
                delay = retry_delay(resp.headers.get('Retry-After'))
                if code == 403:
                    delay = max(delay, 7200)
                self.next_request = max(self.next_request, time.time() + delay)
                if code != 429 and not 500 <= code < 600:
                    self.stats[reason] += 1
                    raise CollectionError(f'{reason}: {url}')
            request['error'] = reason
            self.stats[reason] += 1
            self.next_request = max(self.next_request, time.time() + 15 * 2**attempt)
            if attempt == 2 or self.next_request - time.time() > 60:
                raise CollectionError(f'{reason}: {url}')

    def fetch_tle(self, norad_id):
        sid = str(norad_id)
        if sid in self.tle_cache:
            return self.tle_cache[sid]
        if int(sid) > 339999:
            self.unavailable[sid] = 'not representable in TLE'
            return None
        text = self._get_with_retry(TLE.format(sid)).text
        if text.strip().lower().rstrip('.') == 'no gp data found':
            self.unavailable[sid] = 'no GP data found'
            return None
        lines = [line for line in text.splitlines() if line.strip()]
        if len(lines) == 3 and not lines[0].startswith(('1 ', '2 ')):
            lines = lines[1:]
        self.tle_cache[sid] = validate_tle(lines, sid)
        self.fetched[sid] = self.requests[-1]["received"]
        return lines

    def get_bin_for_probability(self, pc):
        index = sm.layer(float(pc))
        return BINS[index] if index is not None else None

    def _eligible(self, item):
        return sm.layer(item['Pc_gt']) is not None

    def _accept(self, events):
        received = self.requests[-1]['received'] if self.requests else self.now().isoformat()
        self.stats['received'] += len(events)
        self.stats['empty_pages'] += int(not events)
        for row, item in enumerate(events, 1):
            i = sm.layer(item['Pc_gt'])
            e = dict(item, layer=i, received=received,
                     snapshot=f'{self.name}:{len(self.requests):06d}:{row:06d}')
            counts = self.layers[i] if i is not None else Counter()
            counts['received'] += 1
            if any(len(sid) > 5 for sid in pair(e)):
                reason = 'norad_filtered'
            elif e['relative_speed_km_s'] < MIN_RELATIVE_SPEED_KM_S:
                reason = 'speed_filtered'
            elif i is None:
                reason = 'pc_filtered'
            elif sm.time_utc(e['TCA']) <= sm.time_utc(received):
                reason = 'expired'
            else:
                e['id'], new = self.anchors.assign(e)
                if new:
                    counts['candidates'] += 1
                    self.all_data.append(e)
                    self.seed_pool.update(pair(e))
                    continue
                reason = 'duplicates'
            counts[reason] += 1
            self.stats[reason] += 1
            self.audit.append(dict(e, reason=reason))

    def initialize_seed_pool(self):
        self._accept(parse_page(self._get_with_retry(SEEDS).text)[:5000])

    def _history(self):
        """Only committed manifests from this or earlier splits may contribute anchors."""
        roots = [self.raw_dir / '.collection']
        if self.split != 'train':
            roots.append(self.raw_dir / '.holdout' / '.collection')
        entries, known, sources = [], set(), {}
        # index.json is the commit marker. A raw output may already exist when
        # publication fails, so check unfinished runs before scanning legacy files.
        for path in (p for root in roots for p in root.glob('*/checkpoint.json')):
            if path == self.checkpoint or path.with_name('index.json').exists():
                continue
            pending = json.loads(path.read_bytes())
            if pending.get('settings', {}).get('version', 0) < 4:
                continue
            pending = verified(path)
            # Quarantine may move this raw file while a later split is
            # suspended. It must never become a frozen legacy dependency.
            if pending['split'] == 'train':
                known.add(self.raw_dir / pending['output'])
            if pending['split'] == self.split and pending['stage'] != 'quarantine':
                if self.settings['holdout'] and pending['stage'] == 'initial' and not pending['requests']:
                    day = sm.time_utc(pending['started']).date()
                    marker = path.parent.parent / f'holdout-{day}.txt'
                    # A concurrent loser cannot own a request and must not
                    # prevent the batch named in the atomic marker resuming.
                    if marker.exists():
                        owner = checked_name(marker.read_text(encoding='utf8'))
                        if owner != pending['name'] and (marker.parent/owner/'checkpoint.json').exists():
                            continue
                raise ValueError(f"Uncommitted batch: resume with --resume {path.parent.name}")
        for path in (p for root in roots for p in root.glob('*/index.json')):
            if path.parent == self.checkpoint.parent:
                continue
            index = json.loads(path.read_bytes())
            if self.split == 'train' and index['split'] != 'train':
                raise ValueError('Non-training index in training directory')
            if index['split'] == 'test' and self.split == 'validation':
                continue
            index = verified(path)
            start = sm.time_utc(index['started'])
            if split(start) != index['split'] or start > sm.time_utc(self.started):
                raise ValueError(f'Inconsistent batch order: {path}')
            target = self.raw_dir / index['output']
            if digest(target.read_bytes()) != index['output_sha256']:
                raise ValueError(f'Changed output: {target}')
            known.add(target)
            sources[str(path)] = digest(path.read_bytes())
            entries.append((index['started'], index['events']))
        current = self.raw_dir / self.output
        legacy = {p.name: digest(p.read_bytes()) for p in
                  self.raw_dir.glob('collected_tle_datas_*.json') if p not in known and p != current}
        return dict(version=1, sources=sources, unknown_time=legacy,
                    anchors=[e for _, batch in sorted(entries) for e in batch])

    def _save(self, error=None):
        skip = {'raw_dir', 'checkpoint', 'now', 'anchors', 'seed_pool', 'tle_cache',
                'all_data', 'history', 'frozen'}
        state = {k: v for k, v in vars(self).items() if k not in skip}
        state.update(seeds=sorted(self.seed_pool), tle=self.tle_cache, events=self.all_data, error=error)
        write_json(self.checkpoint, dict(state, sha256=digest(state)))

    def _restore(self):
        state = verified(self.checkpoint)
        if state['settings'] != self.settings or state['name'] != self.name:
            raise ValueError('Checkpoint configuration mismatch')
        self.seed_pool = set(state.pop('seeds'))
        self.all_data = state.pop('events')
        self.tle_cache = state.pop('tle')
        state.pop('error')
        vars(self).update(state)
        self.stats = Counter(self.stats)
        self.layers = list(map(Counter, self.layers))
        for sid, lines in self.tle_cache.items():
            validate_tle(lines, sid)
        self.frozen = verified(self.checkpoint.with_name('history.json'))
        if digest(self.frozen) != self.history_sha256:
            raise ValueError('Frozen index mismatch')
        # A crash between the index commit and the final checkpoint leaves
        # "publish" on disk. Later batches or UTC boundaries no longer matter.
        committed = self.stage == 'done' or self.checkpoint.with_name('index.json').exists()
        if committed:
            if self.stage not in ('publish', 'done'):
                raise ValueError('Unexpected committed index for unfinished checkpoint')
        else:
            self._check_boundary()
            if self._history() != self.frozen:
                raise ValueError('Collection history changed')
        self.anchors = sm.Anchors(self.frozen['anchors'])
        for e in self.all_data:
            if self.stage in ('publish', 'done') and e.get('status') in ('invalid_time', 'propagation'):
                continue
            if self.anchors.assign(e) != (e['id'], True):
                raise ValueError('Invalid event anchor')
        return committed

    def _seeds(self):
        planned = sm.schedule(self.all_data, self.quota, self.history)
        excluded = set(self.queried + self.reserve + self.pending)
        return list(dict.fromkeys(s for e in planned for s in sm.ordered(e) if s not in excluded))

    def _start_tle(self, reason):
        self.stop_reason = reason
        if self.split == 'train':
            self.quota = sm.allocate(self.gaps, self.all_data, self.settings['batch_size'])
        self.stage = 'tle'

    def _expand(self):
        if self.stats['expansion_requests'] >= self.settings['expansion_budget']:
            self._start_tle('expansion_budget')
        elif self.pending:
            sid = self.pending[0]
            limit = self.settings['max_results_per_query']
            url = TABLE + f'CATNR={sid},&ORDER=MAXPROB&MAX={limit}'
            self._accept(parse_page(self._get_with_retry(url).text, sid)[:limit])
            self.queried.append(self.pending.pop(0))
        elif self.iteration >= self.settings['max_iterations']:
            self._start_tle('max_iterations')
        else:
            self.stale = self.stale+1 if len(self.all_data)-self.round_start < 10 else 0
            self.pending = self._seeds()
            if len(self.pending) < 10 or self.stale >= 2:
                self.pending.extend(self.reserve[:20])
                del self.reserve[:20]
            if self.pending:
                self.iteration += 1
                self.round_start = len(self.all_data)
            else:
                self._start_tle('exhausted')

    def _evaluate(self):
        for e in self.all_data:
            if 'status' in e:
                continue
            if any(s in self.unavailable for s in pair(e)):
                e['status'] = 'missing_tle'
            elif all(s in self.tle_cache for s in pair(e)):
                try:
                    e.update(sm.features(e, self.tle_cache, self.fetched))
                    e['status'] = 'valid'
                except (ArithmeticError, ValueError, KeyError) as exc:
                    e['status'] = 'invalid_time' if str(exc) == 'invalid_time' else 'propagation'
            if 'status' in e:
                self.layers[e['layer']][e['status']] += 1

    def _finalize_anchors(self):
        """Replay affected pairs after both TLE times are known.

        A discovery anchor can expire during retrieval. Its other snapshots
        share the same cached TLEs but may have later TCAs or newer cutoffs.
        Resolve these before selection, without scheduling the pair again.
        """
        failed = {tuple(sm.ordered(e)) for e in self.all_data
                  if e.get('status') in ('invalid_time', 'propagation')}
        retries = [e for e in self.audit if e['reason'] == 'duplicates'
                   and tuple(sm.ordered(e)) in failed]
        if not retries:
            return
        anchors = sm.Anchors(self.frozen['anchors'])
        rows = [e for e in self.all_data if tuple(sm.ordered(e)) in failed]
        self.all_data = [e for e in self.all_data if tuple(sm.ordered(e)) not in failed]
        self.audit = [e for e in self.audit if e['reason'] != 'duplicates'
                      or tuple(sm.ordered(e)) not in failed]
        for e in rows:
            counts = self.layers[e['layer']]
            counts['candidates'] -= 1
            counts[e['status']] -= 1
        for e in retries:
            self.layers[e['layer']]['duplicates'] -= 1
            self.stats['duplicates'] -= 1
        promoted = set()
        for e in sorted(rows + retries, key=lambda item: item['snapshot']):
            counts = self.layers[e['layer']]
            previous_id = e['id']
            try:
                features = sm.features(e, self.tle_cache, self.fetched)
            except (ValueError, ArithmeticError, KeyError) as exc:
                reason = 'invalid_time' if str(exc) == 'invalid_time' else 'propagation'
                if e.get('reason') == 'duplicates':
                    counts['duplicates'] += 1
                    self.stats['duplicates'] += 1
                    self.audit.append(dict(e, status=reason))
                    continue
                counts[reason] += 1
                counts['candidates'] += 1
                self.all_data.append(dict(e, status=reason))
                continue
            e['id'], new = anchors.assign(e)
            if not new:
                counts['duplicates'] += 1
                self.stats['duplicates'] += 1
                self.audit.append(dict(e, reason='duplicates'))
                continue
            if e.pop('reason', None) == 'duplicates':
                promoted.add(previous_id)
            counts['candidates'] += 1
            counts['valid'] += 1
            self.all_data.append(dict(e, status='valid', **features))
        self.all_data.sort(key=lambda e: e['snapshot'])
        if promoted and self.split == 'train':
            # Correct which layers were discovered. Keep unrelated missing
            # or failed encounters in place so their quotas are not recycled.
            candidates = [e for e in self.all_data if e['id'] not in promoted or e.get('status') == 'valid']
            self.quota = sm.allocate(self.gaps, candidates, self.settings['batch_size'])

    def _next_pair(self):
        if self.split != 'train':
            return min((e for e in self.all_data if 'status' not in e),
                       key=lambda e: sm.fingerprint(e, self.settings['seed']), default=None)
        # Recreate the lazy scheduler from the decisions recorded before each pair.
        valid, unavailable = Counter(), set()
        queue = sm.schedule(self.all_data, self.quota, self.history, valid, unavailable)
        counts = [c['valid'] for c in self.layers]
        for step in self.decisions + [dict(valid=counts, missing=list(self.unavailable))]:
            valid.clear()
            valid.update(dict(enumerate(step['valid'])))
            unavailable.update(step['missing'])
            e = next(queue, None)
            if 'id' not in step:
                if e is not None:
                    self.decisions.append(dict(step, id=e['id']))
                return e
            if not e or e['id'] != step['id']:
                raise ValueError('Scheduler replay mismatch')

    def _step(self):
        if self.stage == 'initial':
            if self.split == 'train' and not min(sum(self.gaps), self.settings['batch_size']):
                self._start_tle('sufficient')
                return
            self.initialize_seed_pool()
            if not self.all_data or self.split != 'train':
                self._start_tle('empty' if not self.all_data else 'holdout')
                return
            self.quota = sm.allocate(self.gaps, self.all_data, self.settings['batch_size'])
            seeds = self._seeds()
            self.pending, self.reserve = seeds[:30], seeds[30:]
            self.round_start = len(self.all_data)
            self.iteration = 1
            self.stage = 'expand'
            if not self.settings['max_iterations']:
                self._start_tle('max_iterations')
        elif self.stage == 'expand':
            self._expand()
        elif self.stage == 'tle':
            self._evaluate()
            if self.active is None:
                event = self._next_pair()
                if event is None:
                    self._finish()
                    return
                self.active = sm.ordered(event)
            needed = [s for s in self.active if s not in self.tle_cache]
            if needed and not any(s in self.unavailable for s in self.active):
                self.fetch_tle(needed[0])
            else:
                self.active = None
        else:
            raise ValueError(f'Unexpected stage {self.stage}')

    def _finish(self):
        self._evaluate()
        self._finalize_anchors()
        pool = [e for e in self.all_data if e.get('status') == 'valid']
        if self.split == 'train':
            choices = sm.select(pool, self.quota, self.history, self.settings['seed'])
        else:
            choices = [dict(e, method='holdout') for e in pool]
        self.selected = [e['id'] for e in choices]
        for e in choices:
            self.layers[e['layer']]['written'] += 1
        self.methods = {e['id']: e['method'] for e in choices}
        self.stage = 'publish'

    def _report(self, pool):
        rows = []
        for i, counts in enumerate(self.layers):
            n = counts['written']
            unprocessed = counts['candidates']-sum(counts[k] for k in
                                                   ('missing_tle','valid','propagation','invalid_time'))
            row = dict(counts, bounds=list(BINS[i]), pending=unprocessed, written=n)
            if self.split == 'train':
                reason = None
                if self.gaps[i] > n:
                    if not counts['candidates']:
                        reason = 'not_discovered'
                    elif n >= self.quota[i]:
                        reason = 'batch_quota'
                    elif unprocessed:
                        reason = 'http_budget' if self.stop_reason == 'http_budget' else 'pair_limit'
                    else:
                        reason = 'insufficient_valid'
                row.update(gap_before=self.gaps[i], quota=self.quota[i],
                           remaining=self.gaps[i]-n, reason=reason)
            rows.append(row)
        return dict(started=self.started, split=self.split, counts=self.stats, stop_reason=self.stop_reason,
                    iteration=self.iteration, queried=len(self.queried), unique=len(self.all_data),
                    filtered=self.stats['pc_filtered'], missing_tle=sum(c['missing_tle'] for c in self.layers),
                    unavailable=self.unavailable, failures=self.failures, written=len(self.selected),
                    bins=rows, requests=self.requests, pending_expansion=self.pending,
                    pending_tle=sorted({s for e in self.all_data if 'status' not in e
                                        for s in pair(e) if s not in self.tle_cache}),
                    comparison=sm.compare(pool, self.quota, self.history, self.settings['seed'])
                    if self.split == 'train' else None)

    def _output(self, pool):
        by_id = {e['id']: e for e in pool}
        output = []
        for key in self.selected:
            e = by_id[key]
            a, b = pair(e)
            output.append(dict(TCA=e['TCA'], pc_gt=e['raw_pc'], sat_1_name=e['sat_name_1'],
                               sat_1=self.tle_cache[a], sat_2_name=e['sat_name_2'], sat_2=self.tle_cache[b]))
        return output

    def _publish(self, verify_only=False):
        run = self.checkpoint.parent
        pool = [e for e in self.all_data if e.get('status') == 'valid']
        output = self._output(pool)
        target = self.raw_dir / self.output
        report = self._report(pool)
        publish(run / 'report.json', report, verify_only)
        if not verify_only:
            self._check_boundary()
        publish(target, output, verify_only)
        events = [dict(e, method=self.methods.get(e['id']), weight=int(e['id'] in self.methods),
                       fetched=[self.fetched[s] for s in e['ids']]) for e in pool]
        index = dict(version=1, started=self.started, split=self.split, output=self.output,
                     output_sha256=digest(target.read_bytes()), history_sha256=self.history_sha256,
                     events=events, selected=self.selected)
        index['sha256'] = digest(index)
        if not verify_only:
            self._check_boundary()
        publish(run / 'index.json', index, verify_only)
        if self.stage != 'done':
            self.stage = 'done'
            self._save()
        print(f"{target}: {len(output)} written, {self.stats['requests']} requests, {self.stop_reason}")
        return output

    def _check_boundary(self):
        if self.stage != 'done' and self.split != split(self.now()):
            target = self.raw_dir / self.output
            if self.stage == 'publish' and target.exists():
                pool = [e for e in self.all_data if e.get('status') == 'valid']
                publish(target, self._output(pool), verify_only=True)
                isolated = self.checkpoint.with_name('quarantined_output.json')
                if isolated.exists():
                    raise FileExistsError(isolated)
                target.rename(isolated)
            self.stage = 'quarantine'
            self._save('UTC split boundary crossed')
            raise ValueError('UTC split boundary crossed, batch quarantined')

    def collect(self, timestamp=None, resume=False):
        if resume and not timestamp:
            raise ValueError('Specify the run name to resume')
        now = self.now()
        self.name = checked_name(timestamp or now.strftime('%Y%m%d-%H%M%S'))
        base = self.raw_dir / '.holdout' if self.settings['holdout'] else self.raw_dir
        run = base / '.collection' / self.name
        self.checkpoint = run / 'checkpoint.json'
        print(f'Checkpoint: {self.checkpoint}', flush=True)
        committed = False
        if resume:
            committed = self._restore()
        else:
            self.started, self.split = now.isoformat(), split(now)
            if self.settings['holdout'] != (self.split != 'train'):
                raise ValueError(f'Wrong entry point for UTC {self.split} period')
            out = Path(f'collected_tle_datas_{self.name}.json')
            if self.split != 'train':
                out = Path('.holdout') / self.split / out
            self.output = out.as_posix()
            if (self.raw_dir / out).exists() or self.stage != 'initial':
                raise FileExistsError(out)
            if self.settings['holdout']:
                marker = run.parent / f'holdout-{now.date()}.txt'
                if marker.exists():
                    raise FileExistsError(marker)
            self.frozen = self._history()
            self.history_sha256 = digest(self.frozen)
            self.anchors = sm.Anchors(self.frozen['anchors'])
            # A failure writing the initial files cannot consume the day's
            # holdout. No HTTP call can have occurred before the checkpoint.
            retry_init = self.settings['holdout'] and run.is_dir() and all(
                p.name == 'history.json' for p in run.iterdir())
            run.mkdir(parents=True, exist_ok=retry_init)
            write_json(run / 'history.json', dict(self.frozen, sha256=self.history_sha256))
            self.decisions = []
            self.gaps = [0]*len(BINS)
        if self.split == 'train':
            self.history = [e for e in self.frozen['anchors'] if e['weight']]
            counts = Counter(e['layer'] for e in self.history)
            self.gaps = [max(0, self.settings['min_samples_per_bin']-counts[i]) for i in range(len(BINS))]
        if not resume:
            self._save()
        if committed:
            return self._publish(verify_only=True)
        if self.settings['holdout']:
            marker = run.parent / f'holdout-{sm.time_utc(self.started).date()}.txt'
            claim_holdout(marker, self.name)
        while self.stage not in ('publish', 'done'):
            self._check_boundary()
            if self.stats['requests'] >= self.settings['http_budget']:
                if self.stage != 'tle':
                    self._start_tle('http_budget')
                self.stop_reason = 'http_budget'
                self._finish()
            else:
                try:
                    self._step()
                except CollectionError as exc:
                    self.stats['interruptions'] += 1
                    self.failures.append(dict(stage=self.stage, iteration=self.iteration, reason=str(exc)))
                    self._save(str(exc))
                    if self.stats['requests'] >= self.settings['http_budget'] or (
                            self.stage == 'expand' and self.stats['expansion_requests']
                            >= self.settings['expansion_budget']):
                        continue
                    raise
            self._save()
        self._check_boundary()
        return self._publish()


