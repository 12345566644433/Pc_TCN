"""Collect SOCRATES events and their original CelesTrak TLE lines."""

import argparse
from collections import Counter
import hashlib
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import os
from pathlib import Path
import re
import tempfile
import time

import sgp4
import socrates as so
from socrates import parse_page, CollectionError
import requests

import sampling as sm
from sampling import BINS, pair
from train.paths import checked_name, read_config

MIN_RELATIVE_SPEED_KM_S = 1.0
TABLE = "https://celestrak.org/SOCRATES/table-socrates.php?"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix='.tmp', delete=False, mode='w', encoding='utf8'
    ) as f:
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


DEFAULTS = dict(
    min_samples_per_bin=30,
    batch_size=4,
    max_iterations=8,
    max_results_per_query=100,
    http_budget=16,
    expansion_budget=2,
    seed=42,
    report_limit=1000,
    max_time_ms=1,
    max_distance_m=1,
    max_speed_m_s=1,
)


class DataCollectionPipeline:
    def __init__(self, config, holdout=False, clock=None):
        cfg = config.get('data_collection', config)
        self.raw_dir = Path(
            cfg.get('root', Path(config.get('paths', {}).get('raw', 'data')) / 'socrates_v5')
        )
        self.now = clock or (lambda: datetime.now(timezone.utc))
        options = {key: cfg.get(key, value) for key, value in DEFAULTS.items()}
        if any(type(v) is not int or v < 0 for v in options.values()):
            raise ValueError('Expected non-negative integer collection settings')
        if not all(1 <= options[k] <= 1000 for k in ('report_limit', 'max_results_per_query')):
            raise ValueError('Invalid report limits')
        self.settings = dict(
            version=5,
            parser=so.PARSER_VERSION,
            sgp4=sgp4.__version__,
            frame='TEME',
            gravity='WGS72',
            root=str(self.raw_dir.resolve()),
            holdout=holdout,
            **options,
        )
        self.seeds_url = TABLE + f"NAME=,&ORDER=MAXPROB&MAX={options['report_limit']}"
        self.checkpoint = None
        self.stage = 'initial'
        self.requests, self.pages, self.failures = [], [], []
        self.stats = Counter(requests=0, expansion_requests=0)
        self.next_request = 0
        self.iteration = self.stale = 0
        self.pending, self.reserve, self.queried = [], [], []
        self.all_data, self.audit, self.history = [], [], []
        self.quota = [0] * len(BINS)
        self.report_version = None
        self.cache = {}
        self.round_layers = []
        self.stop_reason = ''
        self.name = ''

    def _save(self, error=None):
        omit = {'raw_dir', 'now', 'checkpoint', 'frozen', 'history', 'work', 'destination'}
        state = {k: v for k, v in vars(self).items() if k not in omit}
        state['error'] = error
        write_json(self.checkpoint, dict(state, sha256=digest(state)))

    def _check_boundary(self):
        if self.stage == 'quarantine' or self.split != split(self.now()):
            self.stage = 'quarantine'
            self._save('UTC split boundary crossed')
            raise ValueError('UTC split boundary crossed, batch quarantined')

    def _remaining(self):
        return self.settings['http_budget'] - len(self.requests)

    def _fetch(self, url):
        for attempt in range(3):
            expanding = self.stage == 'expand'
            if self._remaining() <= int(self.stage != 'seal') or (
                expanding and self.stats['expansion_requests'] >= self.settings['expansion_budget']
            ):
                raise CollectionError('budget')
            wait = self.next_request - time.time()
            if wait > 60:
                raise CollectionError('cooldown')
            if wait > 0:
                time.sleep(wait)
            self._check_boundary()
            request = dict(url=url, started=self.now().isoformat(), stage=self.stage)
            self.stats['requests'] += 1
            self.stats['expansion_requests'] += int(expanding)
            self.requests.append(request)
            self.next_request = time.time() + 14
            self._save()
            try:
                resp = requests.get(url, timeout=(10, 30), allow_redirects=False)
            except requests.RequestException as exc:
                reason = type(exc).__name__
            else:
                code = resp.status_code
                raw = resp.content
                key = so.sha(raw)
                request.update(status=code, received=self.now().isoformat(), sha256=key)
                path = self.work / 'raw' / key
                path.write_bytes(raw)
                if code == 200 or (code == 404 and self.stage == 'tle'):
                    return raw
                reason = f'HTTP {code}'
                delay = retry_delay(resp.headers.get('Retry-After'))
                if code == 403:
                    delay = max(delay, 7200)
                self.next_request = max(self.next_request, time.time() + delay)
                if code != 429 and not 500 <= code < 600:
                    raise CollectionError(reason)
            request['error'] = reason
            self.next_request = max(self.next_request, time.time() + 15 * 2**attempt)
            if attempt == 2 or self.next_request - time.time() > 60:
                raise CollectionError(reason)

    def _page(self, sid=None):
        limit = self.settings['max_results_per_query' if sid else 'report_limit']
        url = TABLE + f'CATNR={sid},&ORDER=MAXPROB&MAX={limit}' if sid else self.seeds_url
        try:
            text = self._fetch(url).decode('utf-8-sig')
        except UnicodeDecodeError as exc:
            raise CollectionError('invalid page encoding') from exc
        req = self.requests[-1]
        try:
            version = so.version(text)
        except CollectionError:
            self.stop_reason = 'version_unknown'
            self._finish(False)
            return
        req['version'] = version
        if self.report_version is None:
            self.report_version = version
        if version != self.report_version:
            self.stop_reason = 'report_changed'
            self._finish(False)
            return
        events = parse_page(text, sid)
        if self.stage == 'seal':
            self._finish(True)
            return
        declared = re.search(r'(\d[\d,]*)\s+records? found', text, re.I)
        goal = limit if sid else 5000
        self.pages.append(
            dict(
                request=len(self.requests) - 1,
                order='MAXPROB',
                target=goal,
                limit=limit,
                declared=int(declared[1].replace(',', '')) if declared else None,
                parsed=len(events),
                used=min(limit, len(events)),
                satellite=sid,
                truncation=(
                    'service_limit' if goal > limit else 'short_page' if len(events) < limit else None
                ),
            )
        )
        for item in events[:limit]:
            idx = sm.layer(item['Pc_gt'])
            event = dict(
                item,
                layer=idx,
                received=req['received'],
                page=len(self.requests) - 1,
                snapshot=f"{len(self.requests):06d}:{item['row']:06d}:{req['sha256']}",
            )
            if any(len(s) > 5 for s in pair(event)):
                reason = 'norad_filtered'
            elif event['relative_speed_km_s'] < MIN_RELATIVE_SPEED_KM_S:
                reason = 'speed_filtered'
            elif idx is None:
                reason = 'pc_filtered'
            elif sm.time_utc(event['TCA']) <= sm.time_utc(req['received']):
                reason = 'expired'
            elif not event['source']:
                reason = 'invalid_source'
            else:
                event['id'] = event['snapshot']
                self.all_data.append(event)
                continue
            self.audit.append(dict(event, status=reason))
        self.quota = sm.allocate(self.gaps, self.all_data, self.settings['batch_size'])

    def _seeds(self):
        planned = sm.schedule(self.all_data, self.quota, self.history)
        excluded = set(self.queried + self.reserve + self.pending)
        return list(dict.fromkeys(s for e in planned for s in sm.ordered(e) if s not in excluded))

    def _start_tle(self, reason):
        self.stop_reason = reason
        self.stage = 'tle'

    def _expand(self):
        if (
            self.stats['expansion_requests'] >= self.settings['expansion_budget']
            or self._remaining() <= 2
        ):
            self._start_tle('expansion_budget')
        elif self.pending:
            self._page(self.pending[0])
            self.queried.append(self.pending.pop(0))
        elif self.iteration >= self.settings['max_iterations']:
            self._start_tle('max_iterations')
        else:
            self.stale = self.stale + 1 if len(self.all_data) - self.round_start < 10 else 0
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
        anchors = sm.Anchors(self.frozen['anchors'])
        for e in self.all_data:
            if e.get('status') in ('valid', 'duplicates'):
                e['id'], new = anchors.assign(e)
                e['status'] = 'valid' if new else 'duplicates'

    def _next_pair(self):
        waiting = [e for e in self.all_data if 'status' not in e]
        if self.split != 'train':
            return min(waiting, key=lambda e: sm.fingerprint(e, self.settings['seed']), default=None)
        counts = Counter(e['layer'] for e in self.all_data if e.get('status') == 'valid')
        used = [dict(ids=url.split('CATNR=')[1].split('&')[0].split(',')) for url in self.cache]
        layers = {e['layer'] for e in waiting if counts[e['layer']] < 2 * self.quota[e['layer']]}
        unmet = {i for i in layers if counts[i] < self.quota[i]}
        active = unmet or layers
        if not active:
            return None
        self.round_layers = [i for i in self.round_layers if i in active]
        if not self.round_layers:
            self.round_layers = sorted(active, key=lambda i: (counts[i] - self.quota[i], i))
        layer = self.round_layers[0]
        frequency = Counter(s for item in self.history + used for s in item['ids'])
        return min(
            (e for e in waiting if e['layer'] == layer),
            key=lambda e: (sum(frequency[s] for s in pair(e)), e['snapshot']),
        )

    def _step(self):
        if self.stage == 'seal':
            if not self._remaining():
                self.stop_reason = 'unsealed'
                self._finish(False)
            else:
                self._page()
        elif self.stage == 'initial':
            if self.split == 'train' and not min(sum(self.gaps), self.settings['batch_size']):
                self.stop_reason = 'sufficient'
                return self._finish(False)
            if self._remaining() <= 1:
                self.stop_reason = 'http_budget'
                return self._finish(False)
            self._page()
            if self.split != 'train' or not self.settings['max_iterations'] or not self.all_data:
                return self._start_tle('holdout' if self.split != 'train' else 'no_expansion')
            seeds = self._seeds()
            self.pending, self.reserve = seeds[:30], seeds[30:]
            self.iteration = 1
            self.round_start = len(self.all_data)
            self.stage = 'expand'
        elif self.stage == 'expand':
            self._expand()
        elif self.stage == 'tle':
            e = self._next_pair()
            if not e or self._remaining() <= 1:
                self.stop_reason = 'http_budget' if e else 'schedule_complete'
                self.stage = 'seal'
                return
            url = e['source']
            if url != so.BASE + 'data.php?CATNR=' + ','.join(pair(e)) + '&FORMAT=2LE':
                raise ValueError('noncanonical source link')
            raw = self._fetch(url)
            index = len(self.requests) - 1
            if self.round_layers:
                self.round_layers.pop(0)
            self.cache[url] = index
            for item in self.all_data:
                if item['source'] == url:
                    item['orbit_request'] = index
                    item.update(so.assess(item, raw, self.requests[index]['received'], self.settings))
            self._evaluate()
            print(f"{index+1} {url} {e['status']}", flush=True)
        else:
            raise ValueError(self.stage)

    def _finish(self, sealed):
        self.sealed = sealed
        if not sealed:
            for e in self.all_data:
                if 'orbit_request' in e:
                    e['status'] = 'unverified_version'
        pool = [e for e in self.all_data if e.get('status') == 'valid']
        choices = (
            sm.select(pool, self.quota, self.history, self.settings['seed'])
            if self.split == 'train'
            else [dict(e, method='holdout') for e in pool]
        )
        self.selected = [e['id'] for e in choices]
        self.methods = {e['id']: e['method'] for e in choices}
        self.stage = 'publish'

    def _history(self):
        anchors, sources = [], {}
        for path in self.checkpoint.parent.parent.glob('*/checkpoint.json'):
            if path == self.checkpoint:
                continue
            state = verified(path)
            if state['split'] != self.split:
                continue
            if state['stage'] == 'initial' and not state['requests'] and self.settings['holdout']:
                day = sm.time_utc(state['started']).date()
                owner = path.parent.parent / f'holdout-{day}.txt'
                if owner.exists() and owner.read_text(encoding='utf8') != state['name']:
                    continue
            if (
                state['stage'] != 'quarantine'
                and not (self.raw_dir / self.split / path.parent.name).exists()
            ):
                raise ValueError(f'Resume unfinished batch {path.parent.name}')
        for phase in ('train', 'validation', 'test'):
            batches = []
            for path in (self.raw_dir / phase).glob('*/audit/index.json'):
                index = verified(path)
                if index['version'] != 5 or index['split'] != phase:
                    raise ValueError('foreign index')
                data = path.parents[1] / 'data' / index['output']
                if so.sha(data.read_bytes()) != index['output_sha256']:
                    raise ValueError('history changed')
                sources[str(path)] = digest(index)
                batches.append((index['started'], str(path), index['events']))
            for _, _, events in sorted(batches):
                anchors.extend(events)
            if phase == self.split:
                break
        return dict(anchors=anchors, sources=sources)

    def _report(self, pool):
        import numpy as np

        events = self.audit + self.all_data
        counts = Counter(e.get('status', 'pending') for e in events)
        lengths = Counter()
        for req in self.requests:
            if req['stage'] == 'tle' and req.get('status') == 200:
                raw = (self.work / 'raw' / req['sha256']).read_bytes()
                lengths.update(str(len(line)) for line in raw.splitlines())
        rows = []
        for i, bounds in enumerate(BINS):
            group = [e for e in events if e['layer'] == i]
            stats = Counter(e.get('status', 'pending') for e in group)
            written = sum(e['id'] in self.methods for e in pool if e['layer'] == i)
            rows.append(
                dict(
                    bounds=bounds,
                    received=len(group),
                    quota=self.quota[i],
                    written=written,
                    gap_before=self.gaps[i],
                    remaining=max(0, self.gaps[i] - written),
                    candidates=sum(e['layer'] == i for e in self.all_data),
                    statuses=stats,
                )
            )
        errors = {}
        measured = [e for e in events if 'geometry' in e]
        for field in ('dt_ms', 'distance_error_m', 'speed_error_m_s'):
            if measured:
                values = [abs(e['geometry'][field]) for e in measured]
                errors[field] = dict(
                    n=len(values),
                    median=float(np.median(values)),
                    p95=float(np.percentile(values, 95)),
                    maximum=max(values),
                    worst=measured[values.index(max(values))]['snapshot'],
                )
        normalized = [e for e in events if 'normalization_delta' in e]
        conversion_report = dict(
            compared=len(normalized),
            both_passed=sum(e['source_passed'] and e['output_passed'] for e in normalized),
            max_abs_delta={
                k: max((abs(e['normalization_delta'][k]) for e in normalized), default=None)
                for k in ('time_ms', 'distance_m', 'speed_m_s')
            },
        )
        status_rates = {
            k: dict(count=v, denominator=len(events), fraction=v / len(events))
            for k, v in counts.items()
            if k not in ('valid', 'pending')
        }
        return dict(
            started=self.started,
            split=self.split,
            settings=self.settings,
            parameters=so.PARAMETERS,
            tle_line_lengths=lengths,
            normalization=conversion_report,
            loss_rates=status_rates,
            pending_expansion=self.pending,
            queried=self.queried,
            pages=self.pages,
            requests=self.requests,
            sealed=self.sealed,
            failures=self.failures,
            version=self.report_version,
            stop_reason=self.stop_reason,
            counts=self.stats,
            received=len(events),
            statuses=counts,
            written=len(self.selected),
            bins=rows,
            errors=errors,
            comparison=(
                sm.compare(pool, self.quota, self.history, self.settings['seed'])
                if self.split == 'train'
                else None
            ),
        )

    def _publish(self):
        pool = [e for e in self.all_data if e.get('status') == 'valid']
        lookup = {e['id']: e for e in pool}
        output, manifest = [], {}
        for key in self.selected:
            e = lookup[key]
            req = self.requests[e['orbit_request']]
            row = so.sample(e, (self.work / 'raw' / req['sha256']).read_bytes())
            cid = so.content_id(row)
            snapshot = digest([e['snapshot'], req['sha256'], e['TCA'], e['raw_pc']])
            if cid in manifest:
                raise ValueError('ambiguous sample')
            manifest[cid] = dict(snapshot=snapshot, event=key)
            output.append(row)
        data = so.encode(output)
        (self.work / 'data' / self.output).write_bytes(data)
        audit = self.work / 'audit'
        report = self._report(pool)
        write_json(audit / 'report.json', report)
        write_json(audit / 'events.json', self.audit + self.all_data)
        index = dict(
            version=5,
            started=self.started,
            split=self.split,
            output=self.output,
            output_sha256=so.sha(data),
            history_sha256=self.history_sha256,
            report_sha256=digest(report),
            audit_sha256=digest(self.audit + self.all_data),
            events=[
                dict(e, weight=int(e['id'] in self.methods), method=self.methods.get(e['id']))
                for e in pool
            ],
            manifest=manifest,
        )
        write_json(audit / 'index.json', dict(index, sha256=digest(index)))
        load_batch(self.work)
        self._check_boundary()
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        self.work.rename(self.destination)
        self.stage = 'done'
        self._save()
        print(
            self.destination, len(output), 'written', len(self.requests), 'requests', self.stop_reason
        )
        return output

    def collect(self, timestamp=None, resume=False):
        if resume and not timestamp:
            raise ValueError('Specify the run name to resume')
        now = self.now()
        self.name = checked_name(timestamp or now.strftime('%Y%m%d-%H%M%S'))
        run = self.raw_dir / '.collection' / self.name
        self.checkpoint = run / 'checkpoint.json'
        self.work = run / 'staging'
        print(f'Checkpoint: {self.checkpoint}', flush=True)
        if resume:
            state = verified(self.checkpoint)
            if state['settings'] != self.settings or state['name'] != self.name:
                raise ValueError('Checkpoint configuration mismatch')
            state.pop('error')
            vars(self).update(state)
            self.stats = Counter(self.stats)
            self.frozen = verified(run / 'history.json')
            if digest(self.frozen) != self.history_sha256:
                raise ValueError('Frozen history mismatch')
        else:
            self.started, self.split = now.isoformat(), split(now)
            if self.settings['holdout'] != (self.split != 'train'):
                raise ValueError('Wrong entry point for UTC split')
            if self.checkpoint.exists() or self.stage != 'initial':
                raise FileExistsError(run)
            self.frozen = self._history()
            self.history_sha256 = digest(self.frozen)
        self.output = f'collected_tle_datas_{self.name}.json'
        self.destination = self.raw_dir / self.split / self.name
        if self.destination.exists():
            if not resume or self.stage not in ('publish', 'done'):
                raise FileExistsError(self.destination)
            index = verified(self.destination / 'audit/index.json')
            if (
                index['history_sha256'] != self.history_sha256
                or index['started'] != self.started
                or index['output'] != self.output
            ):
                raise ValueError('batch and checkpoint mismatch')
            return load_batch(self.destination, self.split)
        if self.stage == 'done':
            raise ValueError('Missing committed batch')
        self._check_boundary()
        marker = run.parent / f"holdout-{sm.time_utc(self.started).date()}.txt"
        if not resume:
            if self.settings['holdout'] and marker.exists():
                raise FileExistsError(marker)
            for d in ('raw', 'data', 'audit'):
                (self.work / d).mkdir(parents=True, exist_ok=True)
            write_json(run / 'history.json', dict(self.frozen, sha256=self.history_sha256))
            self.gaps = [0] * len(BINS)
        else:
            if self._history() != self.frozen:
                raise ValueError('History changed')
            check_raw(self.work, self.requests)
        if self.split == 'train':
            self.history = [e for e in self.frozen['anchors'] if e['weight']]
            counts = Counter(e['layer'] for e in self.history)
            self.gaps = [
                max(0, self.settings['min_samples_per_bin'] - counts[i]) for i in range(len(BINS))
            ]
        if not resume:
            self._save()
        if self.settings['holdout']:
            claim_holdout(marker, self.name)
        while self.stage != 'publish':
            self._check_boundary()
            try:
                self._step()
            except CollectionError as exc:
                self.failures.append(dict(stage=self.stage, reason=str(exc)))
                self._save(str(exc))
                if self.stage in ('expand', 'tle') and (str(exc) == 'budget' or self._remaining() <= 1):
                    continue
                if self.stage == 'seal' and not self._remaining():
                    self.stop_reason = 'unsealed'
                    self._finish(False)
                else:
                    raise
            self._save()
        return self._publish()


def check_raw(batch, requests):
    for req in requests:
        key = req.get('sha256')
        if key and so.sha((batch / 'raw' / key).read_bytes()) != key:
            raise ValueError('Raw response digest mismatch')


def load_batch(batch, expected_split=None):
    batch = Path(batch)
    audit = batch / 'audit'
    index = verified(audit / 'index.json')
    if index['version'] != 5 or (expected_split and index['split'] != expected_split):
        raise ValueError('unexpected collection version or split')
    report = read_config(audit / 'report.json')
    events = read_config(audit / 'events.json')
    if digest(report) != index['report_sha256'] or digest(events) != index['audit_sha256']:
        raise ValueError('audit changed')
    requests = report['requests']
    check_raw(batch, requests)
    data = (batch / 'data' / index['output']).read_bytes()
    rows = so.decode(data)
    ids = [so.content_id(row) for row in rows]
    if len(set(ids)) != len(ids) or set(ids) != set(index['manifest']):
        raise ValueError('sample mismatch')
    if len(rows) != report['written'] or len(rows) != sum(e['weight'] for e in index['events']):
        raise ValueError('row count mismatch')
    if so.sha(data) != index['output_sha256']:
        # A permutation may change the file digest. Reconstruct the original order.
        lookup = dict(zip(ids, rows))
        if so.sha(so.encode([lookup[k] for k in index['manifest']])) != index['output_sha256']:
            raise ValueError('batch digest mismatch')
    if rows:
        verify_evidence(batch, index, report, rows)
    return rows


def verify_evidence(batch, index, report, rows):
    reqs = report['requests']
    pages = {}
    for i, req in enumerate(reqs):
        if 'version' in req and i in {entry['request'] for entry in report['pages']} | {len(reqs) - 1}:
            text = (batch / 'raw' / req['sha256']).read_bytes().decode('utf-8-sig')
            if so.version(text) != report['version']:
                raise ValueError('version mismatch')
            pages[i] = parse_page(text)
    if (
        not report['sealed']
        or reqs[-1]['stage'] != 'seal'
        or len(reqs) - 1 not in pages
        or not pages
        or reqs[min(pages)]['url'] != reqs[-1]['url']
    ):
        raise ValueError('no closure evidence')
    by_id = {e['id']: e for e in index['events'] if e['weight']}
    if set(by_id) != {x['event'] for x in index['manifest'].values()}:
        raise ValueError('invalid snapshot mapping')
    for row in rows:
        binding = index['manifest'][so.content_id(row)]
        e = by_id[binding['event']]
        p, r = e['page'], e['orbit_request']
        source = pages[p][e['row'] - 1]
        req = reqs[r]
        if not p < r < len(reqs) - 1 or req['status'] != 200 or source['source'] != req['url']:
            raise ValueError('wrong evidence chain')
        raw = (batch / 'raw' / req['sha256']).read_bytes()
        source['received'] = reqs[p]['received']
        snapshot = f"{p+1:06d}:{e['row']:06d}:{reqs[p]['sha256']}"
        if (
            digest([snapshot, req['sha256'], source['TCA'], source['raw_pc']]) != binding['snapshot']
            or so.sample(source, raw) != row
            or so.assess(source, raw, req['received'], report['settings'])['status'] != 'valid'
        ):
            raise ValueError('source replay failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--resume', metavar='RUN')
    parser.add_argument('--holdout', action='store_true', help='UTC validation/test first batch of day')
    args = parser.parse_args()
    pipeline = DataCollectionPipeline(read_config(args.config), holdout=args.holdout)
    try:
        pipeline.collect(args.resume, resume=bool(args.resume))
    except CollectionError as exc:
        flag = '--holdout ' if args.holdout else ''
        parser.exit(1, f'{exc}. Resume with {flag}--resume {pipeline.name}\n')


if __name__ == '__main__':
    main()
