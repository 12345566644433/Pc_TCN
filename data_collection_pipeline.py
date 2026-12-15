"""Collect SOCRATES events and their original CelesTrak TLE lines."""

import argparse
from contextlib import contextmanager
import math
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

STATE_DIR = ".collection_v6"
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


def verified(path):
    obj = json.loads(path.read_bytes())
    if obj.pop('sha256', None) != digest(obj):
        raise ValueError(f'Invalid digest: {path}')
    return obj


DEFAULTS = dict(
    discovery=dict(report_limit=1000, max_iterations=8, max_results_per_query=100),
    filters=dict(min_pc=1e-8, min_relative_speed_km_s=1.0, max_norad_digits=5, dedup_tolerance_s=60),
    request=dict(http_budget=16, expansion_budget=2, min_interval_s=14, max_attempts=3),
    quality=dict(max_time_ms=1, max_distance_m=1, max_speed_m_s=1),
    diversity=dict(enabled=True, seed=42),
)


def options_for(cfg):
    if set(cfg) - {'root', *DEFAULTS}:
        raise ValueError('Unknown collection settings, use grouped config')
    options = {}
    for group, defaults in DEFAULTS.items():
        overrides = cfg.get(group, {})
        if not isinstance(overrides, dict) or overrides.keys() - defaults.keys():
            raise ValueError(f'Invalid collection group {group}')
        for key, default in defaults.items():
            value = overrides.get(key, default)
            if key == 'enabled':
                valid = type(value) is bool
            elif (
                key in ('min_pc', 'min_relative_speed_km_s', 'min_interval_s', 'dedup_tolerance_s')
                or group == 'quality'
            ):
                valid = type(value) in (float, int) and math.isfinite(value) and value >= 0
            else:
                valid = type(value) is int and value >= 0
            if not valid:
                raise ValueError(f'Invalid {group}.{key}')
            options[key] = value
    if not all(1 <= options[k] <= 1000 for k in ('report_limit', 'max_results_per_query')):
        raise ValueError('Invalid report limits')
    if not 1e-8 <= options['min_pc'] <= 1 or not 1 <= options['max_norad_digits'] <= 5:
        raise ValueError('Invalid Pc or TLE catalog range')
    if options['max_attempts'] < 1 or options['http_budget'] < 3:
        raise ValueError('Need at least one attempt and budget for table, pair and closure')
    return options


def filter_reason(event, settings):
    if any(len(s) > settings.get('max_norad_digits', 5) for s in pair(event)):
        return 'norad_filtered'
    if event['relative_speed_km_s'] < settings.get('min_relative_speed_km_s', 1):
        return 'speed_filtered'
    if sm.layer(event['Pc_gt']) is None or event['Pc_gt'] < settings.get('min_pc', 1e-8):
        return 'pc_filtered'
    if sm.time_utc(event['TCA']) <= sm.time_utc(event['received']):
        return 'expired'
    if not event['source']:
        return 'invalid_source'
    return None


@contextmanager
def writer_lock(directory):
    """OS releases this lock on exit, including a killed collector."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'writer.lock').open('a+b') as lock:
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class DataCollectionPipeline:
    def __init__(self, config, clock=None):
        cfg = config.get('data_collection', config)
        self.raw_dir = Path(cfg.get('root', 'params/socrates_v5'))
        self.now = clock or (lambda: datetime.now(timezone.utc))
        options = options_for(cfg)
        self.settings = dict(
            version=6,
            parser=so.PARSER_VERSION,
            sgp4=sgp4.__version__,
            frame='TEME',
            gravity='WGS72',
            root=str(self.raw_dir.resolve()),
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
        self.report_version = None
        self.cache = {}
        self.round_layers = []
        self.stop_reason = ''
        self.name = ''

    def _save(self, error=None):
        omit = {'raw_dir', 'now', 'checkpoint', 'frozen', 'history', 'work', 'destination', 'known'}
        state = {k: v for k, v in vars(self).items() if k not in omit}
        state['error'] = error
        write_json(self.checkpoint, dict(state, sha256=digest(state)))

    def _remaining(self):
        return self.settings['http_budget'] - len(self.requests)

    def _save_interval(self):
        write_json(self.raw_dir / STATE_DIR / 'rate.json', dict(next_request=self.next_request))

    def _fetch(self, url):
        for attempt in range(self.settings['max_attempts']):
            expanding = self.stage == 'expand'
            if self._remaining() <= int(self.stage != 'seal') + int(expanding) or (
                expanding and self.stats['expansion_requests'] >= self.settings['expansion_budget']
            ):
                raise CollectionError('budget')
            wait = self.next_request - time.time()
            if wait > max(60, self.settings['min_interval_s']):
                raise CollectionError('cooldown')
            if wait > 0:
                time.sleep(wait)
            request = dict(url=url, started=self.now().isoformat(), stage=self.stage)
            self.stats['requests'] += 1
            self.stats['expansion_requests'] += int(expanding)
            self.requests.append(request)
            self.next_request = time.time() + self.settings['min_interval_s']
            self._save()
            self._save_interval()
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
                self._save_interval()
                if code != 429 and not 500 <= code < 600:
                    raise CollectionError(reason)
            request['error'] = reason
            self.next_request = max(self.next_request, time.time() + 15 * 2**attempt)
            self._save_interval()
            if attempt + 1 == self.settings['max_attempts'] or self.next_request - time.time() > 60:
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
        if self.stage == 'initial' and digest([version, req['sha256']]) in self.frozen.get(
            'completed', []
        ):
            self.stop_reason = 'unchanged_report'
            self._finish(False)
            return
        events = parse_page(text, sid)
        if self.stage == 'seal':
            self._finish(True)
            return
        declared = re.search(r'(\d[\d,]*)\s+records? found', text, re.I)
        goal = limit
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
                truncation=('limit_reached' if len(events) >= limit else 'short_page'),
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
            reason = filter_reason(event, self.settings)
            if not reason:
                identity, new = self.known.assign(event, insert=False)
                if new:
                    event['id'] = event['snapshot']
                    self.all_data.append(event)
                    continue
                event['id'] = identity
                reason = 'historical_duplicate'
            self.audit.append(dict(event, status=reason))

    def _priority(self, events):
        if not self.settings['enabled']:
            return events
        counts = Counter(e['layer'] for e in self.history)
        frequency = Counter(s for item in self.history for s in item['ids'])
        for url in self.cache:
            frequency.update(url.split('CATNR=')[1].split('&')[0].split(','))
        return sorted(
            events,
            key=lambda e: (
                counts[e['layer']],
                e['layer'],
                sum(frequency[s] for s in pair(e)),
                sm.fingerprint(e, self.settings['seed']),
            ),
        )

    def _seeds(self):
        planned = self._priority(self.all_data)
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
        anchors = sm.Anchors(self.history, self.settings['dedup_tolerance_s'])
        for e in self.all_data:
            if e.get('status') in ('valid', 'duplicates'):
                e['id'], new = anchors.assign(e)
                e['status'] = 'valid' if new else 'duplicates'

    def _next_pair(self):
        waiting = [e for e in self.all_data if 'status' not in e]
        if not waiting:
            return None
        ordered = self._priority(waiting)
        if not self.settings['enabled']:
            return ordered[0]
        active = {e['layer'] for e in waiting}
        self.round_layers = [i for i in self.round_layers if i in active]
        if not self.round_layers:
            self.round_layers = list(dict.fromkeys(e['layer'] for e in ordered))
        return next(e for e in ordered if e['layer'] == self.round_layers[0])

    def _step(self):
        if self.stage == 'seal':
            if not self._remaining():
                self.stop_reason = 'unsealed'
                self._finish(False)
            else:
                self._page()
        elif self.stage == 'initial':
            if self._remaining() <= 1:
                self.stop_reason = 'http_budget'
                return self._finish(False)
            self._page()
            if self.stage == 'publish':
                return
            if not self.settings['max_iterations'] or not self.all_data:
                return self._start_tle('no_expansion')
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
        self.stage = 'publish'

    def _history(self):
        sources = {}
        completed = set()
        for phase in ('train', 'validation', 'test', 'pool'):
            for batch in sorted((self.raw_dir / phase).glob('*')):
                if not batch.is_dir():
                    continue
                path = batch / 'audit/index.json'
                index = verified(path)
                if not compatible(index, phase):
                    raise ValueError('foreign index')
                data = path.parents[1] / 'data' / index['output']
                if so.sha(data.read_bytes()) != index['output_sha256']:
                    raise ValueError('history changed')
                sources[path.relative_to(self.raw_dir).as_posix()] = digest(index)
                if phase == 'pool':
                    report = read_config(batch / 'audit/report.json')
                    if digest(report) != index['report_sha256']:
                        raise ValueError('History report changed')
                    # A budget-limited run can still make progress on this report next time.
                    if (
                        report['sealed']
                        and report['settings'] == self.settings
                        and not report['statuses'].get('pending')
                        and report['written']
                    ):
                        initial = report['requests'][report['pages'][0]['request']]
                        completed.add(digest([report['version'], initial['sha256']]))
        return dict(sources=sources, completed=sorted(completed))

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
            written = sum(1 for e in pool if e['layer'] == i)
            rows.append(
                dict(
                    bounds=bounds,
                    received=len(group),
                    written=written,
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
            written=len(pool),
            bins=rows,
            errors=errors,
        )

    def _publish(self):
        pool = [e for e in self.all_data if e.get('status') == 'valid']
        output, manifest = [], {}
        for e in pool:
            key = e['id']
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
            version=6,
            started=self.started,
            output=self.output,
            output_sha256=so.sha(data),
            history_sha256=self.history_sha256,
            report_sha256=digest(report),
            audit_sha256=digest(self.audit + self.all_data),
            events=pool,
            manifest=manifest,
        )
        write_json(audit / 'index.json', dict(index, sha256=digest(index)))
        load_batch(self.work)
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        self.work.rename(self.destination)
        self.stage = 'done'
        self._save()
        print(
            self.destination, len(output), 'written', len(self.requests), 'requests', self.stop_reason
        )
        return output

    def collect(self, timestamp=None, resume=False):
        state_dir = self.raw_dir / STATE_DIR
        with writer_lock(state_dir):
            if resume and not timestamp:
                raise ValueError('Specify the run name to resume')
            for path in state_dir.glob('*/checkpoint.json'):
                name = path.parent.name
                if (self.raw_dir / 'pool' / name).exists():
                    continue
                if timestamp is None:
                    timestamp, resume = name, True
                if not resume or name != timestamp:
                    raise ValueError(f'Resume unfinished batch {name}')
            return self._collect(timestamp, resume)

    def _collect(self, timestamp, resume):
        now = self.now()
        self.name = checked_name(timestamp or now.strftime('%Y%m%d-%H%M%S-%f'))
        run = self.raw_dir / STATE_DIR / self.name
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
            self.started = now.isoformat()
            if self.checkpoint.exists() or self.stage != 'initial':
                raise FileExistsError(run)
            self.frozen = self._history()
            self.history_sha256 = digest(self.frozen)
        self.output = f'collected_tle_datas_{self.name}.json'
        self.destination = self.raw_dir / "pool" / self.name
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
            return load_batch(self.destination, 'pool')
        if self.stage == 'done':
            raise ValueError('Missing committed batch')
        if not resume:
            for d in ('raw', 'data', 'audit'):
                (self.work / d).mkdir(parents=True, exist_ok=True)
            write_json(run / 'history.json', dict(self.frozen, sha256=self.history_sha256))
        else:
            if self._history() != self.frozen:
                raise ValueError('History changed')
            check_raw(self.work, self.requests)
        interval = self.raw_dir / STATE_DIR / 'rate.json'
        if interval.exists():
            self.next_request = max(self.next_request, read_config(interval)['next_request'])
        self.history = read_anchors(self.raw_dir, self.frozen)
        self.known = sm.Anchors(self.history, self.settings['dedup_tolerance_s'])
        if not resume:
            self._save()
        while self.stage != 'publish':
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


def read_anchors(root, frozen):
    anchors = []
    for source, expected in frozen['sources'].items():
        path = Path(source)
        if path.is_absolute() or path.drive or '..' in path.parts:
            raise ValueError('Invalid history path')
        index = verified(root / path)
        if digest(index) != expected:
            raise ValueError('History changed')
        for e in index['events']:
            if e.get('weight', 1):
                anchors.append(dict(ids=e['ids'], TCA=e['TCA'], id=e['id'], layer=e['layer']))
    return anchors


def compatible(index, phase):
    if index['version'] == 6:
        return phase in (None, 'pool')
    return (
        index['version'] == 5
        and index['split'] in ('train', 'validation', 'test')
        and phase in (None, index['split'])
    )


def load_batch(batch, expected_split=None):
    batch = Path(batch)
    audit = batch / 'audit'
    index = verified(audit / 'index.json')
    if not compatible(index, expected_split):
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
    if index['version'] == 6:
        valid = [event for event in events if event.get('status') == 'valid']
        if index['events'] != valid or len(rows) != len(valid):
            raise ValueError('Incomplete pool batch')
    if len(rows) != report['written'] or len(rows) != sum(e.get('weight', 1) for e in index['events']):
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
    by_id = {e['id']: e for e in index['events'] if e.get('weight', 1)}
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
    args = parser.parse_args()
    pipeline = DataCollectionPipeline(read_config(args.config))
    try:
        pipeline.collect(args.resume, resume=bool(args.resume))
    except CollectionError as exc:
        parser.exit(1, f'{exc}. Resume with --resume {pipeline.name}\n')


if __name__ == '__main__':
    main()
