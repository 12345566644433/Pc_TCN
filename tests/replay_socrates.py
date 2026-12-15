"""Offline transport controls for the SOCRATES pair collector. No live requests."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import data_collection_pipeline as dc
from tests import legacy_collection as old
from tests.test_socrates import CLOCK, LINES, PAGE, fixture


def compare():
    def legacy(url, **kwargs):
        if url == old.SEEDS:
            raw = PAGE
        elif url == old.TLE.format('57176'):
            raw = b'\n'.join(LINES.splitlines()[:2])
        elif url == old.TLE.format('62863'):
            raw = b'\n'.join(LINES.splitlines()[2:])
        else:
            raise AssertionError(url)
        return SimpleNamespace(status_code=200, text=raw.decode(), content=raw, headers={})

    with TemporaryDirectory() as tmp, patch('time.sleep'), patch('builtins.print'), patch.object(
        old.requests, 'get', side_effect=legacy
    ), patch.object(dc.requests, 'get', side_effect=fixture):
        config = dict(http_budget=16, expansion_budget=0, paths=dict(raw=tmp))
        a = old.DataCollectionPipeline(config, clock=lambda: CLOCK)
        b = dc.DataCollectionPipeline(
            dict(root=tmp, request=dict(expansion_budget=0)), clock=lambda: CLOCK
        )
        before = a.collect('control')
        after = b.collect('pair')
        if before != after or not after:
            raise AssertionError('controlled payloads differ')
        return dict(
            page_sha256=dc.digest(PAGE),
            budget=16,
            single=dict(requests=len(a.requests), written=len(before), missing=len(a.unavailable)),
            pair=dict(
                requests=len(b.requests),
                written=len(after),
                missing=sum(e.get('status') == 'format' for e in b.all_data),
            ),
        )


def replay_live(batch):
    """Replay an uninterrupted pool batch with the recorded transport and original UTC cutoffs."""
    batch = Path(batch)
    report = dc.read_config(batch / 'audit/report.json')
    requests = report['requests']
    current = dc.sm.time_utc(report['started'])

    def transport(url, **kwargs):
        nonlocal current
        request = requests[len(pipe.requests) - 1]
        if url != request['url']:
            raise AssertionError('request schedule changed')
        current = dc.sm.time_utc(request['received'])
        return SimpleNamespace(
            status_code=request['status'],
            headers={},
            content=(batch / 'raw' / request['sha256']).read_bytes(),
        )

    frozen = dc.verified(batch.parents[1] / dc.STATE_DIR / batch.name / 'history.json')
    with TemporaryDirectory() as tmp, patch('time.sleep'), patch.object(
        dc.requests, 'get', side_effect=transport
    ):
        cfg = {group: {k: report['settings'][k] for k in keys} for group, keys in dc.DEFAULTS.items()}
        cfg['root'] = tmp
        pipe = dc.DataCollectionPipeline(cfg, clock=lambda: current)
        pipe.settings['parser'] = report['settings']['parser']
        history = dc.read_anchors(batch.parents[1], frozen)
        with patch.object(dc.DataCollectionPipeline, '_history', return_value=frozen), patch.object(
            dc, 'read_anchors', return_value=history
        ):
            rows = pipe.collect(batch.name)
        if rows != dc.load_batch(batch) or len(pipe.requests) != len(requests):
            raise AssertionError('selection or request count changed')
        fresh = dc.read_config(pipe.destination / 'audit/report.json')
        if fresh['statuses'] != report['statuses'] or fresh['bins'] != report['bins']:
            raise AssertionError('event outcomes changed')
        return dict(requests=len(requests), written=len(rows), statuses=fresh['statuses'])


if __name__ == '__main__':
    import sys

    print(json.dumps(compare(), indent=2))
    for arg in sys.argv[1:]:
        print(json.dumps(replay_live(arg), indent=2))
