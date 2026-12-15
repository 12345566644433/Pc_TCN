"""Read-only, offline verification of published SOCRATES batches."""

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np
from sgp4.api import Satrec, jday, WGS72

from data_collection_pipeline import load_batch, verified
from feature_generator import Feature_Generator, generate_features
import socrates as so
from socrates import content_id, pair_tles
import sampling as sm
import data_collection_pipeline as dc
from train.paths import read_config


def replay_decisions(batch):
    """Reparse accepted pages and every scheduled pair, including rejected 2LE responses."""
    from collections import Counter

    report = read_config(batch / 'audit/report.json')
    requests = report['requests']

    def raw(i):
        return (batch / 'raw' / requests[i]['sha256']).read_bytes()

    pages = {}
    for page in report['pages']:
        i = page['request']
        text = raw(i).decode('utf-8-sig')
        if so.version(text) != report['version']:
            raise ValueError('report version mismatch')
        pages[i] = so.parse_page(text, page['satellite'])[: page['used']]
    if report['sealed'] and so.version(raw(-1).decode('utf-8-sig')) != report['version']:
        raise ValueError('version changed before closure')
    settings = report['settings']
    known = None
    if settings['version'] == 6:
        root = batch.parents[1]
        frozen = verified(root / dc.STATE_DIR / batch.name / 'history.json')
        if dc.digest(frozen) != verified(batch / 'audit/index.json')['history_sha256']:
            raise ValueError('History mismatch')
        history = dc.read_anchors(root, frozen)
        known = sm.Anchors(history, settings['dedup_tolerance_s'])
        accepted = sm.Anchors(history, settings['dedup_tolerance_s'])
    seen = set()
    stats = Counter()
    for item in read_config(batch / 'audit/events.json'):
        p, n = item['page'], item['row']
        event = pages[p][n - 1]
        if (p, n) in seen or any(item[k] != v for k, v in event.items()):
            raise ValueError('report row mismatch')
        seen.add((p, n))
        event['received'] = requests[p]['received']
        expected = dc.filter_reason(event, settings)
        if expected is None and known and not known.assign(event, insert=False)[1]:
            expected = 'historical_duplicate'
        if expected:
            if 'orbit_request' in item:
                raise ValueError('Filtered event retrieved')
        elif 'orbit_request' not in item:
            expected = 'pending'
        elif not report['sealed']:
            expected = 'unverified_version'
        else:
            r = item['orbit_request']
            if not p < r < len(requests) - 1 or requests[r]['url'] != event['source']:
                raise ValueError('wrong orbit request')
            result = so.assess(event, raw(r), requests[r]['received'], report['settings'])
            expected = result['status']
            if report['settings']['parser'] >= 2:
                for key in (
                    'normalization',
                    'source_geometry',
                    'geometry',
                    'normalization_delta',
                    'source_passed',
                    'output_passed',
                ):
                    if item.get(key) != result.get(key):
                        raise ValueError(f'{key} changed at {p}/{n}')
            if expected == 'valid' and known:
                identity, new = accepted.assign(event)
                if item['id'] != identity:
                    raise ValueError('Wrong event identity')
                expected = 'valid' if new else 'duplicates'
            elif expected == 'valid' and item.get('status') == 'duplicates':
                expected = 'duplicates'
        if expected != item.get('status', 'pending'):
            raise ValueError(f'classification changed at {p}/{n}')
        stats[expected] += 1
    if len(seen) != sum(map(len, pages.values())) or stats != report['statuses']:
        raise ValueError('counts do not reconcile')
    return stats


def check_features(batch, cfg):
    rows = load_batch(batch)
    replay_decisions(batch)
    index = verified(batch / 'audit/index.json')
    report = read_config(batch / 'audit/report.json')
    if not rows:
        return dict(before=0, after=0, excluded=[], verification='empty')
    # Freeze the historical generator as an independent input compatibility check.
    legacy, labels = generate_features(rows, cfg)
    from feature_generator import model_input

    x, y = generate_features([model_input(row) for row in rows], cfg)
    np.testing.assert_array_equal(y, labels)
    name_flags = [28, 29, 30, 41, 42, 43]
    masked = legacy.copy()
    masked[:, :, name_flags] = 0
    np.testing.assert_allclose(x, masked, rtol=0, atol=1e-10)
    differing_rows = int(np.any(x != legacy, axis=(1, 2)).sum())
    if x.shape != (len(rows), 85, 44) or not np.isfinite(x).all():
        raise ValueError('invalid feature shape or values')
    events = {e['id']: e for e in index['events']}
    for events_index, (row, features, label) in enumerate(zip(rows, x, y)):
        event = events[index['manifest'][content_id(row)]['event']]
        if float(event['raw_pc']) != label:
            raise ValueError('label mismatch')
        key = report['requests'][event['orbit_request']]['sha256']
        ids = (event['norad_id_1'], event['norad_id_2'])
        tle = pair_tles((batch / 'raw' / key).read_bytes(), ids)
        sats = [Satrec.twoline2rv(*tle[s], WGS72) for s in ids]
        tca = datetime.fromisoformat(event['TCA'])
        times = [tca + timedelta(seconds=s) for s in (*range(-600, -60, 10), *range(-60, 1, 2))]
        positions, velocities = [], []
        for at in times:
            jd = jday(at.year, at.month, at.day, at.hour, at.minute, at.second + at.microsecond / 1e6)
            a, b = (sat.sgp4(*jd) for sat in sats)
            if a[0] or b[0]:
                raise ValueError('frame propagation failed')
            positions.append((a[1], b[1]))
            velocities.append((a[2], b[2]))
        generator = Feature_Generator(
            *row['sat_1'],
            *row['sat_2'],
            tca,
            row['sat_1_name'],
            row['sat_2_name'],
            cfg.get('debris_phase'),
        )
        actual_p, actual_v, actual_t = generator.generate_tca_centered_data()
        if actual_t != times:
            raise ValueError('timeline mismatch')
        np.testing.assert_allclose(actual_p, positions, rtol=0, atol=1e-10)
        np.testing.assert_allclose(actual_v, velocities, rtol=0, atol=1e-10)
        rebuilt = generator.calculate_relative_features(positions, velocities, times)
        np.testing.assert_allclose(legacy[events_index], rebuilt, rtol=0, atol=1e-10)
        rebuilt[:, name_flags] = 0
        np.testing.assert_allclose(features, rebuilt, rtol=0, atol=1e-10)
    policy = cfg['feature_generation']['min_distance_filter']
    excluded = [
        content_id(row)
        for row, f, l in zip(rows, x, y)
        if policy['enabled'] and f[0, 17] > policy['threshold_km'] and l > policy['pc_min']
    ]
    return dict(
        before=len(rows),
        after=len(rows) - len(excluded),
        excluded=excluded,
        reason='min_distance_filter',
        shape=list(x.shape),
        verification='passed',
        name_flags_suppressed=differing_rows,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--config', default='config.json')
    args = parser.parse_args()
    checks = check_features(args.batch, read_config(args.config))
    checks['counts'] = read_config(args.batch / 'audit/report.json')['statuses']
    print(json.dumps(checks, indent=2))
