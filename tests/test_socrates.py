"""Offline fixtures. Markup is synthetic, fields come from the 57176/62863 example."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import requests
import data_collection_pipeline as dc
import socrates as so

LINES = b"""1 57176U 23091L   26347.77320760  .00008879  00000+0  27854-3 0  9995
2 57176  97.4845  53.6249 0010118 177.3821 182.7476 15.33234971191828
1 62863U 25022K   26347.49232341  .00019872  00000+0  59766-3 0  9998
2 62863  53.1734 269.0965 0002983 255.8377 104.2294 15.34401873104661"""
HEADER = (Path(__file__).parent / 'fixtures/tle/page.html').read_bytes().split(b'<tr><td>GP')[0]
VERSION = b"""Data current as of 2026 Dec 14 16:15:05 UTC
Computation Interval: Start = 2026 Dec 14 17:00:00 UTC, Stop = 2026 Dec 21 17:00:00 UTC"""
BODY = b"""<tr><td><a onclick="openWindowData('data.php?CATNR=57176,62863')">GP Data</a></td>
<td>57176</td><td>SITRO-AIS 5 (KATYS) [+]</td><td>5.906</td>
<td rowspan=2>2026-12-19 16:18:26.964</td><td>0.014</td><td>14.777</td></tr>
<tr><td>50 km All</td><td>62863</td><td>STARLINK-32808 [+]</td><td>6.187</td>
<td>2.810E-01</td><td>0.006</td></tr>"""
PAGE = HEADER + BODY + b'</table>' + VERSION
CLOCK = dc.sm.time_utc('2026-12-15')
URL = so.BASE + 'data.php?CATNR=57176,62863&FORMAT=2LE'


def with_checksum(line):
    return line[:-1] + str(sum(int(x) if x.isdigit() else int(x == '-') for x in line[:-1]) % 10)


def extended_fixture():
    # Derive higher precision from the existing fixture without adding live response data.
    lines = LINES.decode().splitlines()
    for i, digit in ((1, '4'), (3, '6')):
        lines[i] = with_checksum(lines[i][:33] + digit + lines[i][33:])
    return '\n'.join(lines).encode()


EXTENDED = extended_fixture()


def response(raw, status=200):
    return SimpleNamespace(status_code=status, content=raw, headers={})


def fixture(url, **kwargs):
    if url == URL:
        return response(LINES)
    if url.startswith(dc.TABLE):
        return response(PAGE)
    raise AssertionError(url)


class SourceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.clock = CLOCK
        self.batch = self.root / 'pool' / 'ok'
        for target in ('time.sleep', 'requests.get', 'builtins.print'):
            m = patch(target)
            self.addCleanup(m.stop)
            obj = m.start()
            if target == 'requests.get':
                self.get = obj
                obj.side_effect = fixture

    def pipeline(self, **kwargs):
        cfg = dict(root=self.root, request=dict(expansion_budget=0))
        for group, defaults in dc.DEFAULTS.items():
            for key in defaults.keys() & kwargs.keys():
                cfg.setdefault(group, {})[key] = kwargs.pop(key)
        self.assertFalse(kwargs)
        return dc.DataCollectionPipeline(cfg, clock=lambda: self.clock)

    def test_reference(self):
        rows = self.pipeline().collect('ok')
        self.assertEqual(self.get.call_count, 3)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['pc_gt'], '2.810E-01')
        self.assertEqual(rows[0]['sat_1'], LINES.decode().splitlines()[:2])
        self.assertEqual(dc.load_batch(self.batch), rows)
        self.assertEqual(self.pipeline().collect('ok', True), rows)
        self.assertEqual(self.get.call_count, 3)
        again = self.pipeline()
        self.assertEqual(again.collect('next'), [])
        self.assertEqual(again.stop_reason, 'unchanged_report')
        self.assertEqual(self.get.call_count, 4)

    def test_wire_format(self):
        row = self.pipeline().collect('ok')[0]
        for bad in [
            dict(row, x=''),
            dict(row, pc_gt=0.281),
            dict(row, TCA=row['TCA'] + 'Z'),
            dict(row, sat_1=[x[:-1] for x in row['sat_1']]),
            dict(reversed(list(row.items()))),
        ]:
            with self.assertRaises(ValueError):
                so.encode([bad])
        with self.assertRaises(ValueError):
            so.decode(b'[{"a":1,"a":1}]')
        self.assertEqual(so.encode([]), b'[]')
        for p in Path('data').glob('collected_tle_datas_*.json'):
            self.assertEqual(so.encode(json.loads(p.read_bytes())), p.read_bytes())

    def test_mismatch(self):
        row = self.pipeline().collect('ok')[0]
        target = next((self.batch / 'data').glob('*.json'))
        for bad in [dict(row, pc_gt='0.281'), dict(row, sat_1=row['sat_2']), row]:
            target.write_bytes(so.encode([bad] if bad != row else [row, row]))
            with self.assertRaises(ValueError):
                dc.load_batch(self.batch)

    def test_pair_format(self):
        for raw in (
            LINES.replace(b'0010118', b'00101181'),
            LINES[:-1],
            b'CSV',
            LINES + LINES,
            LINES.replace(b'9995', b'9990'),
        ):
            with self.assertRaises((ValueError, so.CollectionError)):
                so.pair_tles(raw, ('57176', '62863'))
        lines = LINES.splitlines()
        self.assertEqual(
            so.pair_tles(b'\n'.join(lines[2:] + lines[:2]), ('57176', '62863'))['57176'],
            LINES.decode().splitlines()[:2],
        )

    def test_extended_fields_and_mixed_pair(self):
        from sgp4.io import verify_checksum

        ids = ('57176', '62863')
        for digits in ('00101180', '001011869', '001011869012'):
            lines = LINES.decode().splitlines()
            lines[1] = with_checksum(
                lines[1].replace('0010118', digits).replace('97.4845', '97.484501')
            )
            raw = '\r\n'.join(lines).encode()
            pair = so.pair_tles(raw, ids)
            self.assertEqual(pair['62863'], lines[2:])
            first, second = pair['57176']
            self.assertEqual(first, lines[0])
            self.assertEqual(len(second), 69)
            self.assertEqual(second[26:33], '0010118' if digits.endswith('80') else '0010119')
            self.assertEqual(second[63:68], lines[1][-6:-1])
            verify_checksum(first, second)

    def test_reject_ambiguous_or_corrupt_extension(self):
        first, second, *rest = EXTENDED.decode().splitlines()
        for line in (
            second[:-1] + '0',
            with_checksum(second.replace('00101184', '00101X84')),
            with_checksum(second.replace(' 97.4845', '197.4845')),
            with_checksum(second.replace('15.33234971', '15.332349713')),
            with_checksum(second.replace('00101184 ', '00101184')),
            with_checksum(second.replace('57176', '57177')),
            with_checksum(second.replace(' 177.3821', ' 360.3821')),
        ):
            with self.subTest(line=line), self.assertRaises((ValueError, so.CollectionError)):
                so.pair_tles('\n'.join([first, line, *rest]).encode(), ('57176', '62863'))

    def test_extended_geometry_and_legacy_parser(self):
        event = so.parse_page(PAGE.decode())[0]
        event['received'] = CLOCK.isoformat()
        cfg = self.pipeline().settings

        def check(row, settings=cfg):
            return so.assess(row, EXTENDED, event['received'], settings)

        self.assertEqual(check(event, dict(cfg, parser=1))['status'], 'format')
        result = check(event)
        self.assertEqual(result['status'], 'valid')
        self.assertAlmostEqual(result['source_geometry']['distance_error_m'], -0.5081, places=3)
        self.assertAlmostEqual(result['geometry']['distance_error_m'], -0.1651, places=3)
        self.assertEqual(result['normalization']['57176']['source_eccentricity'], '00101184')
        # Fail if either version alone disagrees with the report.
        for distance, original, rounded in [('0.0126', True, False), ('0.0146', False, True)]:
            failed = check(dict(event, range_text=distance))
            self.assertEqual(failed['status'], 'geometry')
            self.assertEqual((failed['source_passed'], failed['output_passed']), (original, rounded))

    def test_extended_batch_readback(self):
        from collection_review import check_features

        self.get.side_effect = [response(PAGE), response(EXTENDED), response(PAGE)]
        rows = self.pipeline().collect('ok')
        self.assertEqual(len(rows), 1)
        self.assertEqual(self.get.call_count, 3)
        self.assertEqual(
            self.get.call_args_list[1].args[0], so.BASE + 'data.php?CATNR=57176,62863&FORMAT=2LE'
        )
        self.assertEqual(tuple(rows[0]), so.KEYS)
        self.assertEqual(rows[0]['pc_gt'], '2.810E-01')
        self.assertTrue(all(len(l) == 69 for k in ('sat_1', 'sat_2') for l in rows[0][k]))
        self.assertEqual((self.batch / 'raw' / so.sha(EXTENDED)).read_bytes(), EXTENDED)
        self.assertEqual(dc.load_batch(self.batch), rows)
        self.assertEqual(check_features(self.batch, dc.read_config())['shape'], [1, 85, 44])
        report = dc.read_config(self.batch / 'audit/report.json')
        self.assertEqual(report['normalization']['both_passed'], 1)
        self.assertAlmostEqual(report['normalization']['max_abs_delta']['distance_m'], 0.3430, places=3)

    def test_seal(self):
        self.get.side_effect = [
            response(PAGE),
            response(LINES),
            response(PAGE.replace(b'16:15', b'16:16')),
        ]
        self.assertEqual(self.pipeline().collect('ok'), [])
        self.assertEqual(
            dc.read_config(self.batch / 'audit/events.json')[0]['status'], 'unverified_version'
        )

    def test_multiple_tcas(self):
        page = HEADER + BODY.replace(b'26.964', b'26.984') + BODY + BODY + b'</table>' + VERSION
        self.get.side_effect = [response(page), response(LINES), response(page)]
        self.assertEqual(len(self.pipeline().collect('ok')), 1)
        self.assertEqual(
            [e['status'] for e in dc.read_config(self.batch / 'audit/events.json')],
            ['geometry', 'valid', 'duplicates'],
        )

    def test_interruptions(self):
        self.get.side_effect = [response(PAGE), KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            self.pipeline().collect('ok')
        with self.assertRaises(ValueError):
            self.pipeline(seed=0).collect('ok', True)
        self.get.side_effect = fixture
        with patch.object(Path, 'rename', side_effect=OSError):
            with self.assertRaises(OSError):
                self.pipeline().collect('ok', True)
        self.assertFalse(self.batch.exists())
        self.get.reset_mock()
        self.assertEqual(len(self.pipeline().collect('ok', True)), 1)
        self.get.assert_not_called()

    def test_filter_source(self):
        for i, (k, v) in enumerate(
            [
                (b'57176', b'100001'),
                (b'14.777', b'0.999'),
                (b'2.810E-01', b'9.9E-09'),
                (b'data.php', b'https://bad.test/data.php'),
            ]
        ):
            page = PAGE.replace(k, v)
            self.get.side_effect = [response(page), response(page)]
            self.assertEqual(self.pipeline().collect(str(i)), [])

    def test_calendar_independent_resume(self):
        self.get.side_effect = [response(PAGE), KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            self.pipeline().collect('ok')
        self.clock = dc.sm.time_utc('2027-01-01')
        self.get.side_effect = fixture
        pipe = self.pipeline()
        pipe.collect()
        self.assertEqual(pipe.name, 'ok')
        self.assertTrue(self.batch.exists())
        for name in ('day', 'later'):
            self.pipeline().collect(name)
            self.assertTrue((self.batch.parent / name).exists())

    def test_no_quota(self):
        from sgp4.io import fix_checksum

        bodies = []
        orbits = {}
        for i in range(6):
            sid = str(57176 + i)
            bodies.append(BODY.replace(b'57176', sid.encode()))
            orbits[URL.replace('57176', sid)] = b'\n'.join(
                fix_checksum(line.replace('57176', sid)).encode()
                for line in LINES.decode().splitlines()
            )
        page = HEADER + b''.join(bodies) + b'</table>' + VERSION
        self.get.side_effect = lambda url, **kw: response(orbits.get(url, page))
        rows = self.pipeline().collect('ok')
        self.assertEqual(len(rows), 6)
        self.assertEqual(dc.load_batch(self.batch, 'pool'), rows)
        self.assertTrue(all(tuple(row) == so.KEYS for row in rows))
        self.get.reset_mock()
        page = page.replace(b'16:15', b'16:16')
        pipe = self.pipeline(enabled=False)
        self.assertEqual(pipe.collect('later'), [])
        self.assertEqual(self.get.call_count, 2)
        self.assertEqual([e['status'] for e in pipe.audit], ['historical_duplicate'] * 6)

    def test_partial_report_continues(self):
        from sgp4.io import fix_checksum

        page = HEADER + BODY + BODY.replace(b'57176', b'57177') + b'</table>' + VERSION
        alternate = b'\n'.join(
            fix_checksum(line.replace('57176', '57177')).encode()
            for line in LINES.decode().splitlines()
        )
        self.get.side_effect = [
            response(page),
            response(LINES),
            response(page),
            response(page),
            response(alternate),
            response(page),
        ]
        for name, sid in [('ok', '57176'), ('more', '57177')]:
            rows = self.pipeline(enabled=False, http_budget=3).collect(name)
            self.assertEqual(len(rows), 1)
            self.assertIn(sid, rows[0]['sat_1'][0])
        from collection_review import replay_decisions

        self.assertEqual(replay_decisions(self.batch.parent / 'more')['historical_duplicate'], 1)

    def test_parallel_writer(self):
        with dc.writer_lock(self.root / dc.STATE_DIR), self.assertRaises(OSError):
            self.pipeline().collect('ok')
        self.get.assert_not_called()

    def test_dedup_tolerance(self):
        e = so.parse_page(PAGE.decode())[0]
        near = dict(e, TCA=e['TCA'].replace('26.964', '27.964'))
        for tolerance, unique in [(0, True), (1, False)]:
            anchors = dc.sm.Anchors([], tolerance)
            anchors.assign(e)
            self.assertEqual(anchors.assign(near)[1], unique)

    def test_configuration(self):
        for cfg in (
            dict(batch_size=4),
            dict(filters=dict(min_pc=0)),
            dict(request=dict(max_attempts=0)),
            dict(diversity=dict(enabled=1)),
        ):
            with self.assertRaises(ValueError):
                dc.DataCollectionPipeline(cfg)
        for i, options in enumerate(
            [dict(min_pc=0.3), dict(min_relative_speed_km_s=15), dict(max_norad_digits=4)]
        ):
            self.assertEqual(self.pipeline(**options).collect(str(i)), [])

    def test_readback(self):
        from collection_review import check_features
        from feature_generator import verified_inputs

        self.pipeline().collect('ok')
        cfg = dc.read_config()
        cfg['data_collection']['root'] = str(self.root)
        self.assertEqual(len(list(verified_inputs(cfg, 'pool'))), 1)
        self.assertEqual(check_features(self.batch, cfg)['shape'], [1, 85, 44])
        with self.assertRaises(ValueError):
            dc.load_batch(self.batch, 'test')
        (self.batch / 'raw' / so.sha(LINES)).write_bytes(LINES + b' ')
        with self.assertRaises(ValueError):
            dc.load_batch(self.batch)

    def test_dse_and_geometry(self):
        event = so.parse_page(PAGE.decode())[0]
        event['received'] = CLOCK.isoformat()
        settings = self.pipeline().settings
        for updates, reason in [
            (dict(dse=['5.910', '6.187']), 'dse'),
            (dict(range_text='0.020'), 'geometry'),
            (dict(relative_speed_km_s=1.1), 'geometry'),
            (dict(dilution='1234'), 'valid'),
        ]:
            result = so.assess(dict(event, **updates), LINES, event['received'], settings)
            self.assertEqual(result['status'], reason)
        self.assertLess(abs(result['geometry']['dt_ms']), 1)
        self.assertEqual(
            so.parse_page(PAGE.replace(b'<td>5.906', b'<td class="green">5.906').decode())[0]['kinds'],
            ['SupGP', 'GP'],
        )

    def test_missing_version(self):
        self.get.side_effect = [response(PAGE), response(LINES), response(PAGE.replace(VERSION, b''))]
        self.assertEqual(self.pipeline().collect('ok'), [])
        self.assertFalse(dc.read_config(self.batch / 'audit/report.json')['sealed'])

    def test_committed_crash(self):
        save = dc.write_json

        def fail(path, value):
            if isinstance(value, dict) and value.get('stage') == 'done':
                raise OSError('disk')
            save(path, value)

        with patch.object(dc, 'write_json', side_effect=fail), self.assertRaises(OSError):
            self.pipeline().collect('ok')
        self.get.reset_mock()
        self.assertEqual(len(self.pipeline().collect('ok', True)), 1)
        self.get.assert_not_called()

    def test_round_robin(self):
        page = (
            HEADER
            + BODY.replace(b'57176', b'57177').replace(b'2.810E-01', b'2.810E-04')
            + BODY
            + b'</table>'
            + VERSION
        )
        self.get.side_effect = [response(page), response(b'FORMAT'), response(LINES), response(page)]
        self.assertEqual(len(self.pipeline().collect('ok')), 1)
        self.assertEqual(self.get.call_args_list[2].args[0], URL)

    def test_reorder_and_relabel(self):
        from sgp4.io import fix_checksum

        other = b'57177'
        page = (
            HEADER
            + BODY
            + BODY.replace(b'57176', other).replace(b'2.810', b'2.811')
            + b'</table>'
            + VERSION
        )
        alternate = '\n'.join(
            fix_checksum(line.replace('57176', '57177')) for line in LINES.decode().splitlines()
        ).encode()
        self.get.side_effect = [response(page), response(LINES), response(alternate), response(page)]
        rows = self.pipeline(enabled=False).collect('ok')
        self.assertEqual(len(rows), 2)
        target = next((self.batch / 'data').glob('*.json'))
        target.write_bytes(so.encode(rows[::-1]))
        self.assertEqual(dc.load_batch(self.batch), rows[::-1])
        for key in ('pc_gt', 'sat_1'):
            swapped = [dict(row, **{key: rows[1 - i][key]}) for i, row in enumerate(rows)]
            target.write_bytes(so.encode(swapped))
            with self.assertRaises(ValueError):
                dc.load_batch(self.batch)

    def test_historical_mismatch(self):
        raw = b"""1 58006U 23153R   26348.11833035 -.00002957  00000+0 -97991-4 0  9993
2 58006  42.9980 256.7353 0000461 327.6955  32.3868 15.27583357178004
1 67107U 25299F   26348.13996644  .00010982  00000+0  40835-3 0  9995
2 67107  42.9924  30.8758 0000985 155.4098 204.6801 15.27552700 55856"""
        tle = so.pair_tles(raw, ['58006', '67107'])
        tca = dc.sm.time_utc('2026-12-17 18:35:16.988')
        g = so.geometry(tle, tca)
        self.assertAlmostEqual(g['distance_km'], 129.320, places=3)
        self.assertGreater(
            abs(g['distance_km'] - 0.189) * 1000, self.pipeline().settings['max_distance_m']
        )

    def test_failure_and_cooldown(self):
        self.get.side_effect = [response(b'', 403)]
        with self.assertRaises(so.CollectionError):
            self.pipeline().collect('ok')
        with self.assertRaisesRegex(so.CollectionError, 'cooldown'):
            self.pipeline().collect('ok', True)
        self.assertEqual(self.get.call_count, 1)

    def test_version_flip_in_expansion(self):
        self.get.side_effect = [response(PAGE), response(PAGE.replace(b'16:15', b'16:16'))]
        pipe = dc.DataCollectionPipeline(dict(root=self.root), clock=lambda: CLOCK)
        self.assertEqual(pipe.collect('ok'), [])
        self.assertEqual(pipe.stop_reason, 'report_changed')
        self.assertEqual(self.get.call_count, 2)

    def test_truncation(self):
        self.pipeline().collect('ok')
        page = dc.read_config(self.batch / 'audit/report.json')['pages'][0]
        self.assertEqual(
            (page['target'], page['limit'], page['parsed'], page['used']), (1000, 1000, 1, 1)
        )

    def test_budget(self):
        self.get.side_effect = [response(PAGE), requests.Timeout(), response(PAGE)]
        self.assertEqual(self.pipeline(http_budget=3).collect('ok'), [])
        self.assertEqual(self.get.call_count, 3)
