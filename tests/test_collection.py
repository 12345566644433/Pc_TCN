import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import requests
from sgp4.io import fix_checksum

from tests import legacy_collection as dc


FIX = Path(__file__).parent / 'fixtures' / 'tle'
PAGE = (FIX / 'page.html').read_text()
REF = json.loads((FIX / 'reference.json').read_bytes())
ROW = REF['output'][0]
EXTRA = PAGE.replace('62612', '12345').replace('02.053', '03.053')
LAST = EXTRA.replace('03.053', '04.053')


def response(text='', code=200, **headers):
    return Mock(status_code=code, text=text, headers=headers)


def original(url, **kwargs):
    if url == dc.SEEDS or url in REF['urls'][1:3]:
        return response(PAGE)
    sid = url.split('CATNR=')[1].split('&')[0]
    return response((FIX / f'{sid}.tle').read_text())


def extended(url, **kwargs):
    if 'CATNR=67937,' in url:
        return response(EXTRA)
    if 'CATNR=12345,' in url:
        return response(LAST)
    if url == dc.TLE.format('12345'):
        return response('\n'.join(fix_checksum(line.replace('62612', '12345'))
                                  for line in ROW['sat_1']))
    return original(url, **kwargs)


class CollectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.now = dc.sm.time_utc('2026-05-29')
        self.cfg = dict(paths={'raw': tmp.name}, **dc.read_config()['data_collection'])
        self.sleep = self.start_patch('tests.legacy_collection.time.sleep')
        self.get = self.start_patch('tests.legacy_collection.requests.get')
        self.get.side_effect = original
        self.start_patch('builtins.print')

    def start_patch(self, name):
        obj = patch(name)
        self.addCleanup(obj.stop)
        return obj.start()

    def pipeline(self, **kw):
        return dc.DataCollectionPipeline({**self.cfg, **kw}, clock=lambda: self.now,
                                         holdout=kw.get('holdout', False))

    def read(self, name, kind='report'):
        return json.loads((self.root / '.collection' / name / f'{kind}.json').read_bytes())

    def disk(self, name):
        return json.loads((self.root / f'collected_tle_datas_{name}.json').read_bytes())

    def test_reference_and_downstream(self):
        from feature_generator import generate_features
        self.assertEqual(self.pipeline().collect('normal'), REF['output'])
        self.assertCountEqual([call.args[0] for call in self.get.call_args_list], [dc.SEEDS, *REF['urls'][1:]])
        self.assertEqual(self.sleep.call_count, 4)
        self.assertEqual(self.read('normal')['stop_reason'], 'expansion_budget')
        self.assertEqual(self.read('normal')['counts']['duplicates'], 2)
        self.assertEqual(len(list(self.root.glob('*.json'))), 1)
        data = self.disk('normal')
        self.assertEqual(data, REF['output'])
        x, y = generate_features(data, dc.read_config())
        self.assertEqual(x.shape, (1, 85, 44))
        self.assertEqual(y.tolist(), [1.0])

    def test_sufficient_and_last_expansion(self):
        self.pipeline(min_samples_per_bin=0).collect('enough')
        self.assertEqual(self.read('enough')['stop_reason'], 'sufficient')
        self.assertEqual(self.disk('enough'), [])
        self.get.assert_not_called()
        self.get.side_effect = extended
        self.pipeline(max_iterations=1, expansion_budget=5).collect('last')
        self.assertEqual(self.read('last')['stop_reason'], 'max_iterations')
        self.assertIn('2026-05-30 00:34:03.053', [e['TCA'] for e in self.disk('last')])
        self.assertEqual(len(self.disk('last')), 2)

    def test_interruption_at_each_request(self):
        self.cfg.update(expansion_budget=6)
        self.get.side_effect = extended
        expected = self.pipeline(max_iterations=1).collect('clean')
        requests_made = self.get.call_count
        for i in range(requests_made):
            with self.subTest(i=i):
                self.cfg['paths'] = dict(raw=str(self.root / str(i)))
                name = f'break{i}'
                self.get.reset_mock()
                def interrupt(url, **kwargs):
                    if self.get.call_count == i + 1:
                        raise KeyboardInterrupt
                    return extended(url, **kwargs)
                self.get.side_effect = interrupt
                with self.assertRaises(KeyboardInterrupt):
                    self.pipeline(max_iterations=1).collect(name)
                with self.assertRaises(ValueError):
                    self.pipeline(max_iterations=2).collect(name, resume=True)
                self.get.side_effect = extended
                for _ in range(2):
                    self.assertEqual(self.pipeline(max_iterations=1).collect(name, resume=True), expected)
                self.assertEqual(self.get.call_count, requests_made + 1)
                self.assertEqual(json.loads((self.root/str(i)/f'collected_tle_datas_{name}.json').read_bytes()), expected)

    def test_atomic_failure_and_conflict(self):
        replace = dc.os.replace
        def fail(src, dst):
            if dst.parent == self.root:
                raise OSError('disk full')
            replace(src, dst)
        with patch.object(dc.os, 'replace', fail), self.assertRaises(OSError):
            self.pipeline().collect('write')
        self.assertFalse(list(self.root.glob('*.json')))
        self.assertEqual(self.read('write', 'checkpoint')['stage'], 'publish')
        self.get.reset_mock()
        self.pipeline().collect('write', resume=True)
        self.get.assert_not_called()
        with self.assertRaises(FileExistsError):
            self.pipeline().collect('write')
        with patch.object(dc.os, 'replace', fail), self.assertRaises(OSError):
            dc.write_json(next(self.root.glob('*.json')), [])
        self.assertEqual(self.disk('write'), [ROW])

    def test_network_limits(self):
        for failure in (requests.Timeout(), requests.ConnectionError(), response(code=503),
                        response(code=429)):
            self.get.reset_mock()
            self.get.side_effect = [failure]*3
            with self.assertRaises(dc.CollectionError):
                self.pipeline().initialize_seed_pool()
            self.assertEqual(self.get.call_count, 3)
        self.get.side_effect = [response(code=429, **{'Retry-After': '41'}), response(PAGE)]
        self.pipeline().initialize_seed_pool()
        self.assertAlmostEqual(self.sleep.call_args.args[0], 41, delta=1)

    def test_ban_and_cooldown_survive_restart(self):
        self.get.side_effect = [response(code=403)]
        for resume in (False, True):
            with self.assertRaises(dc.CollectionError):
                self.pipeline().collect('blocked', resume=resume)
        self.assertEqual(self.get.call_count, 1)
        self.assertEqual(self.read('blocked','checkpoint')['stats']['HTTP 403'], 1)
        self.sleep.assert_not_called()

    def test_failed_page_resumable(self):
        self.get.side_effect = [response(PAGE), response('invalid')]
        with self.assertRaises(dc.CollectionError):
            self.pipeline().collect('page')
        state = self.read('page', 'checkpoint')
        self.assertEqual(state['queried'], [])
        self.assertEqual(state['pending'][0], '62612')
        self.get.side_effect = original
        self.assertEqual(self.pipeline().collect('page', resume=True), [ROW])

    def test_relative_speed_filter(self):
        slow = PAGE.replace('<td>1</td>', '<td>0.999</td>')
        self.get.side_effect = [response(slow)]
        self.assertEqual(self.pipeline().collect('slow'), [])
        self.assertEqual(self.get.call_count, 1)
        self.assertEqual(self.read('slow')['counts']['speed_filtered'], 1)
        self.assertEqual(self.read('slow', 'checkpoint')['seeds'], [])

        # The first query after initialization adds a slow pair with a new object.
        self.get.side_effect = [
            response(PAGE), response(PAGE.replace('<td>1</td>', '<td>1.001</td>')),
            response(EXTRA.replace('<td>1</td>', '<td>0</td>')),
            original(REF['urls'][3]), original(REF['urls'][4])]
        self.assertEqual(self.pipeline().collect('mixed'), [ROW])
        report = self.read('mixed')
        self.assertEqual(report['counts']['received'], 3)
        self.assertEqual(report['counts']['speed_filtered'], 1)
        self.assertEqual(report['counts']['duplicates'], 1)
        self.assertEqual(report['unique'], 1)
        self.assertNotIn('12345', self.read('mixed', 'checkpoint')['seeds'])

    def test_norad_filter_rejects_entire_pair(self):
        for sid in ('62612', '67937'):
            self.get.reset_mock()
            self.get.side_effect = [response(PAGE.replace(sid, '100000'))]
            self.assertEqual(self.pipeline().collect(sid), [])
            self.assertEqual(self.get.call_count, 1)
            self.assertEqual(self.read(sid, 'checkpoint')['seeds'], [])
            self.assertEqual(self.read(sid)['counts']['norad_filtered'], 1)
        c = self.pipeline()
        c._accept(dc.parse_page(PAGE.replace('62612', '99999')))
        self.assertEqual(c.seed_pool, {'99999', '67937'})

    def test_expansion_filters_before_seeding(self):
        self.get.side_effect = [
            response(PAGE), response(PAGE.replace('67937', '100057')),
            response(EXTRA.replace('1.000E+00', '5e-9')),
            original(REF['urls'][3]), original(REF['urls'][4])]
        self.assertEqual(self.pipeline().collect('expand'), [ROW])
        self.assertEqual(self.read('expand', 'checkpoint')['seeds'], ['62612', '67937'])
        report = self.read('expand')
        self.assertEqual(report['counts']['norad_filtered'], 1)
        self.assertEqual(report['counts']['pc_filtered'], 1)
        self.assertEqual(report['unique'], 1)
        self.assertEqual(self.get.call_count, 5)

    def test_invalid_relative_speed(self):
        for speed in ('', 'NaN', 'inf', '-1', 'unknown'):
            with self.assertRaises(dc.CollectionError):
                dc.parse_page(PAGE.replace('<td>1</td>', f'<td>{speed}</td>'))
        with self.assertRaises(dc.CollectionError):
            dc.parse_page(PAGE.replace('km/sec', 'm/sec'))

    def test_page_validation(self):
        empty = PAGE[:PAGE.index('<tr><td>GP')] + '</table></html>'
        self.assertEqual(dc.parse_page(empty), [])
        for bad in ('', 'Access denied', PAGE.replace('Max Probability', 'Distance'),
                    PAGE.replace('1.000E+00', 'NaN'), PAGE.replace('1.000E+00', '-1'),
                    PAGE.replace('2026-05', '2026-13'), PAGE.replace('62612', '62x'),
                    PAGE[:PAGE.index('<tr><td>50')], PAGE.replace('rowspan=2>2026','>2026')):
            with self.assertRaises(dc.CollectionError):
                dc.parse_page(bad)
        table = PAGE[PAGE.rindex('<table>')+7:PAGE.rindex('</table>')]
        repeated = PAGE.replace('</table></html>', table+'</table></html>')
        self.assertEqual(len(dc.parse_page(repeated)), 2)
        self.assertEqual(dc.parse_page(PAGE.replace('62612','100057'))[0]['norad_id_1'],'100057')

    def test_missing_and_bad_tle(self):
        self.get.side_effect = lambda url, **kw: (response('No GP data found', 404)
            if url == dc.TLE.format('62612') else original(url))
        self.assertEqual(self.pipeline().collect('missing'), [])
        self.assertEqual(self.read('missing')['missing_tle'], 1)
        c = self.pipeline()
        self.assertIsNone(c.fetch_tle('340000'))
        self.assertIn('340000', c.unavailable)
        lines = ROW['sat_1']
        for bad in [lines[:1], lines[::-1], ROW['sat_2'], [lines[0], ROW['sat_2'][1]],
                    [lines[0][:-1]+'9',lines[1]], ['error']]:
            self.get.side_effect = [response('\n'.join(bad))]
            with self.assertRaises(dc.CollectionError):
                c.fetch_tle('62612')
            self.assertNotIn('62612', c.tle_cache)
        self.get.side_effect = original
        self.assertEqual(c.fetch_tle('62612'), lines)

    def test_bins_filter_and_identity(self):
        c = self.pipeline()
        for bounds in dc.BINS:
            self.assertEqual(c.get_bin_for_probability(bounds[0]), bounds)
        self.assertEqual(c.get_bin_for_probability(1), (1e-1, 1))
        self.assertIsNone(c.get_bin_for_probability(0))
        for pc, keep in [(0,False),(1e-8,True),(5e-3,True),(5.1e-3,True),(1,True)]:
            self.assertEqual(c._eligible(dict(Pc_gt=pc)), keep)
        event = dc.parse_page(PAGE)[0]
        c._accept([event,dict(event,norad_id_1='67937',norad_id_2='62612')])
        self.assertEqual(len(c.all_data), 1)
        self.assertEqual(c.stats['duplicates'], 1)

    def test_recover_bad_tle(self):
        def broken(url, **kwargs):
            if url == dc.TLE.format('67937'):
                return response('bad TLE')
            return original(url, **kwargs)
        self.get.side_effect = broken
        with self.assertRaises(dc.CollectionError):
            self.pipeline().collect('tle')
        state = self.read('tle', 'checkpoint')
        self.assertEqual(list(state['tle']), ['62612'])
        self.assertIn('67937', state['error'])
        self.get.reset_mock()
        self.get.side_effect = original
        self.assertEqual(self.pipeline().collect('tle', resume=True), [ROW])
        self.assertEqual(self.get.call_count, 1)
        self.assertEqual(self.read('tle')['failures'][0]['stage'], 'tle')

    def test_filter_counts_and_initial_empty(self):
        self.get.side_effect = lambda *a, **kw: response(PAGE.replace('1.000E+00','9.99e-9'))
        self.assertEqual(self.pipeline().collect('filtered'), [])
        report = self.read('filtered')
        self.assertEqual((report['filtered'], report['missing_tle'], report['written']), (1,0,0))
        self.assertEqual(self.get.call_count, 1)
        self.assertEqual(self.read('filtered', 'checkpoint')['seeds'], [])
        self.get.side_effect = [response(PAGE[:PAGE.index('<tr><td>GP')] + '</table></html>')]
        self.pipeline().collect('empty')
        self.assertEqual(self.read('empty')['counts']['empty_pages'], 1)
        self.assertEqual(self.disk('empty'), [])

    def test_retry_budgets(self):
        self.get.side_effect = [response(PAGE), response(code=503), response(code=503),
                                original(REF['urls'][3]), original(REF['urls'][4])]
        self.assertEqual(self.pipeline(http_budget=5).collect('cap'), [ROW])
        report = self.read('cap')
        self.assertEqual(report['counts']['expansion_requests'], 2)
        self.assertEqual(report['counts']['requests'], 5)
        self.assertEqual(report['stop_reason'], 'http_budget')
        self.assertEqual(report['bins'][7]['remaining'], 29)
        self.assertEqual(report['pending_tle'], [])
        self.assertEqual(self.get.call_count, 5)

    def test_new_batch_and_anchors(self):
        self.assertEqual(self.pipeline().collect('first'), [ROW])
        drift = PAGE.replace('02.053', '57.053').replace('1.000E+00', '1e-8')
        self.get.side_effect = [response(drift)]
        self.assertEqual(self.pipeline().collect('drift'), [])
        self.assertEqual(self.read('drift')['bins'][0]['duplicates'], 1)
        self.assertEqual(self.read('drift')['bins'][7]['gap_before'], 29)
        second = PAGE.replace('34:02', '35:03')
        self.get.side_effect = [response(second), original(REF['urls'][3]), original(REF['urls'][4])]
        self.assertEqual(len(self.pipeline(expansion_budget=0).collect('next')), 1)
        self.assertEqual(self.read('next')['bins'][7]['remaining'], 28)
        self.assertEqual(self.pipeline().collect('first', resume=True), [ROW])

    def test_first_valid_snapshot_after_tle_fetch(self):
        self.now = dc.sm.time_utc('2026-05-30 00:33:59')
        later = PAGE.replace('02.053', '57.053').replace('1.000E+00', '1e-8')
        page = PAGE.replace('</table></html>', later[later.index('<tr><td>GP'):])

        def delayed(url, **kwargs):
            if url == dc.SEEDS:
                return response(page)
            self.now = dc.sm.time_utc('2026-05-30 00:34:10')
            return original(url)

        self.get.side_effect = delayed
        expected = [dict(ROW, TCA='2026-05-30 00:34:57.053', pc_gt='1e-8')]
        for resume in (False, True):
            result = self.pipeline(expansion_budget=0).collect('promoted', resume=resume)
            self.assertEqual(result, expected)
        self.assertEqual(self.get.call_count, 3)
        report = self.read('promoted')
        self.assertEqual(report['bins'][7]['invalid_time'], 1)
        self.assertEqual(report['bins'][7]['quota'], 0)
        self.assertEqual(report['bins'][0]['written'], 1)
        self.assertEqual(report['counts']['duplicates'], 0)
        index = self.read('promoted','index')
        self.assertEqual(len(index['events']), 1)
        self.assertEqual(index['events'][0]['layer'], 0)
        self.assertIn('00:34:57', index['selected'][0])

    def test_uncommitted_publication_blocks_new_batch(self):
        replace = dc.os.replace
        for artifact in ('report.json', 'index.json'):
            with self.subTest(artifact=artifact):
                self.cfg['paths'] = dict(raw=str(self.root / artifact))
                old = self.root/artifact/'.collection'/'legacy'
                old.mkdir(parents=True)
                (old/'checkpoint.json').write_text('{"settings":{"version":3}}')

                def fail(src, dst):
                    if dst.name == artifact:
                        raise OSError('disk full')
                    replace(src, dst)

                with patch.object(dc.os, 'replace', fail), self.assertRaises(OSError):
                    self.pipeline().collect('incomplete')
                self.get.reset_mock()
                with self.assertRaisesRegex(ValueError, '--resume incomplete'):
                    self.pipeline().collect('conflict')
                self.assertEqual(self.pipeline().collect('incomplete', resume=True), [ROW])
                self.get.assert_not_called()
                self.assertEqual(self.pipeline().collect('next'), [])
                self.assertEqual(self.get.call_count, 1)

    def test_pair_with_separate_encounters_shares_tle(self):
        later = PAGE.replace('34:02.053', '35:03.053')
        page = PAGE.replace('</table></html>', later[later.index('<tr><td>GP'):])
        self.get.side_effect = [response(page), original(REF['urls'][3]), original(REF['urls'][4])]
        result = self.pipeline(expansion_budget=0).collect('two')
        self.assertEqual(len(result), 2)
        self.assertEqual(len({e['TCA'] for e in result}), 2)
        self.assertEqual(self.get.call_count, 3)

    def test_unfinished_validation_does_not_block_test(self):
        self.now = dc.sm.time_utc('2027-01-31')
        self.get.side_effect = [response(code=403), response(PAGE)]
        with self.assertRaises(dc.CollectionError):
            self.pipeline(holdout=True).collect('validation')
        self.now = dc.sm.time_utc('2027-02-01')
        self.assertEqual(self.pipeline(holdout=True).collect('test'), [])
        with self.assertRaisesRegex(ValueError, 'quarantined'):
            self.pipeline(holdout=True).collect('validation', resume=True)

    def test_training_quarantine_during_suspended_holdout(self):
        legacy = self.root/'collected_tle_datas_legacy.json'
        legacy.write_text('[]')
        write = dc.write_json

        def interrupt_index(path, data):
            if path.name == 'index.json':
                raise KeyboardInterrupt
            write(path, data)

        with patch.object(dc, 'write_json', interrupt_index), self.assertRaises(KeyboardInterrupt):
            self.pipeline().collect('training')
        self.assertEqual(self.disk('training'), [ROW])
        self.now = dc.sm.time_utc('2027-01-01')
        self.get.side_effect = [KeyboardInterrupt]
        with self.assertRaises(KeyboardInterrupt):
            self.pipeline(holdout=True).collect('validation')
        run = self.root/'.holdout'/'.collection'/'validation'
        history = dc.verified(run/'history.json')
        self.assertEqual(history['unknown_time'], {legacy.name: dc.digest(legacy.read_bytes())})
        with self.assertRaisesRegex(ValueError, 'quarantined'):
            self.pipeline().collect('training', resume=True)
        self.assertFalse((self.root/'collected_tle_datas_training.json').exists())
        self.get.side_effect = [response(PAGE.replace('2026-05-30', '2027-01-02')),
                                original(REF['urls'][3]), original(REF['urls'][4])]
        self.assertEqual(len(self.pipeline(holdout=True).collect('validation', resume=True)), 1)
        self.assertEqual(dc.verified(run/'checkpoint.json')['stage'], 'done')

    def test_committed_index_before_final_checkpoint(self):
        write = dc.write_json

        def interrupt(path, data):
            if path.name == 'checkpoint.json' and data['stage'] == 'done':
                raise OSError('final checkpoint failed')
            write(path, data)

        with patch.object(dc, 'write_json', interrupt), self.assertRaises(OSError):
            self.pipeline().collect('committed')
        self.assertEqual(self.read('committed','checkpoint')['stage'], 'publish')
        self.assertEqual(self.pipeline().collect('newer'), [])
        self.get.reset_mock()
        with patch.object(dc, 'write_json', interrupt), self.assertRaises(OSError):
            self.pipeline().collect('committed', resume=True)
        self.now = dc.sm.time_utc('2027-01-01')
        run = self.root/'.collection'/'committed'
        for path in [run/'report.json', run/'index.json', self.root/'collected_tle_datas_committed.json']:
            original_data = path.read_bytes()
            path.write_text('[]')
            with self.assertRaises(FileExistsError):
                self.pipeline().collect('committed', resume=True)
            self.assertEqual(path.read_text(), '[]')
            path.write_bytes(original_data)
        self.assertEqual(self.read('committed','checkpoint')['stage'], 'publish')
        self.assertEqual(self.pipeline().collect('committed', resume=True), [ROW])
        self.assertEqual(self.read('committed','checkpoint')['stage'], 'done')
        with patch.object(dc, 'write_json') as save:
            self.assertEqual(self.pipeline().collect('committed', resume=True), [ROW])
            save.assert_not_called()
        self.get.assert_not_called()

    def test_holdout_initial_write_failure_does_not_claim_day(self):
        self.now = dc.sm.time_utc('2027-01-01')
        base = self.root/'.holdout'/'.collection'
        replace = dc.os.replace
        for artifact in ('history.json', 'checkpoint.json'):
            def fail(src, dst):
                if dst.name == artifact:
                    raise OSError('disk full')
                replace(src, dst)
            with patch.object(dc.os, 'replace', fail), self.assertRaises(OSError):
                self.pipeline(holdout=True).collect('first')
            self.assertFalse((base/'holdout-2027-01-01.txt').exists())
            self.get.assert_not_called()
        self.assertEqual(self.pipeline(holdout=True).collect('first'), [])
        self.assertEqual((base/'holdout-2027-01-01.txt').read_text(), 'first')
        with self.assertRaises(FileExistsError):
            self.pipeline(holdout=True).collect('duplicate')
        self.assertEqual(self.get.call_count, 1)

    def test_atomic_holdout_claim_before_and_after_publication(self):
        self.now = dc.sm.time_utc('2027-01-01')
        base = self.root/'.holdout'/'.collection'
        marker = base/'holdout-2027-01-01.txt'
        with patch.object(dc.os, 'fsync', side_effect=OSError('claim fsync failed')):
            base.mkdir(parents=True)
            with self.assertRaises(OSError):
                dc.claim_holdout(marker, 'first')
        self.assertFalse(marker.exists())
        self.assertFalse(list(base.glob('*.tmp')))
        with patch.object(dc, 'publish_exclusive', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.pipeline(holdout=True).collect('first')
        self.assertTrue((base/'first'/'checkpoint.json').exists())
        self.assertFalse(marker.exists())
        with self.assertRaisesRegex(ValueError, '--resume first'):
            self.pipeline(holdout=True).collect('second')

        link = dc.publish_exclusive

        def interrupt_after_link(source, destination):
            self.assertEqual(Path(source).read_text(), 'first')
            link(source, destination)
            raise KeyboardInterrupt

        with patch.object(dc, 'publish_exclusive', interrupt_after_link), self.assertRaises(KeyboardInterrupt):
            self.pipeline(holdout=True).collect('first', resume=True)
        self.assertEqual(marker.read_text(), 'first')
        with self.assertRaises(FileExistsError):
            self.pipeline(holdout=True).collect('second')
        self.get.assert_not_called()
        self.now = dc.sm.time_utc('2027-01-02')
        self.assertEqual(self.pipeline(holdout=True).collect('first', resume=True), [])
        self.assertEqual(self.pipeline(holdout=True).collect('second'), [])
        self.assertEqual((base/'holdout-2027-01-02.txt').read_text(), 'second')
        self.assertEqual(self.get.call_count, 2)

    def test_holdout_claim_race_preserves_owner(self):
        marker = self.root/'holdout.txt'

        def competing_claim(source, destination):
            destination.write_text('another')
            publish(source, destination)

        publish = dc.publish_exclusive
        with patch.object(dc, 'publish_exclusive', competing_claim), self.assertRaises(FileExistsError):
            dc.claim_holdout(marker, 'mine')
        self.assertEqual(marker.read_text(), 'another')

    def test_publication_crossing_split_is_isolated(self):
        write = dc.write_json
        for artifact in ('report.json', 'collected_tle_datas_late.json'):
            with self.subTest(artifact=artifact):
                root = self.root/artifact
                self.cfg['paths'] = dict(raw=str(root))
                self.now = dc.sm.time_utc('2026-05-29')

                def cross_after_write(path, data):
                    write(path, data)
                    if path.name == artifact:
                        self.now = dc.sm.time_utc('2027-01-01')

                with patch.object(dc, 'write_json', cross_after_write), self.assertRaisesRegex(
                        ValueError, 'quarantined'):
                    self.pipeline().collect('late')
                run = root/'.collection'/'late'
                self.assertFalse((run/'index.json').exists())
                self.assertFalse(list(root.glob('*.json')))
                self.assertEqual(dc.verified(run/'checkpoint.json')['stage'], 'quarantine')
                if artifact != 'report.json':
                    self.assertEqual(json.loads((run/'quarantined_output.json').read_bytes()), [ROW])

    def test_cross_boundary_and_holdout(self):
        self.now = dc.sm.time_utc('2026-12-31 23:59')
        self.get.side_effect = [response(code=403)]
        with self.assertRaises(dc.CollectionError):
            self.pipeline().collect('train')
        self.now = dc.sm.time_utc('2027-01-01')
        with self.assertRaises(ValueError):
            self.pipeline().collect('train', resume=True)
        self.assertEqual(self.read('train', 'checkpoint')['stage'], 'quarantine')
        with self.assertRaises(ValueError):
            self.pipeline().collect('late')
        self.get.reset_mock()
        self.get.side_effect = [response(PAGE.replace('2026-05-30','2027-01-02')),
                                original(REF['urls'][3]), original(REF['urls'][4])]
        self.assertEqual(len(self.pipeline(holdout=True, batch_size=0).collect('hold')), 1)
        self.assertEqual(self.get.call_count, 3)
        self.assertFalse(list(self.root.glob('*.json')))
        self.assertEqual(len(list((self.root/'.holdout'/'validation').glob('*.json'))), 1)
        with self.assertRaises(FileExistsError):
            self.pipeline(holdout=True).collect('twice')
        # Simulate a replaced holdout in an offline training replay.
        (self.root/'.holdout'/'.collection'/'hold'/'index.json').write_text('bad')
        self.now = dc.sm.time_utc('2026-05-29')
        self.get.side_effect = original
        self.assertEqual(self.pipeline().collect('isolated'), [ROW])

    def test_digest_and_epoch(self):
        self.now = dc.sm.time_utc('2026-05-01')
        self.assertEqual(self.pipeline().collect('future'), [])
        self.assertEqual(self.read('future')['bins'][7]['invalid_time'], 1)
        self.assertEqual(self.read('future','index')['events'], [])
        path = self.root/'.collection'/'future'/'checkpoint.json'
        path.write_text(path.read_text().replace('done', 'tle'))
        with self.assertRaisesRegex(ValueError, 'digest'):
            self.pipeline().collect('future', resume=True)

    def test_no_refill_in_last_round(self):
        p = self.pipeline(max_iterations=1, expansion_budget=50)
        p.split = 'train'
        p.iteration = 1
        p.reserve = ['12345']
        p.gaps = [1]*8
        p._expand()
        self.assertEqual((p.stage, p.pending, p.reserve), ('tle', [], ['12345']))


class SamplingTests(unittest.TestCase):
    def test_quota(self):
        allocate = dc.sm.allocate
        rows = [{'layer': 7}]
        self.assertEqual(allocate([30]*8, rows, 4), [0]*7+[4])
        self.assertEqual(allocate([30]*7+[1], rows, 4), [0]*7+[1])
        self.assertEqual(allocate([0]*8, rows, 4), [0]*8)
        rows += [{'layer': 1}, {'layer': 3}]
        self.assertEqual(allocate([30]*8, rows, 2), [0,1,0,1,0,0,0,0])
        self.assertEqual(allocate([0,1,0,2,0,0,0,7], rows, 4), [0,0,0,1,0,0,0,3])

    def test_distance_and_cycle(self):
        sm = dc.sm
        rows = [dict(layer=0, id=str(i), ids=['1',str(i+2)], cell=[i%2],
                     vector=[[i/10],[0],[0],['x']]) for i in range(11)]
        matrix = [[round(sm.distance(a,b), 3) for b in rows[:3]] for a in rows[:3]]
        self.assertEqual(matrix, [[0,.045,.09],[.045,0,.045],[.09,.045,0]])
        self.assertEqual(sm.distance(rows[0],dict(rows[0],Pc_gt=5e-8)), 0)
        self.assertEqual([e['id'] for e in sm.select(rows[1:], [2], rows[:1], 42, 'far')], ['10','5'])
        history = []
        for _ in range(10):
            history.extend(sm.select(rows, [1], history, 42))
            rows = [e for e in rows if e['id'] != history[-1]['id']]
        self.assertEqual(dc.Counter(e['method'] for e in history), dict(far=7,rare=2,random=1))
        stats = sm.compare(history, [4], [], 42)
        self.assertEqual(len(stats), 6)
        self.assertTrue(all(item['n'] == 4 for item in stats.values()))
        self.assertIsNone(sm.metrics(history[:1], history, [4])['nearest'])

    def test_anchor_tie_and_swap(self):
        sm = dc.sm
        e = dc.parse_page(PAGE)[0]
        a = sm.Anchors([])
        first = a.assign(e)[0]
        self.assertEqual(a.assign(dict(e,TCA=e['TCA'].replace('34:', '35:'))), (first, False))
        self.assertTrue(a.assign(dict(e,TCA=e['TCA'].replace('34:', '36:')))[1])
        self.assertEqual(a.assign(dict(e,TCA=e['TCA'].replace('34:', '35:'))), (first, False))
        e['received'] = '2026-05-29'
        tle = dict(zip(sm.pair(e), [ROW['sat_1'], ROW['sat_2']]))
        times = dict.fromkeys(sm.pair(e), e['received'])
        swapped = dict(e, norad_id_1='67937',norad_id_2='62612',
                       sat_name_1=e['sat_name_2'],sat_name_2=e['sat_name_1'])
        self.assertEqual(sm.features(e,tle,times), sm.features(swapped,tle,times))

    def test_seed_frequency_and_pair_cap(self):
        rows = [dict(layer=0,norad_id_1='1',norad_id_2=str(i),snapshot=str(i)) for i in range(2,7)]
        rows += [dict(rows[1], snapshot='9')]
        queue = list(dc.sm.schedule(rows, [4], [dict(ids=['2','8'])]))
        self.assertEqual([e['snapshot'] for e in queue], ['3','4','5'])


    def test_end_to_end_and_fixed_pool(self):
        from tests.replay_collection import replay
        result = replay()
        self.assertEqual(result['original'], dict(requests=9, written=2, missing_tle=2))
        self.assertEqual(result['stratified'], dict(requests=14, written=4, missing_tle=2))
        self.assertEqual(result['pool_size'], 8)
        self.assertEqual(result['quota'], [2,0,0,0,0,1,0,1])
        self.assertTrue(all(c['n'] == 4 for c in result['comparison'].values()))
        self.assertAlmostEqual(result['comparison']['mixed']['coverage'], 2/3)
        self.assertEqual(result['comparison']['mixed']['pairs'], 4)
