"""Offline, bounded comparison using synthetic pairs made from the frozen TLE fixture."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from sgp4.io import fix_checksum
from tests import legacy_collection as dc
import sampling as sm


FIX = Path(__file__).parent / 'fixtures' / 'tle'
PAGE = (FIX/'page.html').read_text()
ROW = json.loads((FIX/'reference.json').read_bytes())['output'][0]
BUDGET = 16
CLOCK = sm.time_utc('2026-05-29')
# The high-tail seed graph is closed. Legacy expansion repeats these same edges.
EDGES = [(1,2,'1'), (3,4,'0.9'), (2,3,'0.8'),
         (5,6,'1e-3'), (7,8,'4.5e-3'), (9,10,'1e-8'),
         (5,7,'3e-3'), (6,8,'3.5e-3'), (9,11,'2e-8'), (1,4,'0.7')]


def page(sid=None):
    prefix, rows = PAGE.split('<tr><td>GP')
    body = '<tr><td>GP' + rows.split('</table>')[0]
    return prefix + ''.join(body.replace('62612',str(a)).replace('67937',str(b))
                            .replace('1.000E+00',pc)
                            for a,b,pc in EDGES if sid is None or sid in (a,b)) + '</table></html>'


def fixture(url, **kwargs):
    if url == dc.SEEDS:
        text = page()
    elif url.startswith(dc.TABLE):
        text = page(int(url.split('CATNR=')[1].split(',')[0]))
    elif url.startswith(dc.TLE.split('{')[0]):
        sid = int(url.split('CATNR=')[1].split('&')[0])
        lines = ROW['sat_1' if sid%2 else 'sat_2']
        text = 'No GP data found' if sid == 3 else '\n'.join(
            fix_checksum(line[:2] + f'{sid:05d}' + line[7:]) for line in lines)
    else:
        raise AssertionError(url)
    return SimpleNamespace(status_code=200, text=text, content=text.encode(), headers={})


def original():
    """Replay the previous two-tail collector on this closed graph until exhausted."""
    events, queried = {}, set()
    collector = dc.DataCollectionPipeline(dict(http_budget=BUDGET, expansion_budget=BUDGET),
                                          clock=lambda: CLOCK)

    def accept(url):
        for e in dc.parse_page(collector._get_with_retry(url).text):
            if (max(map(len, sm.pair(e))) <= 5 and e['relative_speed_km_s'] >= 1
                    and (e['Pc_gt'] < 1e-8 or e['Pc_gt'] > .005)):
                events.setdefault((*sm.ordered(e), e['TCA']), e)

    accept(dc.SEEDS)
    while collector.stats['requests'] < BUDGET:
        ids = {s for e in events.values() for s in sm.pair(e)}
        if ids == queried:
            break
        for sid in sorted(ids-queried):
            if collector.stats['requests'] == BUDGET:
                break
            accept(dc.TABLE+f'CATNR={sid},&ORDER=MAXPROB&MAX=100')
            queried.add(sid)
    for sid in sorted(queried):
        if collector.stats['requests'] == BUDGET:
            break
        collector.fetch_tle(sid)
    return dict(requests=collector.stats['requests'],
                missing_tle=sum(any(s in collector.unavailable for s in sm.pair(e))
                                for e in events.values()),
                written=sum(all(s in collector.tle_cache for s in sm.pair(e))
                            for e in events.values()))


def replay():
    with tempfile.TemporaryDirectory() as tmp, patch.object(dc.requests,'get',side_effect=fixture), \
            patch.object(dc.time, 'sleep'), patch('builtins.print'):
        old = original()
        cfg = dict(paths=dict(raw=tmp), http_budget=BUDGET)
        dc.DataCollectionPipeline(cfg,clock=lambda: CLOCK).collect('replay')
        run = Path(tmp)/'.collection'/'replay'
        report = json.loads((run/'report.json').read_bytes())
        pool = dc.verified(run/'index.json')['events']
        new = dict(requests=report['counts']['requests'], missing_tle=report['missing_tle'],
                   written=report['written'])
        return dict(initial_page_sha256=dc.digest(page().encode()), budget=BUDGET,
                    original=old, stratified=new, pool_size=len(pool),
                    quota=[row['quota'] for row in report['bins']], comparison=report['comparison'])


if __name__ == '__main__':
    print(json.dumps(replay(), indent=2))


