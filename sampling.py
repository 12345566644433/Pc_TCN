"""Deterministic, SOCRATES event identities and legacy sampling. All times are UTC."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import heapq
import math

from sgp4.api import Satrec, jday

BINS = [(10.0**i, 10.0**(i+1)) for i in range(-8, 0)]
CYCLE = ('far', 'far', 'rare', 'far', 'far', 'random', 'far', 'far', 'rare', 'far')


def layer(pc):
    return next((i for i, (lo, hi) in enumerate(BINS)
                 if lo <= pc < hi or pc == hi == 1), None)


def pair(event):
    return event['norad_id_1'], event['norad_id_2']


def ordered(event):
    return sorted(pair(event), key=int)


def time_utc(value):
    stamp = datetime.fromisoformat(value)
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp.astimezone(timezone.utc)


def fingerprint(event, seed):
    return hashlib.sha256(f"{seed}:{event['id']}".encode()).hexdigest()


class Anchors:
    """Only anchors enter the lookup, so A~B and B~C do not imply A~C."""
    def __init__(self, history, tolerance_s=60):
        self.tolerance = timedelta(seconds=tolerance_s)
        self.by_pair = defaultdict(list)
        for e in history:
            self.by_pair[tuple(e['ids'])].append((time_utc(e['TCA']), e['id']))

    def assign(self, event, *, insert=True):
        ids = tuple(ordered(event))
        tca = time_utc(event['TCA'])
        entries = self.by_pair[ids]
        nearest = min(entries, key=lambda x: (abs(x[0]-tca), x[0]), default=None)
        if nearest and abs(nearest[0]-tca) <= self.tolerance:
            return nearest[1], False
        identity = f'{ids[0]}-{ids[1]}@{tca.isoformat()}'
        if insert:
            entries.append((tca, identity))
        return identity, True


def allocate(gaps, events, target):
    layers = {e['layer'] for e in events}
    active = [g if i in layers else 0 for i, g in enumerate(gaps)]
    total = sum(active)
    n = min(target, total)
    if not n:
        return [0]*len(gaps)
    quota = [g*n//total for g in active]
    order = sorted(layers, key=lambda i: (-(active[i]*n % total), i))
    for i in order[:n-sum(quota)]:
        quota[i] += 1
    return quota


def schedule(events, quota, history, valid=None, unavailable=None):
    """Lazy re-ranking as frequencies increase. For TLE retrieval the caller
    updates valid counts and missing IDs between yields, including cache hits.
    """
    frequency = Counter(sid for item in history for sid in item['ids'])
    contributions = Counter()
    seen = set()
    queues = defaultdict(list)
    for e in events:
        if quota[e['layer']]:
            cost = sum(frequency[sid] for sid in pair(e))
            heapq.heappush(queues[e['layer']], (cost, e['snapshot'], e))
    scheduled = Counter()
    while queues:
        def remaining(i):
            return quota[i] - (scheduled[i] if valid is None else valid[i])

        order = sorted(queues, key=lambda i: (-remaining(i), i))
        if valid is not None:
            order = [i for i in order if valid[i] < 2*quota[i]]
            if any(remaining(i) > 0 for i in order):
                order = [i for i in order if remaining(i) > 0]
            if not order:
                return
        for i in order:
            if valid is not None and valid[i] >= 2*quota[i]:
                continue
            while queues[i]:
                cost, snapshot, e = heapq.heappop(queues[i])
                ids = tuple(ordered(e))
                if ids in seen or any(contributions[s] >= 3 or
                                      (unavailable and s in unavailable) for s in ids):
                    continue
                actual = sum(frequency[s] for s in ids)
                if cost < actual:
                    heapq.heappush(queues[i], (actual, snapshot, e))
                    continue
                seen.add(ids)
                frequency.update(ids)
                contributions.update(ids)
                scheduled[i] += 1
                yield e
                break
            if not queues[i]:
                del queues[i]


def clip(x):
    if not math.isfinite(x):
        raise ValueError('Non-finite feature')
    return min(1., max(0., x))


def features(event, tle, fetched):
    ids = ordered(event)
    names = dict(zip(pair(event), (event['sat_name_1'], event['sat_name_2'])))
    sats = [Satrec.twoline2rv(*tle[s]) for s in ids]
    tca = time_utc(event['TCA'])
    cutoff = max(time_utc(value) for value in [event['received'], *(fetched[s] for s in ids)])
    orbit, proxy, identity, epochs = [], [], [], []
    for sid, sat in zip(ids, sats):
        year = sat.epochyr + (1900 if sat.epochyr >= 57 else 2000)
        epoch = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=sat.epochdays-1)
        if not epoch <= cutoff < tca:
            raise ValueError('invalid_time')
        epochs.append(epoch.isoformat())
        orbit.extend([clip(sat.inclo/math.pi), clip(sat.ecco), clip(sat.no_kozai*720/math.pi/18)])
        proxy.extend([clip((tca-epoch).total_seconds()/2592000), clip(.5 + sat.bstar/.02)])
        name = names[sid].upper()
        identity.extend([sid, next((kind for kind in ('DEB', 'R/B') if kind in name), 'other')])
    dynamic = []
    for at in (tca-timedelta(seconds=60), tca):
        jd = jday(at.year, at.month, at.day, at.hour, at.minute, at.second+at.microsecond/1e6)
        a, b = [sat.sgp4(*jd) for sat in sats]
        if a[0] or b[0]:
            raise ValueError('propagation')
        distance = math.dist(a[1], b[1])
        dynamic.extend([clip(distance/1000), clip(math.dist(a[2], b[2])/16)])
    cell = [min(4, int(5*x)) for x in (dynamic[3], clip(distance/5), orbit[0], orbit[3])]
    return dict(ids=ids, cutoff=cutoff.isoformat(), epochs=epochs, cell=cell,
                vector=[dynamic, orbit, proxy, identity])


def distance(a, b):
    total = 0.
    for i, (x, y, weight) in enumerate(zip(a['vector'], b['vector'], (.45, .30, .15, .10))):
        total += weight * sum((u != v) if i == 3 else abs(u-v) for u, v in zip(x, y))/len(x)
    return total


def select(pool, quota, history, seed, method=None):
    result = []
    for i, n in enumerate(quota):
        candidates = sorted([e for e in pool if e['layer'] == i], key=lambda e: fingerprint(e, seed))
        references = [e for e in history if e['layer'] == i]
        cells = Counter(tuple(e['cell']) for e in references)
        for _ in range(min(n, len(candidates))):
            action = method or CYCLE[len(references) % len(CYCLE)]
            if action == 'far' and references:
                item = max(candidates, key=lambda e: min(distance(e, r) for r in references))
            elif action == 'rare':
                item = min(candidates, key=lambda e: cells[tuple(e['cell'])])
            else:
                item = candidates[0]
            result.append(dict(item, method=action))
            references.append(item)
            cells[tuple(item['cell'])] += 1
            candidates.remove(item)
    return result


def metrics(items, pool, quota):
    n = len(items)
    counts = Counter(e['layer'] for e in items)
    satellites = Counter(s for e in items for s in e['ids'])
    def cells(rows):
        return len({tuple(e['cell']) for e in rows})
    return dict(n=n, fill=[counts[i]/q if q else None for i, q in enumerate(quota)],
                nearest=sum(min(distance(e, r) for r in items if r != e)
                            for e in items)/n if n > 1 else None,
                coverage=cells(items)/cells(pool) if pool else None,
                cells=cells(items), available_cells=cells(pool),
                pairs=len({tuple(e['ids']) for e in items}),
                top10=sum(v for _, v in satellites.most_common(10))/(2*n) if n else None)


def compare(pool, quota, history, seed):
    chosen = select(pool, quota, history, seed)
    n = len(chosen)
    alternatives = dict(original=pool[:n],
                        random=sorted(pool, key=lambda e: fingerprint(e, seed))[:n],
                        stratified=[e for i, q in enumerate(quota)
                                    for e in [v for v in pool if v['layer'] == i][:q]],
                        quota_random=select(pool, quota, history, seed, 'random'),
                        quota_far=select(pool, quota, history, seed, 'far'), mixed=chosen)
    return {k: metrics(rows, pool, quota) for k, rows in alternatives.items()}
