"""Evidence parsing, SGP4 cross-checks and the historical six-key wire format."""

from datetime import datetime
from decimal import Decimal
import hashlib
import json
import math
import re
from urllib.parse import urljoin

from lxml import html, etree
from scipy.optimize import minimize_scalar
from sgp4.api import Satrec, jday, WGS72
from sgp4.earth_gravity import wgs72
from sgp4.io import twoline2rv, verify_checksum

import sampling as sm

BASE = 'https://celestrak.org/SOCRATES/'
KEYS = ('TCA', 'pc_gt', 'sat_1_name', 'sat_1', 'sat_2_name', 'sat_2')
PARAMETERS = dict(
    source=BASE + 'socrates-format.php',
    reviewed='2026-12-15',
    method_version=None,
    hard_body_radius_m=None,
    radius_scope='unknown',
    combined_radius_rule=None,
    global_RIC_reference_m=[100, 300, 100],
    target='reported MAX_PROB conditional on TLEs and given UTC TCA',
)


class CollectionError(RuntimeError):
    """Transport or page error."""


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def version(text):
    stamp = r'(\d{4} [A-Za-z]{3} \d{1,2} \d\d:\d\d:\d\d UTC)'
    found = re.findall(r'Data current as of\s+' + stamp, text)
    windows = re.findall(r'Computation Interval:\s*Start = ' + stamp + r',\s*Stop = ' + stamp, text)
    if len(found) != 1 or len(windows) != 1:
        raise CollectionError('missing or ambiguous report version')
    return [found[0], *windows[0]]


def source_link(row, ids):
    nodes = row.findall('td')[0].xpath('.//a')
    if len(nodes) != 1:
        return None
    link = nodes[0].get('href', '')
    match = re.fullmatch(r"""openWindowData\(['"]([^'"]+)['"]\);?""", nodes[0].get('onclick', ''))
    if match:
        link = match[1]
    if not link.startswith(('data.php?', '/SOCRATES/data.php?', BASE + 'data.php?')):
        return None
    expected = BASE + 'data.php?CATNR=' + ','.join(ids)
    return expected + '&FORMAT=2LE' if urljoin(BASE, link) == expected else None


def kind(row):
    token = html.tostring(row.findall('td')[3], encoding='unicode').lower()
    return 'SupGP' if re.search('green|supgp|#008000|#00ff00', token) else 'GP'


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
        if top[1:7] == [
            'NORAD Catalog Number',
            'Name [Ops Status]',
            'Days Since Epoch',
            'TCA (UTC)',
            'Min Range (km)',
            'Relative Speed (km/sec)',
        ] and bottom[:1] == ['Max Probability']:
            # The live site repeats both header rows every ten events.
            body = []
            for index in range(2, len(rows), 2):
                group = rows[index : index + 2]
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
        first, second = rows[i : i + 2]
        a, b = cells(first, 'td'), cells(second, 'td')
        if len(a) != width or len(b) != width - 1 or first.findall('td')[4].get('rowspan') != '2':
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
            if (
                not math.isfinite(speed)
                or speed < 0
                or not 0 <= float(a[5]) < math.inf
                or not 0 <= float(b[5]) < math.inf
                or not all(re.fullmatch(r'-?\d+\.\d+', x) for x in [a[3], b[3]])
            ):
                raise ValueError
        except ValueError as exc:
            raise CollectionError(f'Invalid geometry or DSE at event {i//2+1}') from exc
        if not re.fullmatch(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{1,3}', a[4]):
            raise CollectionError('TCA must have millisecond precision')
        events.append(
            dict(
                row=i // 2 + 1,
                source=source_link(first, ids),
                dse=[a[3], b[3]],
                kinds=[kind(first), kind(second)],
                range_text=a[5],
                speed_text=a[6],
                dilution=b[5],
                raw_tca=a[4],
                norad_id_1=ids[0],
                norad_id_2=ids[1],
                sat_name_1=a[2],
                sat_name_2=b[2],
                TCA=a[4].ljust(23, '0'),
                Pc_gt=pc,
                raw_pc=b[4],
                relative_speed_km_s=speed,
            )
        )
    return events


def validate_tle(lines, sid):
    if len(lines) != 2 or any(
        len(line) != 69 or not line.startswith(f'{n} ') or not line[-1].isdigit()
        for n, line in enumerate(lines, 1)
    ):
        raise CollectionError(f'Malformed TLE for {sid}')
    try:
        verify_checksum(*lines)
        sat = twoline2rv(*lines, wgs72)
        if (
            not re.fullmatch(r'[ 0-9]{5}', lines[0][2:7])
            or sat.satnum != int(sid)
            or lines[0][2:7] != lines[1][2:7]
        ):
            raise CollectionError(f'TLE identity mismatch for {sid}')
        if not (
            0 <= sat.ecco < 1
            and sat.no_kozai > 0
            and not sat.error
            and 0 <= sat.inclo <= math.pi
            and 1 <= sat.epochdays < 367
            and all(0 <= angle < math.tau for angle in (sat.nodeo, sat.argpo, sat.mo))
            and math.isfinite(sat.bstar)
        ):
            raise ValueError('invalid orbit')
    except (ValueError, ArithmeticError, IndexError, TypeError) as exc:
        raise CollectionError(f'Invalid TLE for {sid}: {exc}') from exc
    return lines


def pair_tles(raw, ids):
    lines = raw.decode('ascii').splitlines()
    if len(lines) != 4:
        raise ValueError('expected four 2LE lines')
    result = {}
    for p in (0, 2):
        sid = str(int(lines[p][2:7]))
        result[sid] = validate_tle(lines[p : p + 2], sid)
    if set(result) != set(ids) or len(result) != 2:
        raise ValueError('wrong pair')
    return result


def geometry(tle, tca):
    sats = [Satrec.twoline2rv(*lines, WGS72) for lines in tle.values()]
    day, fr = jday(
        tca.year, tca.month, tca.day, tca.hour, tca.minute, tca.second + tca.microsecond / 1e6
    )

    def state(offset):
        a, b = [sat.sgp4(day, fr + offset / 86400) for sat in sats]
        d, v = math.dist(a[1], b[1]), math.dist(a[2], b[2])
        if a[0] or b[0] or not math.isfinite(d + v):
            raise ValueError(f'propagation errors {a[0]} {b[0]}')
        return d, v

    grid = range(-600, 601, 10)
    distances = [state(t)[0] for t in grid]
    k = distances.index(min(distances))
    if k in (0, len(grid) - 1):
        raise ValueError('boundary')
    best = minimize_scalar(
        lambda dt: state(dt)[0] ** 2,
        bounds=(grid[k - 1], grid[k + 1]),
        method='bounded',
        options={'xatol': 1e-7},
    )
    if not best.success or abs(best.x) >= 600:
        raise ValueError('convergence')
    d, v = state(best.x)
    return dict(dt_ms=float(best.x) * 1000, distance_km=d, speed_km_s=v, at_tca_km=state(0)[0])


def assess(e, raw, received, settings):
    try:
        tle = pair_tles(raw, sm.pair(e))
    except (ValueError, CollectionError, ArithmeticError) as exc:
        return dict(status='format', detail=str(exc), line_lengths=[len(t) for t in raw.splitlines()])
    result = {}
    try:
        result.update(sm.features(e, tle, dict.fromkeys(tle, received)))
        epochs = dict(zip(result['ids'], result['epochs']))
        tca = sm.time_utc(e['TCA'])
        errors = []
        for sid, dse in zip(sm.pair(e), e['dse']):
            delta = (tca - sm.time_utc(epochs[sid])).total_seconds() - float(dse) * 86400
            if not math.isfinite(delta):
                raise ValueError('invalid DSE')
            errors.append(delta)
            if (
                not re.fullmatch(r'-?\d+\.\d+', dse)
                or abs(delta) > 43200 * 10 ** Decimal(dse).as_tuple().exponent + 0.000932
            ):
                return dict(result, status='dse', dse_seconds=errors)
        result['dse_seconds'] = errors
        g = geometry(tle, tca)
        g.update(
            distance_error_m=(g['distance_km'] - float(e['range_text'])) * 1000,
            speed_error_m_s=(g['speed_km_s'] - e['relative_speed_km_s']) * 1000,
        )
        result['geometry'] = g
        ok = (
            abs(g['dt_ms']) <= settings['max_time_ms']
            and abs(g['distance_error_m']) <= settings['max_distance_m']
            and abs(g['speed_error_m_s']) <= settings['max_speed_m_s']
        )
        return dict(result, status='valid' if ok else 'geometry')
    except (ValueError, ArithmeticError, KeyError) as exc:
        return dict(
            result,
            status='invalid_time' if str(exc) == 'invalid_time' else 'propagation',
            detail=str(exc),
        )


def sample(event, raw):
    a, b = sm.pair(event)
    tle = pair_tles(raw, (a, b))
    return dict(
        TCA=event['TCA'],
        pc_gt=event['raw_pc'],
        sat_1_name=event['sat_name_1'],
        sat_1=tle[a],
        sat_2_name=event['sat_name_2'],
        sat_2=tle[b],
    )


def content_id(row):
    if type(row) is not dict or tuple(row) != KEYS:
        raise ValueError('expected exactly six ordered fields')
    if any(type(row[k]) is not str or not row[k].strip() for k in KEYS if k not in ('sat_1', 'sat_2')):
        raise ValueError('expected string fields')
    if not re.fullmatch(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}', row['TCA']):
        raise ValueError('expected UTC milliseconds')
    datetime.fromisoformat(row['TCA'])
    if not 0 <= float(row['pc_gt']) <= 1:
        raise ValueError('invalid Pc')
    for k in ('sat_1', 'sat_2'):
        lines = row[k]
        if (
            type(lines) is not list
            or len(lines) != 2
            or any(
                type(s) is not str
                or not s.isascii()
                or not s.isprintable()
                or len(s) != 69
                or not s.startswith(f'{i} ')
                for i, s in enumerate(lines, 1)
            )
        ):
            raise ValueError('expected two 69-column TLE strings')
    return sha(json.dumps(row, ensure_ascii=False, separators=(',', ':')).encode())


def encode(rows):
    if type(rows) is not list:
        raise ValueError('expected array')
    for row in rows:
        content_id(row)
    return (
        json.dumps(rows, indent=4, ensure_ascii=False, allow_nan=False).replace('\n', '\r\n').encode()
    )


def decode(raw):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError('duplicate key')
        return obj

    rows = json.loads(raw.decode('utf8'), object_pairs_hook=unique)
    if encode(rows) != raw:
        raise ValueError('noncanonical historical JSON')
    return rows
