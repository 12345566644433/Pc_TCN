import numpy as np
from sgp4.api import Satrec, jday
from sgp4.conveniences import sat_epoch_datetime
from datetime import datetime, timedelta
import math
from tqdm import tqdm
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
from train.paths import Paths, read_config
from train.artifacts import new_dataset_path, publish_dataset


def _parse_launch_year(intldesg):
    try:
        yy = int(intldesg.strip()[:2])
        return (2000 + yy) if yy < 57 else (1900 + yy)
    except (ValueError, IndexError):
        return 2000

def _compute_launch_age_years(intldesg, tca_time):
    launch_year = _parse_launch_year(intldesg)
    launch_date = datetime(launch_year, 7, 1)
    return (tca_time - launch_date).total_seconds() / (365.25 * 86400.0)

def _is_debris_by_name(name):
    if not name or not isinstance(name, str):
        return False
    upper = name.upper()
    return "DEB" in upper or "R/B" in upper

def _debris_phase(launch_age_years, a=2.0, b=7.0):
    if launch_age_years < a:
        return [1, 0, 0]
    elif launch_age_years < b:
        return [0, 1, 0]
    else:
        return [0, 0, 1]

def _build_uncertainty_features(sat, tle_age_days, tca_time, name=None, debris_cfg=None):
    EPS = 1e-10
    MU = 398600.4418          # km^3/s^2
    RE = 6378.137             # Earth radius (km)

    e = sat.ecco
    inc = sat.inclo                  # rad
    n = sat.no_kozai                 # rad/min
    bstar = sat.bstar
    age = tle_age_days

    n_rad_sec = n / 60.0
    a = (MU / (n_rad_sec ** 2)) ** (1.0 / 3.0)
    perigee = a * (1 - e) - RE
    apogee  = a * (1 + e) - RE
    period = 2 * math.pi / n        

    raw_features = [
        e,
        inc,
        math.log(max(n, EPS)),
        math.log(abs(bstar) + EPS),
        math.log1p(max(age, 0.0)),
        age * abs(bstar),
        age * n,
        perigee,
        apogee,
        period,
    ]

    debris_cfg = debris_cfg or {}
    phase = (
        _debris_phase(
            _compute_launch_age_years(sat.intldesg, tca_time),
            a=debris_cfg.get("threshold_a_years", 2.0),
            b=debris_cfg.get("threshold_b_years", 7.0),
        )
        if _is_debris_by_name(name)
        else [0, 0, 0]
    )
    return raw_features + phase

def _encounter_plane_distance(r_rel, v_rel):
    speed = np.linalg.norm(v_rel)
    if speed <= 1e-10:
        return np.linalg.norm(r_rel)
    v_hat = v_rel / speed
    r_plane = r_rel - np.dot(r_rel, v_hat) * v_hat
    return np.linalg.norm(r_plane)

_PROXY_SIGMAS = np.logspace(-3, 3, 49)


def _max_pc_proxy_log10(d_enc_km):
    eps = 1e-12
    d = max(float(d_enc_km), eps)
    # The original approximation is monotone in radius and aspect ratio.
    # Its full grid maximum is exactly the largest radius/ratio combination.
    pc_values = (0.05 ** 2 / (2 * _PROXY_SIGMAS * (_PROXY_SIGMAS / 15))) * \
        np.exp(-0.5 * (d / _PROXY_SIGMAS) ** 2)
    pmax = float(np.max(pc_values))
    return math.log10(min(max(pmax, eps), 1.0))

class Feature_Generator:
    def __init__(self, tle_line1, tle_line2, tle_line3, tle_line4, tca_time,
                 sat1_name=None, sat2_name=None, debris_cfg=None):
        self.debris_cfg = debris_cfg
        self.sat1 = Satrec.twoline2rv(tle_line1, tle_line2)
        self.sat2 = Satrec.twoline2rv(tle_line3, tle_line4)
        self.tca_time = tca_time
        self.sat1_name = sat1_name
        self.sat2_name = sat2_name

        self.sat1_epoch = sat_epoch_datetime(self.sat1).replace(tzinfo=None)
        self.sat2_epoch = sat_epoch_datetime(self.sat2).replace(tzinfo=None)

    def generate_tca_centered_data(self, delta_t_minutes=10, time_step_seconds=10,
                                   near_tca_minutes=1, near_tca_time_step_seconds=2):
        if time_step_seconds <= 0 or near_tca_time_step_seconds <= 0 or not 0 <= near_tca_minutes <= delta_t_minutes:
            raise ValueError("Invalid sampling window or step")
        start_time = self.tca_time - timedelta(minutes=delta_t_minutes)
        split_time = self.tca_time - timedelta(minutes=near_tca_minutes)
        end_time = self.tca_time
        positions = []
        velocities = []
        times = [] 

        def _append_sample(sample_time):
            jd, fr = jday(sample_time.year, sample_time.month, sample_time.day,
                         sample_time.hour, sample_time.minute,
                         sample_time.second + sample_time.microsecond / 1e6)

            e1, r1, v1 = self.sat1.sgp4(jd, fr)
            e2, r2, v2 = self.sat2.sgp4(jd, fr)

            if e1 == 0 and e2 == 0:
                positions.append((r1, r2))
                velocities.append((v1, v2))
                times.append(sample_time)
        
        current_time = start_time
        while current_time <= split_time:
            _append_sample(current_time)
            current_time += timedelta(seconds=time_step_seconds)

        current_time = split_time + timedelta(seconds=near_tca_time_step_seconds)
        while current_time <= end_time:
            _append_sample(current_time)
            current_time += timedelta(seconds=near_tca_time_step_seconds)

        if not times or times[-1] != end_time:
            _append_sample(end_time)

        return positions, velocities, times 
    
    def calculate_relative_features(self, positions, velocities, times):
        features = []

        age1 = (self.tca_time - self.sat1_epoch).total_seconds() / 86400.0
        age2 = (self.tca_time - self.sat2_epoch).total_seconds() / 86400.0
        unc1 = _build_uncertainty_features(self.sat1, age1, self.tca_time, self.sat1_name, self.debris_cfg)
        unc2 = _build_uncertainty_features(self.sat2, age2, self.tca_time, self.sat2_name, self.debris_cfg)

        distances = []
        for (r1, r2), (v1, v2) in zip(positions, velocities):
            d = np.linalg.norm(np.array(r2) - np.array(r1))
            distances.append(d)
        distances = np.array(distances)
        min_dist_idx = int(np.argmin(distances))
        tca_idx = len(times) - 1  # last timestep = labeled TCA
        tca_to_min_offset = float(min_dist_idx - tca_idx)  # <0: min dist before TCA
        min_distance = float(distances[min_dist_idx])

        for (r1, r2), (v1, v2) in zip(positions, velocities):
            r_rel = np.array(r2) - np.array(r1)
            v_rel = np.array(v2) - np.array(v1)
            
            distance = np.linalg.norm(r_rel)
            if distance > 1e-6:  
                closure_rate = np.dot(r_rel, v_rel) / distance
                radial_unit = r_rel / distance
            else:
                closure_rate = 0
                radial_unit = np.zeros(3)

            relative_speed = np.linalg.norm(v_rel)
            
            v_radial = np.dot(v_rel, radial_unit)
            v_radial_vec = v_radial * radial_unit
            v_tangential = v_rel - v_radial_vec
            v_tangential_mag = np.linalg.norm(v_tangential)

            r1_mag = np.linalg.norm(r1)
            v1_mag = np.linalg.norm(v1)
            r2_mag = np.linalg.norm(r2)
            v2_mag = np.linalg.norm(v2)
            d_enc = _encounter_plane_distance(r_rel, v_rel)
            log_pmax_proxy = _max_pc_proxy_log10(d_enc)

            features.append([
                distance,           # relative distance  
                closure_rate,          
                relative_speed,     
                v_tangential_mag,   # relative tangential velocity
                *r_rel,             # relative position vector (3D)
                *v_rel,             # relative velocity vector (3D)
                r1_mag,             # sat1 orbit radius
                v1_mag,             # sat1 orbit velocity 
                r2_mag,             # sat2 orbit radius
                v2_mag,             # sat2 orbit velocity
                d_enc,              # encounter-plane miss distance
                log_pmax_proxy,     # max Pc proxy from radius scan
                tca_to_min_offset,  # timesteps from TCA to SGP4 min-dist point
                min_distance,       # SGP4-computed minimum distance (km)
                *unc1,              # obj1: 10 orbital/age + 3 debris-phase features
                *unc2,              # obj2: 10 orbital/age + 3 debris-phase features
            ])
        
        return np.array(features) 

def generate_features(units, cfg):
    settings = {k: cfg['feature_generation'][k] for k in (
        'delta_t_minutes', 'time_step_seconds', 'near_tca_minutes', 'near_tca_time_step_seconds')}
    features, labels = [], []
    for unit in tqdm(units):
        tca = datetime.strptime(unit['TCA'], '%Y-%m-%d %H:%M:%S.%f')
        gen = Feature_Generator(*unit['sat_1'], *unit['sat_2'], tca,
                                unit.get('sat_1_name'), unit.get('sat_2_name'), cfg.get('debris_phase'))
        positions, velocities, times = gen.generate_tca_centered_data(**settings)
        if not times or len(times) != cfg['data']['seq_length'] or times[-1] != tca:
            raise ValueError(f'Incomplete propagation at {tca}')
        features.append(gen.calculate_relative_features(positions, velocities, times))
        labels.append(float(unit['pc_gt']))
    return np.array(features), np.array(labels)


def plot_label_distribution(labels, save_path_prefix="labels_dist"):
    labels = np.array(labels)
    positive = labels[labels > 0]
    if positive.size <= 0:
        return
    log_labels = np.log10(positive)
    plt.figure(figsize=(8, 4))
    plt.hist(log_labels, bins=50)
    plt.xlabel("log10(Pc)")
    plt.ylabel("Count")
    plt.title("Distribution of log10(Pc)")
    plt.tight_layout()
    plt.savefig(f"{save_path_prefix}_log10.png", dpi=200)
    plt.close()

def _dedup_key(unit):
    tle_1 = unit.get("sat_1", ["", ""])
    tle_2 = unit.get("sat_2", ["", ""])
    return (
        unit.get("TCA", ""),
        tle_1[0].strip() if len(tle_1) > 0 else "",
        tle_1[1].strip() if len(tle_1) > 1 else "",
        tle_2[0].strip() if len(tle_2) > 0 else "",
        tle_2[1].strip() if len(tle_2) > 1 else "",
    )

def model_input(row):
    return {k: row[k] for k in ('TCA', 'sat_1', 'sat_2', 'pc_gt')}


def verified_inputs(cfg, split):
    """Read the production pool or a single legacy split. Never glob raw/audit JSON."""
    from data_collection_pipeline import load_batch
    if split not in ('train', 'validation', 'test', 'pool'):
        raise ValueError('Invalid SOCRATES split')
    root = Path(cfg['data_collection']['root']) / split
    for batch in sorted(root.iterdir()):
        if not batch.is_dir():
            continue
        for row in load_batch(batch, expected_split=split):
            # Names only serve selection and association. Exclude name-based flags.
            yield model_input(row)


def generate(cfg, version, socrates_split=None):
    new_dataset_path(cfg, version)
    paths = Paths.from_config(cfg)
    unique = {}
    if socrates_split:
        for unit in verified_inputs(cfg, socrates_split):
            key = _dedup_key(unit)
            if key in unique:
                raise ValueError('Repeated verified snapshot')
            unique[key] = unit
    else:
        for path in sorted(paths.raw.glob('*.json')):
            for unit in read_config(path):
                unique.setdefault(_dedup_key(unit), unit)
    units = list(unique.values())
    if not units:
        raise ValueError(f'No events in {socrates_split or paths.raw}')
    x, y = generate_features(units, cfg)
    # Keep the phase-1 sampling policy explicit until the quality pipeline replaces it.
    policy = cfg['feature_generation'].get('min_distance_filter', {})
    if policy.get('enabled', False):
        keep = ~((x[:, 0, 17] > policy['threshold_km']) & (y > policy['pc_min']))
        units = [u for u, ok in zip(units, keep) if ok]
        x, y = x[keep], y[keep]
    source = f'socrates/{socrates_split}' if socrates_split else 'raw'
    target = publish_dataset(cfg, version, x, y, units, source=source)
    paths.figures.mkdir(parents=True, exist_ok=True)
    plot_label_distribution(y, paths.figures / f'labels_dist_{version}')
    print(f'Published {len(y)} events to {target}')
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--version', required=True, help='New dataset identifier')
    parser.add_argument('--socrates-split', choices=('train','validation','test','pool'))
    args = parser.parse_args()
    generate(read_config(args.config), args.version, args.socrates_split)
