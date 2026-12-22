"""Neutral Li-Ne, Ivanov and Schmelcher, physics/9910017, Tables III-VI.
Place beside main.py and run python Ivanov_UHF.py. No CI or virtual space.
"""
import argparse
import csv
import os
from math import sqrt
from pathlib import Path
from time import perf_counter

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(key, '1')

from grid.mesh import make_atomic_mesh
from scf.system import ElectronicSystem, Configuration
from scf.uhf import run_uhf

ATOMS = dict(zip(('Li','Be','B','C','N','O','F','Ne'), range(3, 11)))
GAMMA = (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)
# Printed total energies in Ha. Missing leading cells are absent in the paper.
DATA = [
    ('III', '0N', 14, [
        '-5.97052 -6.57080 -7.520029 -9.576936 -11.939018 -15.1626119 -21.05055 -27.01927 -34.58499 -47.55830 -60.05892 -75.282411 -100.2482 -123.313',
        '-10.80902 -11.72880 -13.16961 -16.30690 -20.01753 -25.232499 -35.00768 -45.10519 -58.08264 -80.67357 -102.75480 -129.9790 -175.2704 -217.695',
        '-17.1771 -18.45812 -20.46843 -24.83956 -30.06363 -37.55469 -51.91499 -66.99699 -86.60738 -121.16488 -155.3296 -197.8655 -269.440 -337.230',
        '-25.1007 -26.7843 -29.4282 -35.18153 -42.07989 -52.08903 -71.6285 -92.4552 -119.8127 -168.5248 -217.1413 -278.1612 -381.8097 -480.875',
        '-34.5971 -36.7230 -40.0600 -47.3314 -56.06309 -68.81304 -94.0501 -121.3027 -157.4300 -222.3434 -287.65764 -370.2004 -511.536 -647.685',
        '-45.6798 -48.2846 -52.3718 -61.2866 -72.005397 -87.7104 -119.112 -153.405 -199.2455 -282.28330 -366.430 -473.413 -657.871 -836.767',
        '-58.3588 -61.4777 -66.3692 -77.0449 -89.89720 -108.7661 -146.7620 -188.657 -245.085 -348.0593 -453.0748 -587.294 -820.140 -1047.3242',
        '-94.60624 -109.7289 -131.9650 -176.964 -226.976 -294.807 -419.430 -547.259 -711.4106 -997.7478 -1278.622',
    ]),
    ('IV', '2p0', 9, [
        '-5.969573 -6.492478 -7.324937 -9.125540 -11.17884 -13.96583 -19.0436 -24.1951 -30.734',
        '-11.06254 -11.89891 -13.22133 -16.10812 -19.51207 -24.27725 -33.2000 -42.4440 -54.368',
        '-19.05098 -20.92634 -25.03513 -29.94166 -36.95414 -50.377973 -64.5298 -83.031',
        '-28.0195 -30.4938 -35.96012 -42.52774 -52.02820 -70.51870 -90.275 -116.4070',
        '-38.8370 -41.9590 -48.9040 -57.29256 -69.5147 -93.6004 -119.5977 -154.272',
        '-51.5182 -55.3413 -63.877 -74.2380 -89.4093 -119.592 -152.453 -196.522',
        '-66.0734 -70.6514 -80.8826 -93.3580 -111.6968 -148.4508 -188.7802 -243.1024',
        '-82.5108 -87.8960 -99.9271 -114.64655 -136.36054 -180.1312 -228.500 -293.944',
    ]),
    ('V', '1s2', 9, [
        '-7.58789 -7.666532 -7.662455 -6.942304 -4.617769 +1.705656 +24.97942 +68.17347 +159.57479',
        '-14.82273 -15.16179 -15.57496 -15.91027 -15.04644 -10.97100 +7.83395 +46.25962 +131.4188',
        '-24.5395 -25.20257 -26.11859 -27.59737 -28.27946 -26.68603 -13.06555 +19.65113 +97.1970',
        '-36.7864 -37.8130 -39.3061 -42.06081 -44.38721 -45.44649 -37.57176 -11.36933 +57.3384',
        '-51.5899 -53.0202 -55.1513 -59.3169 -63.4083 -67.27185 -65.5935 -46.5970 +12.1743',
        '-68.967 -70.8400 -73.6672 -79.3704 -85.3599 -92.1817 -97.0777 -85.8840 -38.0379',
        '-88.930 -91.2830 -94.8623 -102.2227 -110.2464 -120.1897 -131.9955 -129.1244 -93.0956',
        '-111.491 -114.3575 -118.7427 -127.8738 -138.0661 -151.3018 -170.3322 -176.2422 -152.8395',
    ]),
    ('VI', '2s', 8, [
        '-6.047868 -6.480293 -7.188888 -8.88983 -10.91060 -13.69420 -18.8014 -23.9861',
        '-11.23262 -11.99646 -13.14233 -15.78294 -19.12479 -23.89990 -32.9045 -42.2253',
        '-18.1278 -19.24491 -20.95537 -24.62942 -38.19566 -36.35453 -49.9355 -64.243',
        '-35.57332 -41.68450 -51.0639 -69.770585 -89.815',
        '-48.6234 -56.2802 -68.08282 -92.3323 -118.778',
        '-63.7371 -73.2021 -87.5117 -117.5887 -151.001',
        '-80.8912 -92.4162 -109.4449 -145.5587 -186.4023',
        '-100.0783 -113.8625 -133.92080 -176.2966 -224.937',
    ]),
]


def configuration(z, state):
    # All tightly bound orbitals are beta, m=0,-1,... with even z parity.
    beta = [(-i, 1, 0) for i in range(z if state == '0N' else z-1)]
    alpha = []
    if state == '2p0':
        beta.append((0, -1, 0))
    elif state == '2s':
        beta.append((0, 1, 1))
    elif state == '1s2':
        alpha.append((0, 1, 0))
    elif state != '0N':
        raise ValueError(state)
    return Configuration(alpha=alpha, beta=beta)


def jobs(fill=False):
    for table, state, width, rows in DATA:
        for atom, z in ATOMS.items():
            cfg = configuration(z, state)
            values = rows[z-3].split()
            assert 0 < len(values) <= width
            refs = dict(zip(GAMMA[width-len(values):width], values))
            for gamma in GAMMA[:width]:
                if gamma not in refs and not fill:
                    continue
                sys = ElectronicSystem(z, len(cfg.alpha), len(cfg.beta), B=gamma)
                cfg.validate(sys)
                yield dict(table=table, atom=atom, Z=z, state=state, gamma=gamma,
                           M=cfg.M, Sz=cfg.Sz, alpha=str(cfg.alpha), beta=str(cfg.beta),
                           E_ref_Ha=refs.get(gamma, '')), sys, cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid-size', type=int, default=64)
    parser.add_argument('--max-iterations', type=int, default=200)
    parser.add_argument('--fill-blanks', action='store_true', help='Include missing cells within each table')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plan', action='store_true', help='Print jobs without solving')
    opt = parser.parse_args()
    cases = sorted(jobs(opt.fill_blanks), key=lambda t: t[0]["gamma"])
    if opt.plan:
        for row, _, _ in cases:
            print(row['atom'], row['state'], row['gamma'], row['M'], row['Sz'], row['E_ref_Ha'])
        print(len(cases), 'jobs')
        return
    n = opt.grid_size
    path = opt.output or Path(f'Ivanov_UHF_{n}.csv')
    fields = list(cases[0][0]) + ['grid','A_rho','A_z','status','E_UHF_Ha','delta_Ha','iterations','residual','seconds','error']
    def key(r):
        return r['atom'], r['state'], float(r['gamma']), int(r['grid'])
    done = set()
    existing = path.exists() and path.stat().st_size
    if existing:
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != fields:
                raise ValueError('Different CSV format. Choose --output with a new filename.')
            done = {key(r) for r in reader if r['status']=='ok'}
    grid = last = None
    failures = 0
    with path.open('a', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not existing:
            writer.writeheader()
        for i,(r,system,cfg) in enumerate(cases,1):
            r = r.copy()
            r['grid'] = n
            if key(r) in done:
                continue
            print(f"[{i}/{len(cases)}] {r['atom']} {r['state']} gamma={r['gamma']}",flush=True)
            t = perf_counter()
            try:
                gamma = r['gamma']
                r['A_rho'] = min(1., 7 / sqrt(gamma))
                r['A_z'] = 1. if gamma < 100 else 0.5
                if last != gamma:
                    grid = make_atomic_mesh(n, n, A_rho=r['A_rho'], A_z=r['A_z'])
                    last = gamma
                hf = run_uhf(system, grid, configuration=cfg, max_iterations=opt.max_iterations)
                r.update(iterations=hf.iterations, residual=hf.residual)
                if hf.converged:
                    r.update(status='ok', E_UHF_Ha=f'{hf.energy:.12f}')
                    if r['E_ref_Ha']:
                        r['delta_Ha'] = f"{hf.energy-float(r['E_ref_Ha']):+.12e}"
                else:
                    r['status']='unconverged'
            except Exception as exc:
                r.update(status='error', error=f'{type(exc).__name__}: {exc}')
            failures += r['status'] != 'ok'
            r['seconds']=round(perf_counter()-t,3)
            writer.writerow(r)
            f.flush()
            print(r['status'], r.get('E_UHF_Ha',r.get('error','')),flush=True)
    print(path, 'failed:', failures)
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
