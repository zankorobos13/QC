"""FEM UHF -> ASCI + deterministic EN-PT2 on fixed field grids."""
import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
from time import perf_counter

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '1')

from ci.asci import asci
from ci.space import SCISpace
from grid.mesh import make_atomic_mesh
from integrals.tensor import IntegralEngine
from orbitals.basis import build_orbital_basis
from orbitals.virtuals import add_correlation_virtuals
from scf.system import Configuration, ElectronicSystem
from scf.uhf import run_uhf

# (m, z parity, index within sector), spin down = beta.
S, S2, P, D, P0 = (0, 1, 0), (0, 1, 1), (-1, 1, 0), (-2, 1, 0), (0, -1, 0)
STATES = {
    'Li': {
        '1s2_2s': Configuration(alpha=[S], beta=[S, S2]),
        '1s2_2p-1': Configuration(alpha=[S], beta=[S, P]),
        '1s_2p-1_3d-2': Configuration(beta=[S, P, D]),
    },
    'He': {
        '1s2': Configuration(alpha=[S], beta=[S]),
        '1s_2p-1': Configuration(beta=[S, P]),
        '1s_2s': Configuration(beta=[S, S2]),
        '1s_2p0': Configuration(beta=[S, P0]),
    },
}
DEFAULT = {'Li': tuple(STATES['Li']), 'He': ('1s2', '1s_2p-1')}
# Per spin, per sign of m. Rows are indexed by |m|.
COUNTS = {
    'test': [(3, 2), (2, 1), (1, 1)],
    'standard': [(12, 8), (6, 4), (3, 2), (2, 1), (1, 1)],
    'large': [(45, 36), (27, 23), (18, 15), (12, 9), (8, 6), (5, 3), (3, 2)],
}
FREQ = {'Li': (5., 5., 12., 18., 22., 25., 28.), 'He': (3.,)*7}
FIELDS = ('atom state gamma M Sz parity_z alpha beta grid profile sigma core target '
          'max_uhf max_sci status E_UHF_Ha E_ASCI_Ha EN_PT2_Ha E_total_Ha '
          'n_det n_external uhf_steps uhf_residual sci_steps davidson_residual '
          'min_abs_gap_Ha positive_denominators seconds error').split()


def jobs(atom, names):
    count, step = (26, 10) if atom == 'Li' else (21, 5)
    for i in range(count):
        gamma = f'{i*step//100}.{i*step%100:02d}'
        for name in names:
            yield gamma, name, STATES[atom][name]


def calculate(row, config, grid, profile, args):
    system = ElectronicSystem(3 if row['atom'] == 'Li' else 2,
                              len(config.alpha), len(config.beta), B=float(row['gamma']))
    hf = run_uhf(system, grid, configuration=config, max_iterations=args.max_uhf)
    row.update(uhf_steps=hf.iterations, uhf_residual=hf.residual)
    if not hf.converged:
        row['status'] = 'uhf_unconverged'
        return
    row['E_UHF_Ha'] = f'{hf.energy:.12f}'
    add_correlation_virtuals(hf, profile=profile)
    basis = build_orbital_basis(hf)
    space = SCISpace(basis, M=config.M, determinants=[])
    seed = space.with_determinants([space.reference])
    result = asci(seed, IntegralEngine(basis, cache_size=16384), sigma=args.sigma,
                  core_dets=args.core, target_dets=args.target,
                  max_iterations=args.max_sci, verbose=args.verbose)
    row.update(n_det=result.space.n_determinants, sci_steps=len(result.history),
               davidson_residual=result.history[-1].residual)
    if not result.converged:
        row['status'] = 'asci_' + result.stop_reason
        return
    pt = result.pt2
    if not all(map(math.isfinite, (hf.energy, result.energy, pt.energy_pt2, pt.energy_total))):
        raise ArithmeticError('Nonfinite energy')
    row.update(status='ok', E_ASCI_Ha=f'{result.energy:.12f}',
               EN_PT2_Ha=f'{pt.energy_pt2:+.12f}', E_total_Ha=f'{pt.energy_total:.12f}',
               n_external=pt.n_external, min_abs_gap_Ha=pt.min_abs_denominator,
               positive_denominators=pt.n_positive_denominators)


def load(path, settings):
    rows = {}
    if path.exists():
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != FIELDS:
                raise ValueError(f'{path}: wrong CSV format. Use a new --output.')
            for r in reader:
                if any(r[k] != str(v) for k, v in settings.items()):
                    raise ValueError(f'{path}: settings differ. Use a new --output.')
                key = r['gamma'], r['state']
                if None in r or None in r.values() or key in rows:
                    raise ValueError(f'{path}: invalid or duplicate CSV record')
                rows[key] = r
    return rows


def save(path, rows):
    # Atomic replacement keeps the last complete CSV after interruption.
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows[k] for k in sorted(rows))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def main(atom=None):
    p = argparse.ArgumentParser(description=f'{atom or "Li + He"}: FEM UHF -> ASCI + EN-PT2')
    if atom:
        p.add_argument('--states', nargs='+', choices=STATES[atom], default=DEFAULT[atom])
        p.add_argument('--output', type=Path)
    p.add_argument('--basis', choices=COUNTS, default='standard')
    p.add_argument('--omega', type=float, help='Use one frequency for all sectors')
    p.add_argument('--grid-size', type=int, default=44)
    p.add_argument('--core', type=int, default=40)
    p.add_argument('--target', type=int, default=200)
    p.add_argument('--sigma', choices=['hz','moc','selected'], default='hz')
    p.add_argument('--max-uhf', type=int, default=200)
    p.add_argument('--max-sci', type=int, default=20)
    p.add_argument('--minutes', type=float, help='Stop between points after this many minutes')
    p.add_argument('--limit', type=int, help='Maximum new calculations in this run')
    p.add_argument('--plan', action='store_true')
    p.add_argument('--verbose', action='store_true')
    a = p.parse_args()
    if not 1 <= a.core <= a.target or min(a.max_uhf,a.max_sci)<1 or a.grid_size<6:
        p.error('Require grid-size >= 6, 1 <= core <= target, positive iteration limits')
    if any(v is not None and (not math.isfinite(v) or v<=0) for v in [a.minutes,a.limit,a.omega]):
        p.error('minutes, limit and omega must be positive and finite')
    start = perf_counter()
    failed = 0
    for symbol in ([atom] if atom else ['Li', 'He']):
        attempts, errors = run_series(symbol, a, start)
        failed += errors
        if a.limit:
            a.limit -= attempts
            if a.limit == 0:
                break
        if a.minutes and perf_counter()-start >= 60*a.minutes:
            break
    return int(bool(failed))


def run_series(atom, a, start):
    profile = [ # Li
        (54, 46,  5.5),  # |m| = 0
        (31, 26,  5.0),  # |m| = 1
        (20, 16, 12.0),  # |m| = 2
        (13, 10, 17.0),  # |m| = 3
        (8,   6, 21.0),  # |m| = 4
        (5,   3, 24.0),  # |m| = 5
        (3,   2, 27.0),  # |m| = 6
    ]
    cases = list(jobs(atom, dict.fromkeys(getattr(a, 'states', DEFAULT[atom]))))
    settings = dict(atom=atom, grid=a.grid_size, profile=json.dumps(profile,separators=(',',':')),
                    sigma=a.sigma, core=a.core, target=a.target, max_uhf=a.max_uhf, max_sci=a.max_sci)
    path = getattr(a, 'output', None) or Path(f'{atom}_SCI_{a.basis}_{a.grid_size}_{a.core}_{a.target}_{a.sigma}.csv')
    print(f'{len(cases)} points, profile={profile}, output={path}', flush=True)
    if a.plan:
        for gamma, name, cfg in cases:
            print(atom, gamma, name, 'M=',cfg.M, 'Sz=',cfg.Sz)
        return 0, 0
    rows = load(path, settings)
    grid = make_atomic_mesh(a.grid_size, a.grid_size)
    attempted = failed = 0
    for i,(gamma,name,cfg) in enumerate(cases,1):
        key = gamma,name
        if rows.get(key,{}).get('status') == 'ok':
            continue
        if (a.limit and attempted>=a.limit) or (a.minutes and perf_counter()-start>=60*a.minutes):
            print('Paused. Repeat the command to continue.')
            break
        r = dict(settings, state=name, gamma=gamma, M=cfg.M, Sz=cfg.Sz,
                 parity_z=math.prod(o[1] for o in cfg.alpha+cfg.beta),
                 alpha=str(cfg.alpha), beta=str(cfg.beta))
        print(f'[{i}/{len(cases)}] {atom} {name} gamma={gamma}', flush=True)
        t = perf_counter()
        try:
            calculate(r, cfg, grid, profile, a)
        except Exception as exc:
            r.update(status='error', error=f'{type(exc).__name__}: {exc}')
        r['seconds'] = round(perf_counter()-t,3)
        rows[key] = r
        save(path, rows)
        attempted += 1
        failed += r['status'] != 'ok'
        print(r['status'], r.get('E_total_Ha',r.get('error','')), r['seconds'],'s', flush=True)
        gc.collect()
    print(f'New attempts: {attempted}, failed: {failed}. File: {path}')
    return attempted, failed


if __name__ == '__main__':
    raise SystemExit(main())
