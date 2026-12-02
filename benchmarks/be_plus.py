"""Reproducible Be+ benchmark. Exit nonzero with --strict on target failure."""
import argparse, csv, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from scf.system import ElectronicSystem, BE_PLUS
from grid.mesh import GridSettings
from scf.uhf import SCFSettings, run_uhf
from grid.extrapolation import richardson

def reference():
    with open(Path(__file__).with_name('reference_be_plus.csv')) as f:
        return {(name, float(r['gamma'])): float(r[name]) for r in csv.DictReader(f) for name in BE_PLUS if r[name]}


def job(task):
    name, b, n = task
    c = BE_PLUS[name]
    t = time.perf_counter()
    r = run_uhf(ElectronicSystem(Z=4, B=b, n_alpha=len(c.alpha), n_beta=len(c.beta)), configuration=c, grid=GridSettings(n, n))
    return dict(configuration=name, gamma=b, n=n, energy=r.total_energy, converged=r.converged, residual=r.residual, iterations=r.iterations, seconds=time.perf_counter() - t)


def summarize(rows, ref, powers=(0, 2, 3)):
    output = []
    for key in sorted({(r['configuration'], float(r['gamma'])) for r in rows}):
        rr = sorted([r for r in rows if (r['configuration'], float(r['gamma'])) == key], key=lambda r: int(r['n']))
        valid = all((str(r['converged']).lower() == 'true' for r in rr))
        ns = [int(r['n']) for r in rr]
        es = [float(r['energy']) for r in rr]
        e = es[-1]
        ext = richardson(ns, es, powers).energy if valid and len(ns) >= len(powers) else None
        err = e - ref[key]
        ee = None if ext is None else ext - ref[key]
        output.append(dict(configuration=key[0], gamma=key[1], n_max=ns[-1], reference=ref[key], raw=e, raw_error=err, extrapolated=ext, extrapolated_error=ee, converged=valid, target_met=valid and abs(ee if ee is not None else err) <= 1e-05))
    return output

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fields', nargs='+', type=float, default=[0, 1, 5, 20])
    p.add_argument('--all', action='store_true', help='all published points through gamma 20')
    p.add_argument('--max-field', type=float, default=20)
    p.add_argument('--sizes', nargs='+', type=int, default=[40, 60, 80])
    p.add_argument('--powers', nargs='+', type=int, default=[0, 2, 3])
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--output', default='results/be_plus_raw.csv')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--strict', action='store_true')
    a = p.parse_args()
    ref = reference()
    path = Path(a.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if a.resume and path.exists():
        with path.open() as f:
            rows = list(csv.DictReader(f))
    done = {(r['configuration'], float(r['gamma']), int(r['n'])) for r in rows if str(r['converged']).lower() == 'true'}
    tasks = [(name, b, n) for name, b in ref if (b <= a.max_field if a.all else b in a.fields) for n in a.sizes if (name, b, n) not in done]
    fields = ['configuration', 'gamma', 'n', 'energy', 'converged', 'residual', 'iterations', 'seconds']
    with path.open('w', newline='', buffering=1) as f, ProcessPoolExecutor(max_workers=a.workers) as ex:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
        for future in as_completed([ex.submit(job, t) for t in tasks]):
            r = future.result()
            rows = [x for x in rows if (x['configuration'], float(x['gamma']), int(x['n'])) != (r['configuration'], r['gamma'], r['n'])]
            rows.append(r)
            w.writerow(r)
            print(r, flush=True)
    # deterministic de-duplicated output
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r['configuration'], float(r['gamma']), int(r['n']))))
    summary = summarize(rows, ref, tuple(a.powers))
    s = path.with_name(path.stem + '_summary.csv')
    if summary:
        with s.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0]))
            w.writeheader()
            w.writerows(summary)
    print(f"Target met: {sum((r['target_met'] for r in summary))}/{len(summary)}; {s}")
    return int(a.strict and (not all((r['target_met'] for r in summary))))
if __name__ == '__main__':
    raise SystemExit(main())
