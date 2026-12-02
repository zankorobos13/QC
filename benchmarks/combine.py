"""Combine raw result tables and compute fixed, independently chosen extrapolants."""
import argparse, csv
from pathlib import Path
from grid.extrapolation import richardson
from .be_plus import reference

def main():
    p = argparse.ArgumentParser()
    p.add_argument('inputs', nargs='+')
    p.add_argument('--out', default='results/be_plus_full')
    a = p.parse_args()
    ref = reference()
    rows = {}
    for file in a.inputs:
        with open(file) as f:
            for r in csv.DictReader(f):
                rows[r['configuration'], float(r['gamma']), int(r['n'])] = r
    summary = []
    for k, target in sorted(ref.items(), key=lambda x: (x[0][1], x[0][0])):
        available = sorted((n for name, b, n in rows if (name, b) == k))
        if not available:
            continue
        rr = [rows[(*k, n)] for n in available]
        es = [float(r['energy']) for r in rr]
        valid = all((str(r['converged']).lower() == 'true' for r in rr))
        e3 = richardson(available[-3:], es[-3:], (0, 2, 3)).energy if valid and len(available) >= 3 else None
        e4 = richardson(available[-4:], es[-4:], (0, 2, 3, 4)).energy if valid and len(available) >= 4 else None
        summary.append(dict(configuration=k[0], gamma=k[1], reference=target, sizes=';'.join(map(str, available)), raw=es[-1], raw_error=es[-1] - target, extrap_3=e3, error_3=None if e3 is None else e3 - target, target_3=e3 is not None and abs(e3 - target) <= 1e-05, extrap_4=e4, error_4=None if e4 is None else e4 - target, target_4=e4 is not None and abs(e4 - target) <= 1e-05, extrap_spread=None if e3 is None or e4 is None else abs(e4 - e3), converged=valid, max_residual=max((float(r['residual']) for r in rr))))

    def write(path, items):
        if items:
            with open(path, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(items[0]))
                w.writeheader()
                w.writerows(items)
    write(a.out + '_raw.csv', [rows[k] for k in sorted(rows)])
    write(a.out + '_summary.csv', summary)
    print('SCF:', sum((x['converged'] for x in summary)), '/', len(summary), ' configurations; raw calculations:', len(rows))
    for n in (3, 4):
        avail = [x for x in summary if x[f'error_{n}'] is not None]
        print(f"Extrapolation {n}: {sum((x[f'target_{n}'] for x in avail))}/{len(avail)} target; maximum abs error {max((abs(x[f'error_{n}']) for x in avail)):.3g} Ha")
if __name__ == '__main__':
    main()
