"""Compare current Be+ fixed-state results on 80x80 with archived v0.1.0."""

import argparse
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from .be_plus import job
from scf.system import BE_PLUS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fields', nargs='+', type=float, default=[0, 1, 5, 20])
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', default='results/rebuilt_regression.csv')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with (root / 'results/historical/be_plus_full_raw.csv').open() as file:
        reference = {
            (r['configuration'], float(r['gamma']), int(r['n'])): float(r['energy'])
            for r in csv.DictReader(file)
        }
    tasks = [(name, field, 80) for name in BE_PLUS for field in args.fields]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for task, result in zip(tasks, executor.map(job, tasks)):
            old = reference[task]
            row = dict(
                configuration=task[0], gamma=task[1], energy=result['energy'],
                previous_energy=old, difference=result['energy'] - old,
                converged=result['converged'],
            )
            print(row, flush=True)
            rows.append(row)
    with Path(args.output).open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return int(not all(r['converged'] and abs(r['difference']) < 1e-8 for r in rows))


if __name__ == '__main__':
    raise SystemExit(main())
