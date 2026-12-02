"""Independent checks against Ivanov 1986 (H), 1994 (He), 1998 (Li)."""
import csv, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from scf.system import ElectronicSystem, Configuration, BE_PLUS
from grid.mesh import GridSettings
from scf.sequence import run_sequence
# Total energies, including spin Zeeman. He 1994 binding energies are converted.
CASES = [('H', 1, 0, Configuration((), ((0, 1, 0),)), -0.5), ('H', 1, 1, Configuration((), ((0, 1, 0),)), -0.831173), ('H', 1, 20, Configuration((), ((0, 1, 0),)), -2.21539), ('He+', 2, 0, Configuration((), ((0, 1, 0),)), -2.0), ('He+', 2, 1, Configuration((), ((0, 1, 0),)), -2.44099), ('He+', 2, 20, Configuration((), ((0, 1, 0),)), -5.5216), ('He_1s2', 2, 0, Configuration(((0, 1, 0),), ((0, 1, 0),)), -2.8617), ('He_1s2', 2, 1, Configuration(((0, 1, 0),), ((0, 1, 0),)), 1 - 3.6891), ('He_triplet', 2, 20, Configuration((), ((0, 1, 0), (-1, 1, 0))), -7.4277), ('Li_1s2_2s', 3, 0, BE_PLUS['1s2_2s'], -7.43275), ('Li_1s2_2p-1', 3, 1, BE_PLUS['1s2_2p-1'], -7.66653), ('Li_fully_polarized', 3, 20, BE_PLUS['1s_2p-1_3d-2'], -15.1626)]


def job(case):
    name, Z, B, c, ref = case
    start = time.perf_counter()
    s = ElectronicSystem(Z=Z, B=B, n_alpha=len(c.alpha), n_beta=len(c.beta))
    g = GridSettings.for_atom(Z, B)
    results, ex = run_sequence(s, c, (40, 60, 80), g)
    return dict(case=name, Z=Z, gamma=B, reference=ref, raw=results[-1].total_energy, raw_error=results[-1].total_energy - ref, extrapolated=ex.energy, extrapolated_error=ex.energy - ref, max_residual=max((r.residual for r in results)), converged=all((r.converged for r in results)), seconds=time.perf_counter() - start)


def main():
    rows = []
    with ProcessPoolExecutor(max_workers=3) as ex:
        for f in as_completed([ex.submit(job, c) for c in CASES]):
            r = f.result()
            print(r, flush=True)
            rows.append(r)
    p = Path('results/light_atoms.csv')
    p.parent.mkdir(exist_ok=True)
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r['case'], r['gamma'])))
if __name__ == '__main__':
    main()
