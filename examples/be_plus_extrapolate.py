from scf.system import BE_PLUS, ElectronicSystem
from grid.mesh import GridSettings
from scf.uhf import run_uhf
from grid.extrapolation import richardson
import argparse

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--field', type=float, default=0)
    p.add_argument('--configuration', choices=BE_PLUS, default='1s2_2s')
    p.add_argument('--sizes', nargs='+', type=int, default=[40, 60, 80])
    p.add_argument('--powers', nargs='+', type=int, default=[0, 2, 3])
    a = p.parse_args()
    c = BE_PLUS[a.configuration]
    es = []
    for n in a.sizes:
        r = run_uhf(ElectronicSystem(Z=4, B=a.field, n_alpha=len(c.alpha), n_beta=len(c.beta)), configuration=c, grid=GridSettings(n, n))
        if not r.converged:
            raise RuntimeError('SCF not converged')
        es.append(r.total_energy)
        print(f'{n}x{n}: {r.total_energy:.12f} Ha')
    print('Richardson:', richardson(a.sizes, es, a.powers))
if __name__ == '__main__':
    main()
