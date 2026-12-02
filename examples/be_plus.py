"""Be+ on an 80x80 positive-z mesh; all energies in Ha."""
import argparse
from scf.system import BE_PLUS, ElectronicSystem
from grid.mesh import GridSettings
from scf.uhf import SCFSettings, run_uhf
from integrals.tensor import IntegralEngine


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--field', type=float, default=1)
    p.add_argument('--configuration', choices=[*BE_PLUS, 'all'], default='all')
    p.add_argument('--n', type=int, default=80)
    p.add_argument('--virtual-alpha', type=int, default=None, help='total alpha orbitals including occupied')
    p.add_argument('--virtual-beta', type=int, default=None, help='total beta orbitals including occupied')
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--export', default=None)
    a = p.parse_args()
    for name, c in BE_PLUS.items():
        if a.configuration not in ('all', name):
            continue
        r = run_uhf(ElectronicSystem(Z=4, B=a.field, n_alpha=len(c.alpha), n_beta=len(c.beta)), configuration=c, grid=GridSettings(a.n, a.n), settings=SCFSettings(verbose=a.verbose), n_orbitals_alpha=a.virtual_alpha, n_orbitals_beta=a.virtual_beta)
        print(f'{name}: gamma={a.field:g} M={c.M} Sz={c.Sz:g} E={r.total_energy:.10f} Ha, converged={r.converged}, iterations={r.iterations}, residual={r.residual:.2e}')
        if r.converged and a.export:
            IntegralEngine(r).export(f'{a.export}_{name}.npz')
if __name__ == '__main__':
    main()
