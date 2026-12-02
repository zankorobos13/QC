from scf.system import BE_PLUS
from grid.mesh import GridSettings
from scf.search import search_ground_state
import argparse
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--field', type=float, default=5)
    p.add_argument('--n', type=int, default=80)
    a = p.parse_args()
    r = search_ground_state(4, a.field, BE_PLUS.values(), grid=GridSettings(a.n, a.n))
    for x in r.results:
        print(x.configuration, x.total_energy, x.converged)
    print('Best among candidates:', r.best.configuration if r.best else None, 'failures:', r.failures)
