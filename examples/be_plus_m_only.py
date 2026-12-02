"""Be+ with fixed magnetic occupations and automatic z-parity selection."""

import argparse
from scf.system import Configuration, ElectronicSystem
from grid.mesh import GridSettings
from scf.uhf import SCFSettings, run_uhf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--field', type=float, default=1.0)
    parser.add_argument('--n', type=int, default=80)
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()

    system = ElectronicSystem(Z=4, B=args.field, n_alpha=1, n_beta=2)
    configuration = Configuration(alpha=(0,), beta=(0, -1))
    result = run_uhf(
        system, configuration=configuration,
        grid=GridSettings(n_rho=args.n, n_z=args.n),
        settings=SCFSettings(verbose=args.verbose),
    )
    for trial in result.configuration_trials:
        print(trial.configuration, trial.energy, trial.converged, trial.error or '')
    print('Selected:', result.configuration)
    print(f'E = {result.total_energy:.12f} Ha')
    print('Converged:', result.converged)


if __name__ == '__main__':
    main()
