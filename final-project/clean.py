"""Clear results/ with python clean.py. Use -y to skip confirmation."""
import argparse
import shutil

from pathlib import Path

RESULTS = Path(__file__).resolve().parent / 'results'


def clean(confirm=True):
    results = RESULTS
    if results.is_symlink():
        raise ValueError(f'Unexpected results directory: {results}')

    if results.exists() and any(results.iterdir()):
        if confirm and input(f'Delete everything in {results}? [y/N] ').strip().lower() != 'y':
            return False

        for path in results.iterdir():
            if path.is_symlink() or path.is_file():
                path.unlink()
            else:
                shutil.rmtree(path)

    (results / 'tables').mkdir(parents=True, exist_ok=True)
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Delete all outputs inside results/.')
    parser.add_argument('-y', '--yes', action='store_true', help='skip confirmation')
    args = parser.parse_args()
    print('Results cleared.' if clean(confirm=not args.yes) else 'Cancelled.')
