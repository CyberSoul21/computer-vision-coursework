"""Run all steps, or select a range with python main.py --from 2 --to 4."""
import argparse
import csv
import sys
from importlib import import_module
from time import perf_counter

from clean import clean
from pathlib import Path

# The lab scripts import each other directly from src/.
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

STEPS = [
    's01_dataset',
    's02_matching',
    's03_unprojection',
    's04_essential_matrix_thread',
    's05_feature_tracks',
    's06_relative_pose',
    's07_triangulation',
    's08_bundle_adjustment',
    's09_pose_estimation',
]


def main():
    parser = argparse.ArgumentParser(description='Run the fisheye SfM pipeline.')
    parser.add_argument('--from', dest='first', type=int, default=1)
    parser.add_argument('--to', dest='last', type=int, default=len(STEPS))
    parser.add_argument('--clean', action='store_true', help='clear results before step 1')
    parser.add_argument('-y', '--yes', action='store_true', help='skip cleanup confirmation')
    args = parser.parse_args()

    if not 1 <= args.first <= args.last <= len(STEPS):
        parser.error(f'Choose a valid range between 1 and {len(STEPS)}.')
    if args.clean and args.first != 1:
        parser.error('Cleaning removes earlier results. Start at step 1 or omit --clean.')
    if args.clean and not clean(confirm=not args.yes):
        return

    import matplotlib
    matplotlib.use('Agg')
    from config import TABLES_DIR

    times = []
    for name in STEPS[args.first - 1:args.last]:
        print(f'\n--- {name} ---')
        start = perf_counter()
        import_module(name).run(show=False)
        elapsed = perf_counter() - start
        times.append((name, round(elapsed, 1)))
        print(f'{name} finished in {elapsed:.1f} s')

    print(f'Total: {sum(t for _, t in times):.1f} s')
    with (TABLES_DIR / 'main_times.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['step', 'time_s'])
        writer.writerows(times)


if __name__ == '__main__':
    main()
