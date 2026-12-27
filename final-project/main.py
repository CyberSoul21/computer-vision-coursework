"""Run the pipeline, a range, or a separate map with python main.py --initial-pair 13 16."""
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
    's04b_view_graph',
    's05_feature_tracks',
    's06_relative_pose',
    's07_triangulation',
    's08_bundle_adjustment',
    's09_pose_estimation',
    's10_incremental_sfm',
    's11_localisation',
]


def main():
    parser = argparse.ArgumentParser(description='Run the fisheye SfM pipeline.')
    parser.add_argument('--from', dest='first', type=int)
    parser.add_argument('--to', dest='last', type=int)
    parser.add_argument('--initial-pair', type=int, nargs=2, metavar=('I', 'J'),
                        help='Reuse steps 01–05 and run 06–11 in a separate folder.')
    parser.add_argument('--tri-angle', type=float, metavar='DEG',
                        help='Minimum triangulation angle for an --initial-pair experiment.')
    parser.add_argument('--clean', action='store_true', help='clear results before step 1')
    parser.add_argument('-y', '--yes', action='store_true', help='skip cleanup confirmation')
    args = parser.parse_args()

    if args.tri_angle is not None:
        if not args.initial_pair or not 0 < args.tri_angle < 180:
            parser.error('--tri-angle requires --initial-pair and an angle between 0 and 180 degrees.')
    if args.initial_pair:
        if args.clean or args.first is not None or args.last is not None:
            parser.error('--initial-pair runs steps 06–11 and cannot be combined with --clean, --from or --to.')
        args.first = STEPS.index('s06_relative_pose') + 1
        args.last = STEPS.index('s11_localisation') + 1
    if args.first is None:
        args.first = 1
    if args.last is None:
        args.last = len(STEPS)
    if not 1 <= args.first <= args.last <= len(STEPS):
        parser.error(f'Choose a valid range between 1 and {len(STEPS)}.')
    if args.clean and args.first != 1:
        parser.error('Cleaning removes earlier results. Start at step 1 or omit --clean.')
    if args.clean and not clean(confirm=not args.yes):
        return

    import matplotlib
    matplotlib.use('Agg')
    import config as cfg
    if args.initial_pair:
        cfg.useInitialPair(*args.initial_pair, triAngle=args.tri_angle)
        print(f'Experiment: {cfg.MAP_DIR}')

    times = []
    for name in STEPS[args.first - 1:args.last]:
        print(f'\n--- {name} ---')
        start = perf_counter()
        import_module(name).run(show=False)
        elapsed = perf_counter() - start
        times.append((name, round(elapsed, 1)))
        print(f'{name} finished in {elapsed:.1f} s')

    print(f'Total: {sum(t for _, t in times):.1f} s')
    with (cfg.MAP_TABLES_DIR / 'main_times.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['step', 'time_s'])
        writer.writerows(times)


if __name__ == '__main__':
    main()
