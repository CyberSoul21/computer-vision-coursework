"""
main.py - Run the whole pipeline, one step after the other.
Each step is src/sXX_*.py; its run() computes, saves its outputs in results/,
prints a summary and saves the figures (show=False: no windows).

Usage (from final-project/):
    python main.py                 run every step
    python main.py --clean         delete results/ first (asks), then run every step
    python main.py --clean -y      same, without asking
    python main.py --from 5        run steps 5..last (the earlier results must exist)
    python main.py --from 2 --to 4 run steps 2..4
"""
import sys
import csv
import time
import argparse
import importlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')                          # figures are only saved, never shown

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

# Steps in execution order: add each new step here once it is written.
STEPS = ['s01_dataset',
         's02_matching',
         's03_unprojection',
         's04_essential_matrix',
         's05_feature_tracks',
         's06_relative_pose',
         's07_triangulation']


def main():
    parser = argparse.ArgumentParser(description='Run the SfM pipeline step by step.')
    parser.add_argument('--clean', action='store_true', help='delete results/ before running')
    parser.add_argument('-y', '--yes', action='store_true', help='do not ask before deleting')
    parser.add_argument('--from', dest='first', type=int, default=1, help='first step number')
    parser.add_argument('--to', dest='last', type=int, default=99, help='last step number')
    args = parser.parse_args()

    if args.clean:
        import clean
        if not clean.clean(confirm=not args.yes):
            return

    # imported here (after the clean), so each step creates its output folder again
    import config as cfg

    times = []
    for name in STEPS:
        if not args.first <= int(name[1:3]) <= args.last:
            continue
        print(f'\n{"=" * 70}\n{name}\n{"=" * 70}')
        t0 = time.perf_counter()
        importlib.import_module(name).run(show=False)
        times.append((name, time.perf_counter() - t0))

    print(f'\n{"=" * 70}\nTimes')
    for name, t in times:
        print(f'  {name:<24} {t:8.1f} s')
    print(f'  {"total":<24} {sum(t for _, t in times):8.1f} s')
    with open(cfg.TABLES_DIR / 'main_times.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'time_s'])
        w.writerows([(n, round(t, 1)) for n, t in times])


if __name__ == '__main__':
    main()
