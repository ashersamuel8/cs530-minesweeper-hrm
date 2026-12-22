"""Recomputes the README's results table from results/results.json and writes it to results/hrm_setups.csv.

Every row uses the same boards: the first 4,000 test boards, which is how many HRM alone played. The change from HRM
alone is paired by board.
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SETUPS = [('hrm_alone', 'HRM alone'), ('outcome', 'HRM + outcome head'), ('value', 'HRM + value head + one-step lookahead')]


def main():
    per_board = json.load(open(os.path.join(HERE, 'results', 'results.json')))['per_board']
    won = {k: np.array([int(c) for c in per_board[k]['won']]) for k, _ in SETUPS}
    n = min(len(w) for w in won.values())
    rows = []
    for k, name in SETUPS:
        d = 100.0 * (won[k][:n] - won['hrm_alone'][:n])
        half = 1.96 * d.std(ddof=1) / np.sqrt(n)
        rows.append([name, n, *(round(float(v), 2) for v in (100 * won[k][:n].mean(), d.mean(), d.mean() - half, d.mean() + half))])
    with open(os.path.join(HERE, 'results', 'hrm_setups.csv'), 'w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['setup', 'boards', 'win_pct', 'change_from_hrm_alone', 'ci95_low', 'ci95_high'])
        w.writerows(rows)
    for name, n, win, diff, lo, hi in rows:
        print(f'{name:40s} {win:5.2f}% of {n} boards   {diff:+.2f} points ({lo:+.2f} to {hi:+.2f})')


if __name__ == '__main__':
    main()
