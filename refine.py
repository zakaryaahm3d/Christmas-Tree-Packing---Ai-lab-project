"""Refine an existing submission.csv: python refine.py [rounds] [seed]

Uses the functions of christmas_tree_packing.ipynb. In every round each size n
is annealed again from several starting layouts:
  * its own best layout, with a small and a large starting gap,
  * the layouts of n + 1, n + 2 and n + 3 with trees removed,
  * the layout of n - 1 with one tree added,
  * for n <= 40 also hot runs from random layouts.
A layout is replaced only when the new square is smaller, so the score can never
get worse. All starts of a round come from the previous round and all seeds are
fixed, so a run on the same input file can be repeated exactly.
"""
import json
import math
import sys
import time

import matplotlib
matplotlib.use('Agg')

# Load only the notebook cells that define things (not the hour-long search).
NEEDED = ("NOTEBOOK_START = time.time()", "class ChristmasTree", "def write_csv", "def evaluate(",
          "def check_submission", "TREE_AREA = 0.245625", "def removal_candidates", "def anneal(",
          "def polish(", "def submission_rows")
with open('christmas_tree_packing.ipynb', encoding='utf-8') as f:
    cells = [''.join(c['source']) for c in json.load(f)['cells'] if c['cell_type'] == 'code']
for key in NEEDED:
    code = next(c for c in cells if key in c)
    if key == "def write_csv":                       # definition only, skip the baseline run
        code = code.split('random.seed(42)')[0]
    if key == "def check_submission":
        code = code.split('start = time.time()')[0]
    if key == "def submission_rows":
        code = code.split("write_csv(submission_rows(construction)")[0]
    if key == "def anneal(":
        # Fix: the notebook tests for overlaps only when the layout shrinks (k < 1). Trees can
        # hook into each other, so spreading them apart can also cause an overlap.
        assert code.count('if accept and k < 1:') == 1
        code = code.replace('if accept and k < 1:', 'if accept:')
    exec(code)

PATH = 'submission.csv'


def load(path):
    """{n: (side, layout)} from a submission file."""
    df = pd.read_csv(path, dtype=str)
    rows = np.column_stack([df[c].str[1:].astype(float) for c in ('x', 'y', 'deg')])
    rows[:, 2] = np.radians(rows[:, 2])
    layouts, first = {}, 0
    for n in range(1, N_MAX + 1):
        lay = np.ascontiguousarray(rows[first:first + n])
        first += n
        while not is_valid(lay):                     # undo the rounding of the CSV file
            lay[:, :2] *= 1 + 1e-9
        layouts[n] = (side_length(lay), lay)
    return layouts


def refine_size(n, old, seed):
    """Best (side, layout) for n found from the layouts of the previous round."""
    side, lay = old[n]
    jobs = [(lay, 1_000_000, gap, .02) for gap in (.02, .1, .2)]
    for extra in (1, 2, 3):
        if n + extra <= N_MAX:
            source = old[n + extra][1]
            for _ in range(extra - 1):
                source = removal_candidates(source, 1)[0]
            jobs += [(s, 1_000_000, .03, .02) for s in removal_candidates(source, 2 if extra == 1 else 1)]
    if n > 1:
        jobs.append((insert_tree(old[n - 1][1], 200_000, seed), 1_000_000, .05, .02))
    if n <= 40:
        jobs += [(random_layout(n, seed + k), 2_000_000, .6, .02) for k in range(16)]
    found = sorted((run(s, its, gap, seed + k, relocate=rel) for k, (s, its, gap, rel) in enumerate(jobs)),
                   key=lambda item: item[0])
    winner = min((polish(s, 500_000, seed) for d, s in found[:2] if d < 1.003 * side),
                 key=lambda item: item[0], default=old[n])
    return winner if winner[0] < side and is_valid(winner[1]) else old[n]


def score_of(layouts):
    return sum(side ** 2 / n for n, (side, _) in layouts.items())


if __name__ == '__main__':
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    first_seed = int(sys.argv[2]) if len(sys.argv) > 2 else 50_000
    best = load(PATH)
    first_score = evaluate(PATH)
    print(f'start    {first_score:.6f}', flush=True)
    for r in range(rounds):
        start = time.time()
        sizes = range(1, N_MAX + 1)
        new = dict(zip(sizes, POOL.map(lambda n: refine_size(n, best, first_seed + 1000 * r + n), sizes)))
        improved = sum(new[n][0] < best[n][0] - 1e-9 for n in sizes)
        best = new
        write_csv(submission_rows(best), 'refined.csv', 12)
        print(f'round {r + 1}  {score_of(best):.6f}  {improved} sizes improved  {time.time() - start:.0f} s', flush=True)
    problems, _ = check_submission('refined.csv')
    score = evaluate('refined.csv')
    assert not problems and score < first_score, 'no valid improvement'
    os.replace('refined.csv', PATH)
    print(f'saved {PATH}: {first_score:.6f} -> {score:.6f}')
