"""Refine an existing submission.csv: python refine.py [rounds] [seed]

Uses the functions of christmas_tree_packing.ipynb. In every round each size n
is annealed again from several starting layouts:
  * its own best layout, with a small and a large starting gap,
  * the layouts of n + 1, n + 2 and n + 3 with trees removed,
  * the layout of n - 1 with one tree added,
  * the best square windows of n trees cut out of all larger layouts,
  * for n <= 60 also long, hot runs from its own and from random layouts.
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


@njit(nogil=True)
def windows(boxes):
    """For every n: smallest square window of the layout that holds n whole trees.

    The lower left corner of a window is tried at every (left edge, bottom edge)
    pair of trees. Returns the sides and the corners, indexed by n."""
    m = len(boxes)
    sides, corners = np.full(m + 1, 1e9), np.zeros((m + 1, 2))
    need = np.empty(m)
    for a in range(m):
        for b in range(m):
            x, y = boxes[a, 0], boxes[b, 2]
            count = 0
            for i in range(m):
                if boxes[i, 0] >= x and boxes[i, 2] >= y:
                    need[count] = max(boxes[i, 1] - x, boxes[i, 3] - y)
                    count += 1
            ordered = np.sort(need[:count])
            for k in range(count):
                if ordered[k] < sides[k + 1]:
                    sides[k + 1] = ordered[k]
                    corners[k + 1] = (x, y)
    return sides, corners


def cut_windows(layouts, keep=3):
    """{n: [layouts of n trees]}, the smallest windows from different larger layouts."""
    def cut(m):
        lay = layouts[m][1]
        boxes = np.array([(x + e[0], x + e[1], y + e[2], y + e[3]) for x, y, a in lay
                          for e in [extent(math.cos(a), math.sin(a))]])
        sides, corners = windows(boxes)
        found = []
        for n in range(1, m):
            x, y = corners[n]
            need = np.maximum(boxes[:, 1] - x, boxes[:, 3] - y)
            need[(boxes[:, 0] < x) | (boxes[:, 2] < y)] = 1e9
            found.append((n, sides[n], lay[np.argsort(need, kind='stable')[:n]].copy()))
        return found
    cuts = {n: [] for n in range(1, N_MAX + 1)}
    for found in POOL.map(cut, range(2, N_MAX + 1)):
        for n, side, lay in found:
            cuts[n].append((side, lay))
    return {n: [lay for _, lay in sorted(c, key=lambda item: item[0])[:keep]] for n, c in cuts.items()}


def refine_size(n, old, cuts, seed):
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
    jobs += [(lay_cut, 1_000_000, .08, .02) for lay_cut in cuts[n]]
    if n <= 60:                                      # small sizes: longer and hotter runs
        jobs += [(lay, 4_000_000, gap, .02) for gap in (.3, .4)]
        jobs += [(random_layout(n, seed + k), 4_000_000, .6, .02) for k in range(12)]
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
        cuts = cut_windows(best)
        new = dict(zip(sizes, POOL.map(lambda n: refine_size(n, best, cuts, first_seed + 1000 * r + n), sizes)))
        improved = sum(new[n][0] < best[n][0] - 1e-9 for n in sizes)
        best = new
        write_csv(submission_rows(best), 'refined.csv', 12)
        print(f'round {r + 1}  {score_of(best):.6f}  {improved} sizes improved  {time.time() - start:.0f} s', flush=True)
    problems, _ = check_submission('refined.csv')
    score = evaluate('refined.csv')
    assert not problems and score < first_score, 'no valid improvement'
    os.replace('refined.csv', PATH)
    print(f'saved {PATH}: {first_score:.6f} -> {score:.6f}')
