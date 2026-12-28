# Christmas Tree Packing Optimization

For every n from 1 to 200, pack n identical Christmas-tree shapes into the smallest possible square without overlaps. Trees can be moved and rotated. The score is Σ sₙ² / n, where sₙ is the side of the square (**lower is better**).

**Final score: 70.4142**, which is 60.64% better than the starter baseline.

## Results

| Method | Total score | Improvement | Running time |
|---|---|---|---|
| Baseline (seed 42) | 178.9197 | 0% | 5.6 s |
| Construction (cuts and tilted grids) | 73.1684 | 59.11% | 54 s |
| Optimized (annealing and sweeps) | 70.7703 | 60.45% | 56 min |
| Refined (`refine.py`, 7 rounds) | 70.4142 | 60.64% | about 155 min extra |

Times were measured on a 2-core Intel Xeon @ 2.10 GHz with no GPU.

## Method

1. **Fast overlap test.** Each tree is split into four convex parts and checked with the separating axis theorem, compiled with Numba. It agreed with Shapely on 20,000 random pairs.
2. **Construction.** Upright and upside-down trees interlock. This pair is repeated to form dense patterns, which are either cut into squares or arranged as tilted grids.
3. **Simulated annealing.** Trees are shifted, rotated or relocated, and the whole layout is squeezed. Moves that cause overlaps are rejected.
4. **Sweeps.** Good layouts are passed between neighbouring sizes by removing or adding one tree.
5. **Refinement.** `refine.py` starts from the finished layouts and anneals every size again from several starts: its own layout, larger layouts with trees removed, the next smaller one with a tree added, and the best square windows cut out of all larger layouts. Sizes up to 60 also get longer, hotter runs. A layout is replaced only if its square gets smaller.

## Files

| File | Description |
|---|---|
| `christmas_tree_packing.ipynb` | Baseline, optimizer, evaluator, experiments and figures |
| `refine.py` | Improves an existing `submission.csv` |
| `submission.csv` | Final layouts for n = 1 to 200 (score 70.4142) |
| `Report.docx` | Project report |

## How to run

```bash
pip install numpy pandas matplotlib shapely numba jupyter
jupyter notebook christmas_tree_packing.ipynb
```

Then choose **Run All**. No input files are needed.

- `MODE = 'full'` (default) writes the notebook's own `submission.csv` (score 70.7703). **This overwrites the refined file**, so keep a copy.
- `MODE = 'quick'` uses smaller budgets, takes a few minutes and writes `submission_quick.csv`.
- `RUN_EXPERIMENTS = True` (default) also runs the parameter experiments.

The full notebook took about 64 minutes on the machine above. Random seeds are fixed.

To refine the current `submission.csv` further, run `python refine.py 1` (about 35 minutes per round). The refined file was built up over several runs, so one run from the notebook's output will not give exactly the same score.

## AI use

`refine.py` and the refined layouts were made with the help of an AI tool.

## Team

- Saadia Asghar
- Ali Abbas
- Zakarya Ahmad

Course: AI Lab


