# DTW-AkNN: a decision-tree-weighted adaptive k-nearest-neighbor classifier

Muhammad Ibrahim, MS Data Science, IQRA University, Karachi

**Paper:** [DTW-AkNN: A Decision-Tree-Weighted Adaptive k-Nearest Neighbor Algorithm for Efficient Classification](paper/DTW-AkNN_manuscript.pdf) (manuscript, 2026; prepared for journal submission). Developed from my course project for Tools and Techniques for Data Science.

## Idea

k-nearest neighbors weights every feature equally, uses one global k and searches the whole training set. DTW-AkNN trains one label-aware CART tree and uses it three ways:

1. **Feature weights:** each feature's total Gini impurity decrease in the tree becomes its weight in the kNN distance.
2. **Adaptive k:** the purity and size of the leaf a query falls into set that query's number of neighbors.
3. **Leaf-restricted search:** neighbors are searched only among the training points in the query's leaf (with a fallback to the full set if the leaf is too small).

"DTW" stands for Decision-Tree-Weighted; it has nothing to do with Dynamic Time Warping.

## Results (10 synthetic benchmarks × 5-fold CV)

Each benchmark has 3,000 rows, 4 informative and 20 pure-noise features. Hyperparameters were tuned once on a separate benchmark (seed 0) and then frozen.

| Model | Accuracy (%) | ms per query |
|---|---|---|
| Decision tree (CART) | 90.60 ± 0.77 | 0.0006 |
| kNN (k = 5) | 93.06 ± 0.66 | 0.0730 |
| Weighted kNN (static weights) | 95.86 ± 0.42 | 0.0773 |
| Random forest (10 trees) | 94.51 ± 0.52 | 0.0074 |
| Tree weighting only | 95.78 ± 0.56 | 0.0773 |
| Weighting + leaf restriction | 95.30 ± 0.48 | 0.0177 |
| **DTW-AkNN (full)** | **95.08 ± 0.51** | **0.0238** |

- DTW-AkNN beat the decision tree and kNN in 10 of 10 benchmarks and the 10-tree random forest in 9 of 10 (exact Wilcoxon signed-rank tests, Holm–Bonferroni corrected).
- It is **less accurate** than static weighted kNN (lost 10 of 10) but 3.2× faster per query, because leaf restriction shrinks the candidate pool by 93.8%.
- The ablation shows that feature weighting drives the accuracy gain, leaf restriction drives the speed gain, and adaptive k adds neither on these benchmarks. The simpler weighting + restriction variant is the recommended configuration.
- Limits: all benchmarks come from one synthetic family that favors feature weighting; real-data evaluation and indexed nearest-neighbor baselines are future work. See Section V-A of the paper.

## Reproduce

Requires Python 3 and NumPy (scikit-learn only for the optional UCI breast-cancer check).

```bash
python3 dtw_aknn_experiments.py synthetic   # 10-benchmark study and significance tests
python3 dtw_aknn_experiments.py rf          # random-forest capacity spot check (seeds 1, 2, 7)
python3 dtw_aknn_experiments.py wdbc        # UCI breast-cancer transfer check
python3 dtw_aknn_experiments.py             # everything
```

All models are implemented from scratch in NumPy. Accuracies and test statistics are deterministic (fixed seeds); per-query times depend on the machine. The paper's timings were measured on a 4-core ARM64 CPU.

## Files

| Path | Contents |
|---|---|
| `paper/DTW-AkNN_manuscript.pdf` | the manuscript |
| `dtw_aknn_experiments.py` | all models, the experiment driver and the significance tests |
| `results.json` | every number reported in the paper |
| `data/benchmark_seed{1..10}.csv` | the 10 generated benchmarks (24 features + label) |

## Citation

```
M. Ibrahim, "DTW-AkNN: A Decision-Tree-Weighted Adaptive k-Nearest Neighbor Algorithm for Efficient Classification," manuscript, 2026.
```
