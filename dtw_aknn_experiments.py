#!/usr/bin/env python3
"""
DTW-AkNN: Decision-Tree-Weighted Adaptive k-Nearest Neighbors
Full reproduction code for the paper .

All models (CART, KNN, weighted KNN, Random Forest, DTW-AkNN and its
ablation variants) are implemented from first principles in NumPy; no
external ML library is used for any model. scikit-learn is used ONLY to
load the UCI Breast Cancer Wisconsin (Diagnostic) dataset (bundled copy,
no network access needed).

Outputs:
  results.json          all numeric results
  data/benchmark_seed{1..10}.csv   the 10 synthetic benchmarks
  data/wdbc.csv         UCI WDBC dataset copy

Usage: python3 dtw_aknn_experiments.py
"""
import json
import os
import time

import numpy as np

# ----------------------------- configuration ------------------------------
N_SAMPLES = 3000
D_INF, D_NOISE = 4, 20
SHIFT = 1.8                      # class-conditional mean shift (in sd units)
SEEDS = list(range(1, 11))       # 10 independent benchmarks
FOLD_SEED = 1
N_FOLDS = 5
# Frozen DTW-AkNN hyperparameters (grid-searched once on a held-out
# benchmark, seed 0, in an earlier tuning pass; frozen for all runs here).
K_BASE, K_MIN, K_MAX = 8, 3, 10
TREE_DEPTH, MIN_LEAF = 6, 60
K_FIXED = 5                      # baseline KNN k
RF_SPOT_SEEDS = [1, 2, 7]        # 3-seed Random Forest capacity spot-check

OUT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(OUT, "data")
os.makedirs(DATA_DIR, exist_ok=True)


# ------------------------------- datasets ---------------------------------
def gen_benchmark(seed, n=N_SAMPLES, d_inf=D_INF, d_noise=D_NOISE,
                  shift=SHIFT):
    """Binary benchmark: d_inf informative features with a class-conditional
    Gaussian mean shift of `shift` sd, d_noise pure-noise features.
    Standardized to zero mean, unit variance."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(0.0, 1.0, (n, d_inf + d_noise))
    X[:, :d_inf] += (y[:, None] - 0.5) * shift
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return X, y


def stratified_kfold(y, k=N_FOLDS, seed=FOLD_SEED):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for i, chunk in enumerate(np.array_split(idx, k)):
            folds[i].extend(chunk.tolist())
    return [np.sort(np.array(f)) for f in folds]


# ----------------------------- CART (from scratch) -------------------------
class CART:
    """CART decision tree, Gini impurity, exact greedy splits."""

    def __init__(self, max_depth=TREE_DEPTH, min_leaf=MIN_LEAF,
                 max_features=None, rng=None, store_leaf_idx=True):
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.max_features = max_features
        self.rng = rng or np.random.default_rng(0)
        self.store_leaf_idx = store_leaf_idx

    @staticmethod
    def _gini(n1, n):
        if n == 0:
            return 0.0
        p = n1 / n
        return 1.0 - p * p - (1.0 - p) * (1.0 - p)

    def fit(self, X, y):
        self.N = len(y)
        self.d = X.shape[1]
        self.importances = np.zeros(self.d)
        self.nodes = []          # dicts
        self.leaves = []         # dicts: idx, n, purity, majority
        self._X, self._y = X, y
        self._build(np.arange(self.N), 0)
        s = self.importances.sum()
        self.importances = (self.importances / s if s > 0
                            else np.full(self.d, 1.0 / self.d))
        del self._X, self._y
        return self

    def _leaf(self, idx):
        y = self._y[idx]
        n1 = int(y.sum())
        n = len(y)
        maj = 1 if n1 * 2 >= n else 0
        purity = max(n1, n - n1) / n
        leaf_id = len(self.leaves)
        self.leaves.append({
            "idx": idx.copy() if self.store_leaf_idx else None,
            "n": n, "purity": purity, "majority": maj})
        node_id = len(self.nodes)
        self.nodes.append({"leaf": leaf_id})
        return node_id

    def _build(self, idx, depth):
        y = self._y[idx]
        n = len(idx)
        n1 = int(y.sum())
        g_parent = self._gini(n1, n)
        if (depth >= self.max_depth or n < 2 * self.min_leaf
                or n1 == 0 or n1 == n):
            return self._leaf(idx)

        feats = np.arange(self.d)
        if self.max_features is not None and self.max_features < self.d:
            feats = self.rng.choice(self.d, self.max_features, replace=False)

        best = (0.0, None, None)  # decrease, feature, threshold
        Xn = self._X[idx]
        for f in feats:
            order = np.argsort(Xn[:, f], kind="mergesort")
            xs = Xn[order, f]
            ys = y[order]
            c1 = np.cumsum(ys)
            i = np.arange(self.min_leaf, n - self.min_leaf + 1)
            if len(i) == 0:
                continue
            valid = xs[i - 1] < xs[i]
            i = i[valid]
            if len(i) == 0:
                continue
            n_l = i.astype(float)
            n1_l = c1[i - 1].astype(float)
            n_r = n - n_l
            n1_r = n1 - n1_l
            p_l = n1_l / n_l
            p_r = n1_r / n_r
            g_l = 1 - p_l**2 - (1 - p_l)**2
            g_r = 1 - p_r**2 - (1 - p_r)**2
            g_child = (n_l * g_l + n_r * g_r) / n
            dec = g_parent - g_child
            j = int(np.argmax(dec))
            if dec[j] > best[0] + 1e-12:
                thr = 0.5 * (xs[i[j] - 1] + xs[i[j]])
                best = (float(dec[j]), int(f), thr)

        if best[1] is None:
            return self._leaf(idx)

        dec, f, thr = best
        self.importances[f] += (n / self.N) * dec
        node_id = len(self.nodes)
        self.nodes.append({"feature": f, "thr": thr, "l": -1, "r": -1})
        mask = self._X[idx, f] <= thr
        left = self._build(idx[mask], depth + 1)
        right = self._build(idx[~mask], depth + 1)
        self.nodes[node_id]["l"] = left
        self.nodes[node_id]["r"] = right
        return node_id

    # note: root is the LAST top-level call => root id is 0 only if built
    # first; we build root first so root id == 0 unless it is a leaf; the
    # recursive scheme above appends parent before children, so root id = 0.
    def route(self, x):
        nid = 0
        node = self.nodes[nid]
        while "leaf" not in node:
            nid = node["l"] if x[node["feature"]] <= node["thr"] else node["r"]
            node = self.nodes[nid]
        return self.leaves[node["leaf"]]

    def predict(self, X):
        return np.array([self.route(x)["majority"] for x in X])

    def n_leaves(self):
        return len(self.leaves)


# ----------------------------- Random Forest ------------------------------
class RandomForest:
    def __init__(self, n_trees, max_depth=TREE_DEPTH, seed=0):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.seed = seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        d = X.shape[1]
        mf = max(1, int(round(np.sqrt(d))))
        self.trees = []
        n = len(y)
        for _ in range(self.n_trees):
            boot = rng.integers(0, n, n)
            t = CART(max_depth=self.max_depth, min_leaf=1, max_features=mf,
                     rng=rng, store_leaf_idx=False)
            t.fit(X[boot], y[boot])
            self.trees.append(t)
        return self

    def predict(self, X):
        votes = np.zeros(len(X))
        for t in self.trees:
            votes += t.predict(X)
        return (votes * 2 >= self.n_trees).astype(int)


# ------------------------ KNN-family (per-query) ---------------------------
# All KNN-family models share one per-query implementation so that timing
# differences reflect ONLY the candidate-set size, metric, and k -- not
# implementation style.
def _vote(labels, fallback):
    n1 = int(labels.sum())
    n0 = len(labels) - n1
    if n1 == n0:
        return fallback
    return 1 if n1 > n0 else 0


def knn_family_predict(Xtr, ytr, Xte, *, weights=None, k_fixed=K_FIXED,
                       tree=None, adaptive_k=False, leaf_restrict=False):
    """Generic per-query KNN. `tree` needed if adaptive_k or leaf_restrict."""
    n_tr = len(ytr)
    w = weights
    preds = np.empty(len(Xte), dtype=int)
    all_idx = np.arange(n_tr)
    for qi, x in enumerate(Xte):
        leaf = tree.route(x) if (adaptive_k or leaf_restrict) else None
        if adaptive_k:
            k = int(np.clip(round(K_BASE * (1.0 - leaf["purity"])
                                  * np.sqrt(leaf["n"] / tree.N)),
                            K_MIN, K_MAX))
        else:
            k = k_fixed
        if leaf_restrict:
            cand = leaf["idx"]
            if len(cand) < k:          # fallback for undersized leaves
                cand = all_idx
        else:
            cand = all_idx
        diff = Xtr[cand] - x
        if w is not None:
            d2 = (diff * diff) @ w
        else:
            d2 = np.einsum("ij,ij->i", diff, diff)
        kk = min(k, len(cand))
        nn = cand[np.argpartition(d2, kk - 1)[:kk]]
        fallback = leaf["majority"] if leaf is not None else int(
            ytr.sum() * 2 >= n_tr)
        preds[qi] = _vote(ytr[nn], fallback)
    return preds


def static_weights(Xtr, ytr):
    """Tree-independent class-mean-difference feature weights."""
    mu1 = Xtr[ytr == 1].mean(axis=0)
    mu0 = Xtr[ytr == 0].mean(axis=0)
    w = np.abs(mu1 - mu0)
    s = w.sum()
    return w / s if s > 0 else np.full(Xtr.shape[1], 1 / Xtr.shape[1])


# ------------------------------ statistics --------------------------------
def _rankdata(a):
    order = np.argsort(a)
    ranks = np.empty(len(a))
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def exact_wilcoxon(diffs):
    """Exact two-tailed Wilcoxon signed-rank test (full 2^n enumeration)
    plus rank-biserial effect size r."""
    d = np.asarray(diffs, dtype=float)
    d = d[d != 0.0]
    n = len(d)
    if n == 0:
        return 1.0, 0.0
    ranks = _rankdata(np.abs(d))
    w_pos = ranks[d > 0].sum()
    w_neg = ranks[d < 0].sum()
    S = ranks.sum()
    r_rb = (w_pos - w_neg) / S
    mu = S / 2.0
    obs = abs(w_pos - mu)
    count = 0
    for m in range(2 ** n):
        w = sum(ranks[b] for b in range(n) if (m >> b) & 1)
        if abs(w - mu) >= obs - 1e-12:
            count += 1
    return count / (2 ** n), r_rb


def holm_bonferroni(pvals, alpha=0.05):
    order = np.argsort(pvals)
    m = len(pvals)
    sig = [False] * m
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (m - rank):
            sig[i] = True
        else:
            break
    return sig


# ---------------------------- experiment loop ------------------------------
MODELS_MAIN = ["dt", "knn", "static_wknn", "rf10",
               "adaptive_k_only", "leaf_restrict_only", "tree_weight_only",
               "weight_restrict", "dtw_aknn"]


def run_fold(Xtr, ytr, Xte, yte, seed, rf_trees=(10,), time_models=True):
    res = {}
    t0 = time.perf_counter()
    tree = CART().fit(Xtr, ytr)
    res["fit_dt_s"] = time.perf_counter() - t0
    tw = tree.importances
    sw = static_weights(Xtr, ytr)

    res["_leafstats"] = (tree.n_leaves(),
                         float(np.mean([lf["n"] for lf in tree.leaves])))

    def timed(name, fn):
        t0 = time.perf_counter()
        pred = fn()
        dt = time.perf_counter() - t0
        res[name] = float((pred == yte).mean())
        if time_models:
            res[name + "_ms"] = dt / len(yte) * 1000.0

    timed("dt", lambda: tree.predict(Xte))
    timed("knn", lambda: knn_family_predict(Xtr, ytr, Xte))
    timed("static_wknn",
          lambda: knn_family_predict(Xtr, ytr, Xte, weights=sw))
    timed("adaptive_k_only",
          lambda: knn_family_predict(Xtr, ytr, Xte, tree=tree,
                                     adaptive_k=True))
    timed("leaf_restrict_only",
          lambda: knn_family_predict(Xtr, ytr, Xte, tree=tree,
                                     leaf_restrict=True))
    timed("tree_weight_only",
          lambda: knn_family_predict(Xtr, ytr, Xte, weights=tw))
    timed("weight_restrict",
          lambda: knn_family_predict(Xtr, ytr, Xte, weights=tw, tree=tree,
                                     leaf_restrict=True))
    timed("dtw_aknn",
          lambda: knn_family_predict(Xtr, ytr, Xte, weights=tw, tree=tree,
                                     adaptive_k=True, leaf_restrict=True))
    for T in rf_trees:
        t0 = time.perf_counter()
        rf = RandomForest(T, seed=seed * 1000 + T).fit(Xtr, ytr)
        res[f"fit_rf{T}_s"] = time.perf_counter() - t0
        timed(f"rf{T}", lambda rf=rf: rf.predict(Xte))
    return res


def run_protocol(X, y, seed, rf_trees=(10,)):
    folds = stratified_kfold(y)
    per_fold = []
    for i in range(N_FOLDS):
        te = folds[i]
        tr = np.sort(np.concatenate([folds[j] for j in range(N_FOLDS)
                                     if j != i]))
        per_fold.append(run_fold(X[tr], y[tr], X[te], y[te], seed,
                                 rf_trees=rf_trees))
    return per_fold


def load_results():
    path = os.path.join(OUT, "results.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_results(results):
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=2)


def stage_synthetic(results):
    # ---------------- A. synthetic 10-seed protocol -----------------------
    print("=== A. Synthetic 10-seed x 5-fold protocol ===", flush=True)
    seed_means = {m: [] for m in MODELS_MAIN}
    times = {m: [] for m in MODELS_MAIN}
    leafcounts, leafsizes = [], []
    fit_dt, fit_rf10 = [], []
    for seed in SEEDS:
        X, y = gen_benchmark(seed)
        hdr = ",".join([f"f{j+1}" for j in range(X.shape[1])] + ["label"])
        np.savetxt(os.path.join(DATA_DIR, f"benchmark_seed{seed}.csv"),
                   np.column_stack([X, y]), delimiter=",", header=hdr,
                   comments="", fmt="%.6f")
        pf = run_protocol(X, y, seed)
        for m in MODELS_MAIN:
            seed_means[m].append(float(np.mean([f[m] for f in pf])))
            times[m].extend([f[m + "_ms"] for f in pf])
        leafcounts.extend([f["_leafstats"][0] for f in pf])
        leafsizes.extend([f["_leafstats"][1] for f in pf])
        fit_dt.extend([f["fit_dt_s"] for f in pf])
        fit_rf10.extend([f["fit_rf10_s"] for f in pf])
        print(f"  seed {seed}: " + " ".join(
            f"{m}={seed_means[m][-1]*100:.2f}" for m in MODELS_MAIN),
            flush=True)

    results["synthetic"] = {
        m: {"acc_mean": float(np.mean(seed_means[m]) * 100),
            "acc_std": float(np.std(seed_means[m], ddof=1) * 100),
            "ms_per_query": float(np.mean(times[m])),
            "seed_means": [float(v * 100) for v in seed_means[m]]}
        for m in MODELS_MAIN}
    results["fit_times_s"] = {
        "dt": float(np.mean(fit_dt)), "rf10": float(np.mean(fit_rf10))}
    ntr = int(N_SAMPLES * (N_FOLDS - 1) / N_FOLDS)
    results["leafstats"] = {
        "leaves_mean": float(np.mean(leafcounts)),
        "leaves_std": float(np.std(leafcounts, ddof=1)),
        "leafsize_mean": float(np.mean(leafsizes)),
        "leafsize_std": float(np.std(leafsizes, ddof=1)),
        "n_train": ntr,
        "candidate_reduction_pct": float(
            100 * (1 - np.mean(leafsizes) / ntr))}

    # ---------------- B. statistics ---------------------------------------
    print("=== B. Exact Wilcoxon + Holm-Bonferroni ===", flush=True)
    ref = np.array(seed_means["dtw_aknn"])
    comps = {}
    pvals, keys = [], []
    for m in ["dt", "knn", "static_wknn", "rf10"]:
        diffs = ref - np.array(seed_means[m])
        p, r = exact_wilcoxon(diffs)
        wins = int((diffs > 0).sum())
        comps[m] = {"p": p, "r": r, "wins_of_10": wins}
        pvals.append(p)
        keys.append(m)
        print(f"  vs {m}: wins={wins}/10 p={p:.5f} r={r:+.2f}", flush=True)
    sig = holm_bonferroni(pvals)
    for k, s in zip(keys, sig):
        comps[k]["holm_significant"] = bool(s)
    results["wilcoxon_vs_dtw_aknn"] = comps

    # timing stability check (7 repeats, seed 1 fold 1)
    X, y = gen_benchmark(1)
    folds = stratified_kfold(y)
    te, tr = folds[0], np.sort(np.concatenate(folds[1:]))
    reps = {m: [] for m in ["knn", "static_wknn", "dtw_aknn", "dt"]}
    tree = CART().fit(X[tr], y[tr])
    tw = tree.importances
    sw = static_weights(X[tr], y[tr])
    for _ in range(7):
        for m in reps:
            t0 = time.perf_counter()
            if m == "dt":
                tree.predict(X[te])
            elif m == "knn":
                knn_family_predict(X[tr], y[tr], X[te])
            elif m == "static_wknn":
                knn_family_predict(X[tr], y[tr], X[te], weights=sw)
            else:
                knn_family_predict(X[tr], y[tr], X[te], weights=tw,
                                   tree=tree, adaptive_k=True,
                                   leaf_restrict=True)
            reps[m].append((time.perf_counter() - t0) / len(te) * 1000)
    results["timing_stability_sd_ms"] = {
        m: float(np.std(v, ddof=1)) for m, v in reps.items()}

def stage_rf(results, seeds):
    # ---------------- C. RF capacity spot-check ---------------------------
    print(f"=== C. RF capacity spot-check, seeds {seeds} ===", flush=True)
    raw = results.setdefault("rf_capacity_raw", {})
    models = ["rf10", "rf50", "rf100", "dtw_aknn"]
    for seed in seeds:
        X, y = gen_benchmark(seed)
        pf = run_protocol(X, y, seed, rf_trees=(10, 50, 100))
        r = raw[str(seed)] = {}
        for m in models:
            r[m] = float(np.mean([f[m] for f in pf]))
            r[m + "_ms"] = float(np.mean([f[m + "_ms"] for f in pf]))
        for T in (10, 50, 100):
            r[f"fit_rf{T}_s"] = float(
                np.mean([f[f"fit_rf{T}_s"] for f in pf]))
        r["fit_dt_s"] = float(np.mean([f["fit_dt_s"] for f in pf]))
        print(f"  seed {seed}: " + " ".join(
            f"{m}={r[m]*100:.2f}" for m in models), flush=True)
        save_results(results)
    done = sorted(raw.keys(), key=int)
    agg = {m: {"acc_mean": float(np.mean([raw[s][m] for s in done]) * 100),
               "acc_std": float(np.std([raw[s][m] for s in done],
                                       ddof=1) * 100) if len(done) > 1
               else 0.0,
               "ms_per_query": float(
                   np.mean([raw[s][m + "_ms"] for s in done]))}
           for m in models}
    agg["fit_s"] = {f"rf{T}": float(
        np.mean([raw[s][f"fit_rf{T}_s"] for s in done]))
        for T in (10, 50, 100)}
    agg["fit_s"]["dt"] = float(np.mean([raw[s]["fit_dt_s"] for s in done]))
    agg["seeds"] = [int(s) for s in done]
    results["rf_capacity"] = agg


def stage_wdbc(results):
    # ---------------- D. UCI WDBC transfer check --------------------------
    print("=== D. UCI WDBC transfer check ===", flush=True)
    try:
        from sklearn.datasets import load_breast_cancer
        ds = load_breast_cancer()
        Xw, yw = ds.data.astype(float), ds.target.astype(int)
        hdr = ",".join(list(ds.feature_names) + ["label"])
        np.savetxt(os.path.join(DATA_DIR, "wdbc.csv"),
                   np.column_stack([Xw, yw]), delimiter=",", header=hdr,
                   comments="", fmt="%.6f")
        wd_models = ["dt", "knn", "static_wknn", "rf10", "tree_weight_only",
                     "weight_restrict", "dtw_aknn"]
        rep_means = {m: [] for m in wd_models}
        for rep_seed in SEEDS:
            folds = stratified_kfold(yw, seed=rep_seed)
            accs = {m: [] for m in wd_models}
            for i in range(N_FOLDS):
                te = folds[i]
                tr = np.sort(np.concatenate(
                    [folds[j] for j in range(N_FOLDS) if j != i]))
                mu, sd = Xw[tr].mean(0), Xw[tr].std(0)
                sd[sd == 0] = 1.0
                Xtr, Xte = (Xw[tr] - mu) / sd, (Xw[te] - mu) / sd
                fr = run_fold(Xtr, yw[tr], Xte, yw[te], rep_seed,
                              time_models=False)
                for m in wd_models:
                    accs[m].append(fr[m])
            for m in wd_models:
                rep_means[m].append(float(np.mean(accs[m])))
        results["wdbc"] = {
            m: {"acc_mean": float(np.mean(rep_means[m]) * 100),
                "acc_std": float(np.std(rep_means[m], ddof=1) * 100)}
            for m in wd_models}
        for m in wd_models:
            print(f"  {m}: {results['wdbc'][m]['acc_mean']:.2f} "
                  f"+/- {results['wdbc'][m]['acc_std']:.2f}", flush=True)
    except ImportError:
        results["wdbc"] = "scikit-learn unavailable; skipped"
        print("  skipped (no sklearn)", flush=True)


def main():
    import sys
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    results = load_results()
    results["config"] = {
        "n": N_SAMPLES, "d_inf": D_INF, "d_noise": D_NOISE, "shift": SHIFT,
        "seeds": SEEDS, "folds": N_FOLDS, "fold_seed": FOLD_SEED,
        "k_base": K_BASE, "k_min": K_MIN, "k_max": K_MAX,
        "tree_depth": TREE_DEPTH, "min_leaf": MIN_LEAF, "k_fixed": K_FIXED}
    if stage in ("all", "synthetic"):
        stage_synthetic(results)
        save_results(results)
    if stage in ("all", "rf"):
        seeds = ([int(s) for s in sys.argv[2:]] if len(sys.argv) > 2
                 else RF_SPOT_SEEDS)
        stage_rf(results, seeds)
        save_results(results)
    if stage in ("all", "wdbc"):
        stage_wdbc(results)
        save_results(results)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
