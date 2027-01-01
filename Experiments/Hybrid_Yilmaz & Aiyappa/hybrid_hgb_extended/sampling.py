import sys
import warnings
import itertools
import sklearn
import scipy
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

# First six names are the conventional frozen_r5 arrays. Other spellings are
# candidates, never a request to generate new evaluation negatives.
ALIASES = {
    "train": "ogb_train_pos train_pos",
    "val": "ogb_val_pos ogb_valid_pos val_pos valid_pos",
    "test": "ogb_test_pos test_pos",
    "cres_train": "cres_train cres_train_neg",
    "cres_val": "cres_val cres_valid cres_val_neg",
    "cres": "cres_test cres_test_neg crescenddi_test_neg",
    "random": "random_neg_test ogb_test_neg_random ogb_test_neg_rand test_neg_random random_test_neg test_neg_rand neg_random random_neg test_random_neg ogb_test_neg",
    "matched": "degmatched_neg_test ogb_test_neg_matched ogb_test_neg_match test_neg_matched matched_test_neg test_neg_match neg_matched matched_neg test_matched_neg degree_matched_test_neg",
}
SIZES = dict(train=1066276, val=133263, test=133117, cres_train=2834,
             cres_val=404, cres=811, random=133117, matched=810)
PANELS = ("random", "matched", "cres")


# Each array has a hash to check whether two runs used the same
# pairs in the same order. Equal sample sizes alone would miss a changed pair.
def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<i8").tobytes()).hexdigest()


def keys(e, n):
    return e.min(axis=1) * n + e.max(axis=1)


def load_data(a):
    root = a.data_dir
    if (root / "frozen_r5").is_dir():
        root = root / "frozen_r5"
    mapping = json.loads(a.files.read_text()) if a.files else {}
    if set(mapping) - ALIASES.keys():
        raise ValueError("Unknown mapping key. Use " + str(list(ALIASES)))
    data, paths = {}, {}
    for k, names in ALIASES.items():
        options = [root / mapping[k]] if k in mapping else [
            root / (name + ".npy") for name in names.split()]
        found = [p for p in options if p.is_file()]
        if len(found) != 1:
            raise ValueError(f"Specify {k} in --files JSON. Found {found}. Available: "
                             + str(sorted(p.name for p in root.glob("*.npy"))))
        x = np.load(found[0], allow_pickle=False)
        if x.ndim == 2 and x.shape[1] != 2 and x.shape[0] == 2:
            x = x.T
        if x.ndim != 2 or x.shape[1] != 2 or x.dtype.kind not in "iu" or not len(x):
            raise ValueError(f"{k}: expected nonempty integer pairs")
        data[k] = x.astype(np.int64)
        paths[k] = str(found[0].resolve())
    return data, paths


# 1. Keep the evaluation pairs separate from the training draws.
# Reserve both directions because (A, B) and (B, A) describe the same pair.
# An eligible non-edge is an assumed negative. It could be an unknown interaction.
def validate(data, n, strict):
    blocked = np.eye(n, dtype=bool)
    for k, x in data.items():
        if strict and len(x) != SIZES[k]:
            raise ValueError(f"{k}: {len(x)} rows, expected {SIZES[k]} (Table 1)")
        if x.min() < 0 or x.max() >= n:
            raise ValueError(f"{k}: node IDs outside [0,{n})")
        i, j = x.T
        if len(np.unique(keys(x, n))) != len(x) or (i == j).any():
            raise ValueError(f"{k}: duplicate undirected pair or self-loop")
        if k in ("random", "matched", "cres"):
            # Different evaluation panels may legitimately share negatives.
            continue
        if blocked[i, j].any():
            raise ValueError(f"{k}: overlapping splits")
        blocked[i, j] = blocked[j, i] = True
    for k in ("cres", "random", "matched"):
        i, j = data[k].T
        if blocked[i, j].any():
            raise ValueError(f"{k}: evaluation negative overlaps a positive or CRES split")
        if k == "cres":
            blocked[i, j] = blocked[j, i] = True
    for k in PANELS:
        i, j = data[k].T
        blocked[i, j] = blocked[j, i] = True
    return blocked


# 2. Sample training negatives.
# Each known interaction contributes one count to each drug. This is why
# the sum of all degrees is twice the number of positive pairs.
def degree(x, n):
    return np.bincount(x.ravel(), minlength=n)


def sample(blocked, d, balanced, seed):
    """Algorithm 2 with randomized order and explicit handling of dense hubs."""
    rng = np.random.default_rng(seed)
    n, m = len(d), int(d.sum() // 2)
    used = blocked.copy()
    chunks, short = [], 0
    # B follows Algorithm 2 of Yılmaz et al. (2025). Randomising the order
    # changes which drugs get first choice of the available partners.
    if balanced:
        for i in rng.permutation(np.flatnonzero(d)):
            # A drug with degree 5 initiates 3 draws. Other drugs can also pick it,
            # so this quota only approximately matches its positive frequency.
            candidates = np.flatnonzero((~used[i]) & (d > 0))
            quota = (d[i] + 1) // 2
            size = min(quota, len(candidates))
            short += quota - size
            if not size:
                # If the remaining partners have degrees 10 and 30, their chances
                # on the first draw are 25% and 75%.
                continue
            p = d[candidates].astype(float)
            j = rng.choice(candidates, size, replace=False, p=p / p.sum())
            used[i, j] = used[j, i] = True
            chunks.append(i * n + j)
    selected = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)
    fill = max(0, m - len(selected))
    # For A this fills the entire sample uniformly. For B it only fills
    # a shortfall, using degree products as a fallback.
    if fill:
        valid = np.triu(~used, 1)
        if balanced:
            valid[d == 0, :] = False
            valid[:, d == 0] = False
        pool = np.flatnonzero(valid)
        if len(pool) < fill:
            raise ValueError("Too few eligible nonedges to produce a 1:1 training set")
        p = None
        if balanced:
            p = d[pool // n].astype(float) * d[pool % n]
            p /= p.sum()
        extra = rng.choice(pool, fill, replace=False, p=p)
        selected = np.concatenate((selected, extra))
    if len(selected) > m:
        selected = rng.choice(selected, m, replace=False)
    e = np.sort(np.column_stack(divmod(selected, n)), axis=1)
    if blocked[tuple(e.T)].any() or len(np.unique(keys(e, n))) != m:
        raise RuntimeError("Sampler integrity failure")
    return e, int(short), int(fill if balanced else 0)


def tv(p, q):
    return float(np.abs(p - q).sum() / 2)


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def demo():
    rng = np.random.default_rng(123)
    pairs = np.column_stack(np.triu_indices(100, 1))
    prob = np.exp(-pairs.sum(axis=1)/45)
    idx = rng.choice(len(pairs), 900, replace=False, p=prob/prob.sum())
    rest = rng.permutation(np.delete(pairs, idx, axis=0))
    return dict(train=pairs[idx[:600]], val=pairs[idx[600:700]], test=pairs[idx[700:]],
                cres_train=rest[:40], cres_val=rest[40:50], cres=rest[50:100],
                random=rest[100:300], matched=rest[300:350]), {}


# 3. Match pairs by the degrees of both drugs.
# Quantiles give roughly equal numbers of drugs per bin. Tied degrees
# can leave fewer occupied bins than requested.
def degree_bins(degrees, n_bins=20):
    """Quantile bins of log(1 + degree); keep tied degrees together."""
    if n_bins < 1:
        raise ValueError("n_bins must be positive.")
    logd = np.log1p(degrees)
    cuts = np.unique(np.quantile(logd, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return (np.searchsorted(cuts, logd, side="right"), cuts)


# A low–high pair and a high–low pair belong to the same group. Counting
# these combinations captures information lost by counting endpoints alone.
def strata(pairs, bins):
    """Encode the unordered pair of endpoint-degree bins."""
    b = np.sort(bins[pairs], axis=1)
    return b[:, 0] * (int(bins.max()) + 1) + b[:, 1]


def degree_features(pairs, degrees):
    """Symmetric log-degree features for logistic regression."""
    return np.sort(np.log1p(degrees[pairs]), axis=1)


ARMS = dict(A="uniform", B="yilmaz", C="bin_uniform", D="bin_product")


def generator(seed, stream):
    return np.random.default_rng([seed, stream])


def plan(train, blocked, d, bins, allow_partial, subset_seed):
    """Set a single training-positive subset BEFORE the four arms diverge."""
    n = len(d)
    width = int(bins.max()) + 1
    positive = strata(train, bins)
    # C and D share support. A degree-zero partner has zero product weight.
    valid = np.triu(~blocked, 1)
    valid[d == 0, :] = False
    valid[:, d == 0] = False
    pool = np.flatnonzero(valid).astype(np.int32)
    u, v = divmod(pool, n)
    a, b = bins[u], bins[v]
    label = (np.minimum(a,b)*width + np.maximum(a,b)).astype(np.int32)
    del u, v, a, b, valid
    ends = np.cumsum(np.bincount(label, minlength=width**2))
    pool = pool[np.argsort(label, kind="stable")]
    rng = generator(subset_seed, 1)
    keep = np.ones(len(train), dtype=bool)
    groups, coverage = [], []
    pos_order = np.argsort(positive, kind="stable")
    offset = 0
    # For example, 80 positives and 60 eligible negatives allow 60 matches.
    # With partial matching, all four arms retain the same 60 positives.
    for s, target in zip(*np.unique(positive, return_counts=True)):
        ids = pos_order[offset:offset+target]
        offset += target
        candidates = pool[ends[s-1] if s else 0:ends[s]]
        count = min(int(target), len(candidates))
        if count < target:
            keep[rng.choice(ids, int(target)-count, replace=False)] = False
        if count:
            groups.append((candidates, count))
        coverage.append(dict(bin_low=int(s//width), bin_high=int(s%width),
                             requested=int(target), available=len(candidates),
                             retained=count, dropped=int(target)-count))
    if not keep.all() and not allow_partial:
        raise ValueError(f"Insufficient within-bin negatives for {(~keep).sum()} positives. "
                         "Use --allow-partial to retain the same subset in ALL arms or reduce --n-bins.")
    if not keep.any():
        raise ValueError("No matched training pairs available. Reduce --n-bins.")
    return np.flatnonzero(keep), groups, coverage


def matched_draw(groups, d, weighted, seed):
    """Draw unique pairs per stratum. D uses successive probability-proportional draws."""
    rng = generator(seed, 4 if weighted else 3)
    selected = []
    for pool, count in groups:
        # If the quota requires every pair, weighting cannot change the selection.
        if count == len(pool):
            selected.append(pool)
            continue
        # C draws uniformly within each group. D uses the same quota
        # and gives each remaining pair a weight proportional to d_i × d_j.
        # Comparing C and D isolates this change in sampling probabilities.
        p = None
        if weighted:
            i, j = divmod(pool, len(d))
            p = d[i].astype(float) * d[j]
            p /= p.sum()
        selected.append(rng.choice(pool, count, replace=False, p=p))
    return np.column_stack(divmod(np.concatenate(selected), len(d))).astype(np.int64)


def draw(arm, seed, groups, blocked, d, count):
    short = fill = 0
    if arm in ("A", "B"):
        # Apply the original sampler on the original training graph.
        neg, short, fill = sample(blocked, d, arm == "B", seed)
        if len(neg) > count:
            neg = neg[generator(seed, 2).choice(len(neg), count, replace=False)]
    else:
        neg = matched_draw(groups, d, arm == "D", seed)
    if (len(neg) != count or blocked[tuple(neg.T)].any()
            or len(np.unique(keys(neg, len(d)))) != count):
        raise RuntimeError("Incorrect size, duplicate or forbidden negative")
    return neg, short, fill


# 4. Check what the sampler actually balanced.
# Endpoint TV compares individual drug frequencies. Degree KS compares
# their degree distributions. Joint bin TV checks the pair combinations.
# Even if joint bin TV is zero, exact degrees can still differ within bins.
def diagnose(pos, neg, d, bins):
    width = (int(bins.max())+1)**2
    def hist(e):
        return np.bincount(strata(e, bins), minlength=width)/len(e)
    def freq(e):
        return degree(e, len(d))/(2*len(e))
    dp, dn = d[pos], d[neg]
    pp, pn = dp.prod(axis=1), dn.prod(axis=1)
    return dict(endpoint_tv=tv(freq(pos), freq(neg)),
                degree_ks=ks_2samp(dp.ravel(), dn.ravel(), method="asymp").statistic,
                joint_bin_tv=tv(hist(pos), hist(neg)),
                product_ks=ks_2samp(pp, pn, method="asymp").statistic)


# Sorting makes the two degree features independent of drug order.
# log1p compresses large counts and is defined when a count is zero.
def features(e, d, cn):
    i, j = e.T
    return np.column_stack((np.sort(np.log1p(d[e]), axis=1), np.log1p(cn[i, j])))


def common_counts(train, n):
    # One shared undirected graph. No test edges or sampled negatives enter it.
    adj = np.zeros((n, n), dtype=np.float32)
    i, j = train.T
    # The dot product of two adjacency rows counts the drugs that interact
    # with both endpoints. High-degree drugs can share many neighbours by chance.
    adj[i,j] = adj[j,i] = 1
    return adj @ adj.T


# 5. Evaluate on each frozen panel.
# An AUROC of 0.3 is as far from chance as 0.7, but the ranking is reversed.
# Report AUROC alongside the absolute gap to preserve ranking direction.
def mass(e, w, n):
    i, j = e.T
    return (np.bincount(i, w, minlength=n) + np.bincount(j, w, minlength=n)) / 2


def weights(e, n, steps):
    """Symmetric Algorithm 1 update, alpha=1/2, positive or negative class."""
    i, j = e.T
    w = np.full(len(e), 1. / len(e))
    initial = mass(e, w, n)
    q = (initial > 0).astype(float)
    q /= q.sum()
    best, err, it = w.copy(), np.linalg.norm(initial - q), 0
    for t in range(steps):
        r = mass(e, w, n)
        # Both endpoints share the correction. Keep the weights with the lowest L2 error
        # because the graph may make a perfectly uniform solution impossible.
        factor = np.sqrt(q / np.maximum(r, 1e-150))
        w *= factor[i] * factor[j]
        w /= w.sum()
        loss = np.linalg.norm(mass(e, w, n) - q)
        if loss < err:
            best, err, it = w.copy(), loss, t + 1
        if loss < 1e-10:
            break
    after = mass(e, best, n)
    return best * len(e), dict(nodes=int((q > 0).sum()), iterations=it,
                               tv_before=tv(initial, q), tv_after=tv(after, q),
                               effective_pairs=float(1 / (best @ best)),
                               max_share=float(best.max()))

def fit_classifier(x, y, train_w=None):
    # One row is one training pair. A weight of two gives its log loss
    # twice the influence of a row with weight one. Keeping the total weight
    # fixed preserves the scale of the loss relative to the L2 penalty.
    if train_w is not None:
        if (train_w.shape != y.shape or not np.isfinite(train_w).all()
                or (train_w < 0).any()):
            raise ValueError("Invalid training weights")
        for label in (0, 1):
            mask = y == label
            if not np.isclose(train_w[mask].sum(), mask.sum()):
                raise ValueError("Each class must keep its original total weight")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        # Weighted identity fits can require more than 500 iterations.
        # Keep the same tolerance and stop the run if convergence still fails.
        clf = LogisticRegression(solver="lbfgs", C=1., max_iter=5000, tol=1e-7)
        return clf.fit(x, y, sample_weight=train_w)
def blend(w, strength):
    """Move each full training weight part of the way from one."""
    if not 0 <= strength <= 1:
        raise ValueError("Weight strength must be between zero and one")
    # Example: with lambda = .25, a weight of 5 becomes 2.
    # The full weights already average one within each class, so this
    # operation keeps the class totals and the scale of the loss unchanged.
    return (1 - strength) + strength * w

def joint_cells(edges, bins):
    lo, hi = np.sort(bins[edges], axis=1).T
    return [(i+1, j+1, np.flatnonzero((lo == i) & (hi == j)))
            for i in range(5) for j in range(i, 5)]


def joint_auc(y, scores, w):
    # Each positive beats all lower-scoring negatives and receives half
    # credit for ties. Group equal scores before counting these wins.
    order = np.argsort(scores, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    p = np.add.reduceat((w*y)[order], starts)
    n = np.add.reduceat((w*(1-y))[order], starts)
    total = p.sum()*n.sum()
    if total <= 0:
        return None, 0.
    return float(p @ (np.cumsum(n) - .5*n) / total), total


def joint_score(cells, labels, scores, weights_eval, details, summaries, **key):
    for mode, w in (("standard", np.ones(len(labels))), ("node_weighted", weights_eval)):
        values, masses = [], []
        covered_p = covered_n = 0
        for low, high, idx in cells:
            y = labels[idx]
            p = int(y.sum())
            n = len(y)-p
            auc, mass_pairs = None, 0.
            if p and n:
                auc, mass_pairs = joint_auc(y, scores[idx], w[idx])
            if auc is not None:
                values.append(auc)
                masses.append(mass_pairs)
                covered_p += p
                covered_n += n
            details.append(dict(**key, evaluation=mode, bin_low=low, bin_high=high,
                                positives=p, negatives=n, comparison_mass=mass_pairs,
                                auroc=auc, abs_gap=None if auc is None else abs(auc-.5)))
        # Weight each cell by its available positive-negative comparisons.
        # Taking the absolute gap first prevents opposite directions cancelling.
        row = dict(**key, evaluation=mode, eligible_bins=len(values),
                   positive_coverage=covered_p/labels.sum(),
                   negative_coverage=covered_n/(len(labels)-labels.sum()),
                   within_auc=None, mean_abs_gap=None, macro_auc=None, macro_abs_gap=None)
        if values:
            gaps = np.abs(np.array(values)-.5)
            row.update(within_auc=np.average(values, weights=masses),
                       mean_abs_gap=np.average(gaps, weights=masses),
                       macro_auc=np.mean(values), macro_abs_gap=np.mean(gaps))
        summaries.append(row)


