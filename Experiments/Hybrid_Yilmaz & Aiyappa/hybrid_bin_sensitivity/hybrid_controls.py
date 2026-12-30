# Capstone project | Degree bias in drug–drug interaction prediction

# Does changing the sampling strategy reduce the degree shortcut?
# All four samplers use the same test pairs.
# Start with run() for the experiment, then follow draw() for each sampler.

"""Four training samplers, three logistic models, two fixed heuristics, three frozen test panels."""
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


# Each row has two ones, one for each drug. The fitted score adds their
# coefficients and an intercept. This tests how much drug identity alone predicts.
def identity(e, n):
    return sparse.csr_matrix((np.ones(e.size), e.ravel(), np.arange(0, e.size+1, 2)),
                             shape=(len(e), n))



MODELS = ("degree", "degree_plus_cn", "identity")
FIXED = ("degree_product_log1p", "common_neighbors")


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


def panel_weights(out, panel, pos, neg, n, cache, diagnostics):
    # Balance each class separately. Scaling back to the original pair
    # count keeps the panel's prevalence unchanged, which matters for AP.
    parts, before, after = [], [], []
    for label, edges in zip(("positive", "negative"), (pos, neg)):
        key = digest(edges)
        if key not in cache:
            cache[key] = weights(edges, n, 100)
        w, info = cache[key]
        parts.append(w)
        before.append(mass(edges, np.ones(len(edges))/len(edges), n))
        after.append(mass(edges, w/w.sum(), n))
        diagnostics.append(dict(panel=panel, label=label, pairs=len(edges), sha256=key, **info))
    # Uniformity within each class can still leave different drugs represented
    # across the two classes. Check this separately for each panel.
    for row in diagnostics[-2:]:
        row.update(class_tv_before=tv(*before), class_tv_after=tv(*after))
    w = np.concatenate(parts)
    np.savez_compressed(out/(panel+"_evaluation.npz"), pairs=np.vstack((pos,neg)),
                        labels=np.repeat([1,0],[len(pos),len(neg)]), weights=w)
    return w


def compare_evaluations(out, ordinary, weighted, diagnostics, heading):
    # Compute each change on the same predictions before averaging over seeds.
    groups = {}
    for a,b in zip(ordinary, weighted, strict=True):
        keys = ("model","arm","panel","seed","positive_sha256","negative_sha256")
        if any(a[k]!=b[k] for k in keys):
            raise ValueError("Unpaired evaluations")
        groups.setdefault((a["model"],a["arm"],a["panel"]), []).append((a,b))
    rows = []
    lines = [heading, "", "## Standard vs node-weighted evaluation", "",
             "S = standard, W = weighted. Changes are W minus S. Positive gap reduction means closer to chance.",
             "A change here reflects evaluation weights alone. Compare AP within the same panel.",
             "A = uniform, B = Yılmaz, C = bin matching, D = hybrid. Matched = degree-matched, cres = CRESCENDDI.",
             "", "## Weight diagnostics", "",
             "ESS measures weight concentration. Class TV compares positive and negative drug frequencies.",
             "A lower within-class TV can coincide with a higher class TV if the classes cover different drugs.", "",
             "| Panel | Class | Pairs | ESS | Within TV S | Within TV W | Class TV S | Class TV W |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in diagnostics:
        lines.append("| {panel} | {label} | {pairs} | {effective_pairs:.1f} | {tv_before:.4f} | {tv_after:.4f} | {class_tv_before:.4f} | {class_tv_after:.4f} |".format(**r))
    for model in (*MODELS,*FIXED):
        lines.extend(["", "## "+LABELS[model], "",
                      "| Panel | Arm | AUROC S | AUROC W | Δ AUROC | Gap S | Gap W | Gap reduction | AP S | AP W | Δ AP |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for panel in PANELS:
            for arm in (ARMS if model in MODELS else ["fixed"]):
                pairs = groups[model,arm,panel]
                row = dict(model=model, panel=panel, arm=arm, runs=len(pairs))
                cells = [panel,arm]
                for k in ("auroc","gap","ap"):
                    s,w = np.array([(a[k],b[k]) for a,b in pairs]).T
                    diff = s-w if k=="gap" else w-s
                    stats(row,"standard_"+k,s)
                    stats(row,"weighted_"+k,w)
                    stats(row,"gap_reduction" if k=="gap" else "delta_"+k,diff)
                    cells.extend([f"{s.mean():.5f}",f"{w.mean():.5f}",f"{diff.mean():+.5f}"])
                rows.append(row)
                lines.append("| "+" | ".join(cells)+" |")
    write(out/"evaluation_comparison.csv",rows)
    (out/"evaluation_comparison.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def score_row(model, arm, seed, panel, scores, labels, manifest, w=None):
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid prediction vector")
    auc = roc_auc_score(labels, scores, sample_weight=w)
    return dict(model=model, arm=arm, sampler=ARMS.get(arm,"fixed"), seed=seed,
                panel=panel, auroc=auc, gap=abs(auc-.5),
                ap=average_precision_score(labels, scores, sample_weight=w), prevalence=np.average(labels,weights=w),
                **manifest["panels"][panel])


def stats(row, key, values):
    row[key] = np.mean(values)
    row[key+"_sd"] = np.std(values,ddof=1) if len(values)>1 else ""


# Each comparison pairs runs with the same seed and test panel. The SD
# reflects changes in training draws on these fixed test examples.
def summarize(out, metrics, audit, seeds, heading, mode="Ordinary"):
    lookup = {(r["model"], r["arm"], r["panel"], r["seed"]):r for r in metrics}
    summary, paired, gains = [], [], []
    lines = [heading, "", f"{mode} evaluation on frozen panels. SD describes variation across training draws. "
             "Compare AP only within a panel. For shortcut probes, a smaller mean |AUROC − 0.5| indicates weaker ranking in either direction.",
             "", "## Fixed heuristics", "", "Both use the full training graph and are scored once per panel.",
             "", "| Heuristic | Panel | AUROC | AP |", "|---|---|---:|---:|"]
    for r in metrics:
        if r["arm"]=="fixed":
            lines.append(f"| {r['model']} | {r['panel']} | {r['auroc']:.5f} | {r['ap']:.5f} |")
    for model in MODELS:
        lines += ["", "## "+model, "", "| Arm | Panel | AUROC | SD | Mean absolute gap | AP |",
                  "|---|---|---:|---:|---:|---:|"]
        for arm, name in ARMS.items():
            for panel in PANELS:
                rows = [lookup[model,arm,panel,s] for s in seeds]
                item = dict(model=model,arm=arm,sampler=name,panel=panel,runs=len(rows),
                            prevalence=rows[0]["prevalence"])
                for key in ("auroc","gap","ap"):
                    stats(item,key,[r[key] for r in rows])
                summary.append(item)
                sd = item["auroc_sd"]
                sd = f"{sd:.5f}" if sd != "" else "—"
                lines.append(f"| {arm} {name} | {panel} | {item['auroc']:.5f} | {sd} | {item['gap']:.5f} | {item['ap']:.5f} |")
        lines += ["", "Changes are second minus first. Positive gap reduction means closer to chance. "
                  "For degree_plus_cn, use AUROC and AP to judge predictive performance.", "",
                  "| Contrast | Panel | Δ AUROC | Gap reduction | Δ AP |","|---|---|---:|---:|---:|"]
        for first,second in itertools.combinations(ARMS,2):
            for panel in PANELS:
                item = dict(model=model,first=first,second=second,panel=panel,runs=len(seeds))
                for key in ("auroc","gap","ap"):
                    diff = np.array([lookup[model,second,panel,s][key]-lookup[model,first,panel,s][key] for s in seeds])
                    if key=="gap":
                        stats(item,"gap_reduction",-diff)
                    else:
                        stats(item,"delta_"+key,diff)
                paired.append(item)
                lines.append(f"| {first} → {second} | {panel} | {item['delta_auroc']:+.5f} | {item['gap_reduction']:+.5f} | {item['delta_ap']:+.5f} |")
    lines += ["", "## Increment from adding common neighbours to degree", "",
              "| Arm | Panel | Δ AUROC | Δ AP |","|---|---|---:|---:|"]
    for arm in ARMS:
        for panel in PANELS:
            item = dict(arm=arm,panel=panel,runs=len(seeds))
            for key in ("auroc","ap"):
                stats(item,"delta_"+key,[lookup["degree_plus_cn",arm,panel,s][key]-
                                         lookup["degree",arm,panel,s][key] for s in seeds])
            gains.append(item)
            lines.append(f"| {arm} | {panel} | {item['delta_auroc']:+.5f} | {item['delta_ap']:+.5f} |")
    lines += ["", "## Mean training mismatch before loss weighting", "",
              "| Arm | Drug frequency TV | Degree KS | Joint bin TV | Degree product KS |",
              "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        means = [np.mean([r[k] for r in audit if r['arm']==arm])
                 for k in ("endpoint_tv","degree_ks","joint_bin_tv","product_ks")]
        lines.append("| "+arm+" | "+" | ".join(f"{x:.5f}" for x in means)+" |")
    write(out/"summary.csv",summary)
    write(out/"comparison.csv",paired)
    write(out/"cn_increment.csv",gains)
    (out/"comparison.md").write_text(chr(10).join(lines)+chr(10),encoding="utf8")


# These published scores provide context. Partial matching can change the
# training population, so the most direct comparisons are between the four arms.
# Lise Lefebvre, Drug_Interaction_rapport_FINAL.pdf, Table 4 (published precision).
LISE = dict(random=0.8799, matched=0.3280, cres=0.3289)
LABELS = dict(degree="Degree-only logistic regression", degree_plus_cn="Degree + common neighbours",
              identity="Identity-only logistic regression", degree_product_log1p="Modified degree product",
              common_neighbors="Common neighbours", lise="Lise, Table 4 (degree only)")
ARM_NAMES = dict(A="Uniform", B="Yılmaz", C="Degree-bin matching", D="Hybrid")


def baseline_report(out, manifest, metrics):
    """Build from individual scores so fresh and report-only runs use the same calculations."""
    options = manifest["options"]
    seeds = options["seeds"]
    history = not (options["demo"] or options["custom"] or options.get("indices"))
    kind = "Synthetic demo" if options["demo"] else ("Standard frozen run" if history else "Custom run")
    expected = {(m,a,p,s) for m in MODELS for a in ARMS for p in PANELS for s in seeds}
    expected.update((m,"fixed",p,-1) for m in FIXED for p in PANELS)
    scores = {}
    for r in metrics:
        p = r["panel"]
        key = (r["model"],r["arm"],p,int(r["seed"]))
        if key in scores or key not in expected:
            raise ValueError(f"Unexpected or duplicate result: {key}")
        if any(str(r[k]) != str(v) for k,v in manifest["panels"][p].items()):
            raise ValueError(f"Panel metadata mismatch: {key}")
        auc = float(r["auroc"])
        if not 0 <= auc <= 1:
            raise ValueError(f"Invalid AUROC: {key}")
        scores[key] = auc
    if scores.keys() != expected:
        raise ValueError("Incomplete metrics for this run")
    n = manifest["retained"]
    total = manifest["inputs"]["train"]["rows"]
    lines = [f"# Baseline comparison — {kind}", "",
             f"Training positives retained across all four arms: {n:,}/{total:,} ({n/total:.2%}). "
             "Cells show AUROC, with sample SD across seeds where available.", ""]
    if history:
        lines += ["Lise Lefebvre, Drug_Interaction_rapport_FINAL.pdf, Table 4. "
                  "Historical values are rounded to four decimals and serve as context. "
                  "Training draws and evaluation subsets may differ.", ""]
    else:
        lines += ["Historical comparisons are omitted for synthetic, custom or subset runs.", ""]
    if n < total:
        lines += ["Partial matching reduced the training set for every arm. "
                  "The uniform arm is not a full-data replication.", ""]
    table, deltas = [], []
    refs = {m:{p:scores[m,"fixed",p,-1] for p in PANELS} for m in FIXED}
    if history:
        refs = {"lise":LISE, **refs}
    for model in MODELS:
        lines += ["## "+LABELS[model], "", "| Reference or training sampler | Random | Degree-matched | CRESCENDDI |",
                  "|---|---:|---:|---:|"]
        for name in [*refs,*ARMS]:
            fitted = name in ARMS
            title = name+" — "+ARM_NAMES[name] if fitted else LABELS[name]
            row = dict(section=model, label=title, arm=name if fitted else "",
                       predictor=model if fitted else name, runs=len(seeds) if fitted else ("" if name=="lise" else 1),
                       retained_fraction=n/total, dataset=kind)
            cells = []
            for panel in PANELS:
                vals = np.array([scores[model,name,panel,s] for s in seeds] if fitted else [refs[name][panel]])
                avg = float(vals.mean())
                sd = float(vals.std(ddof=1)) if len(vals)>1 else ""
                row[panel],row[panel+"_sd"] = avg,sd
                cells.append(f"{avg:.4f}"+(f" ± {sd:.4f}" if sd!="" else ""))
                if fitted:
                    for ref,baseline in refs.items():
                        base = baseline[panel]
                        deltas.append(dict(model=model,arm=name,panel=panel,reference=ref,
                                           mean_auroc=avg,reference_auroc=base,delta_auroc=avg-base,
                                           gap_reduction=abs(base-.5)-np.mean(np.abs(vals-.5))))
            table.append(row)
            lines.append("| "+title+" | "+" | ".join(cells)+" |")
        lines += [""]
    lines += ["Fixed controls repeat for readability. Each was evaluated once per panel. "
              "See baseline_deltas.csv for differences against each reference. "
              "A positive delta means higher AUROC. Positive gap reduction means closer to chance on average."]
    write(out/"baseline_comparison.csv",table)
    write(out/"baseline_deltas.csv",deltas)
    (out/"baseline_comparison.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("Baseline table:",out/"baseline_comparison.md")


def report_only(out):
    manifest = json.loads((out/"manifest.json").read_text())
    if manifest.get("status") != "complete" or manifest.get("evaluation") != "ordinary":
        raise ValueError("Expected a completed ordinary hybrid_controls run")
    with (out/"metrics.csv").open(newline="") as f:
        baseline_report(out,manifest,list(csv.DictReader(f)))


# 6. Build the graph once, then vary the negative draws.
# The three evaluation panels use random, degree-matched and CRESCENDDI
# negatives. The matched test panel is separate from the training bins in C and D.
def training_diagnostics(pos, neg, wp, wn, d, bins):
    """Check the distribution the loss actually sees after reweighting."""
    # C and D match counts by construction. After multiplying by weights,
    # two bins with equal counts can have very different total weights.
    def distribution(edges, w):
        w = w / w.sum()
        endpoint = mass(edges, w, len(d))
        degree_mass = np.bincount(d, weights=endpoint)
        joint = np.bincount(strata(edges, bins), weights=w,
                            minlength=(int(bins.max())+1)**2)
        return endpoint, degree_mass, joint

    pe, pd, pj = distribution(pos, wp)
    ne, nd, nj = distribution(neg, wn)
    # Group tied degree products before comparing cumulative probabilities.
    values = np.concatenate([d[pos].prod(axis=1), d[neg].prod(axis=1)])
    _, index = np.unique(values, return_inverse=True)
    diff = np.concatenate([wp/wp.sum(), -wn/wn.sum()])
    product_diff = np.bincount(index.ravel(), weights=diff)
    return dict(endpoint_tv=tv(pe, ne), joint_bin_tv=tv(pj, nj),
                degree_ks=np.abs(np.cumsum(pd-nd)).max(),
                product_ks=np.abs(np.cumsum(product_diff)).max(),
                shared_nodes=int(np.sum((pe>0) & (ne>0))))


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


def training_report(out, results, seeds, heading):
    # Compare the two training losses using the same seed and evaluation weights.
    # This isolates the effect of training weights on AUROC.
    rows, all_scores = [], []
    lines = [heading, "", "## Effect of changing the training loss", "",
             "1 and 2 use ordinary training. 3 and 4 use node-weighted training.",
             "1 and 3 use standard evaluation. 2 and 4 use weighted evaluation.",
             "A = uniform, B = Yılmaz, C = bin matching, D = hybrid.",
             "Read each arrow as a paired comparison across the same seeds.",
             "A positive gap reduction means closer to chance. Use this for the degree and identity probes.",
             "For degree plus common neighbours, compare AUROC and AP. SD measures training variation only."]
    lookup = {}
    for i, scores in enumerate(results, 1):
        for r in scores:
            if r["arm"] == "fixed":
                continue  # A fixed rule has no training loss.
            lookup[i,r["model"],r["arm"],r["panel"],r["seed"]] = r
            all_scores.append({**r, "configuration":r["arm"]+str(i),
                               "training":"standard" if i<3 else "node_weighted",
                               "evaluation":"standard" if i%2 else "node_weighted"})
    for model in MODELS:
        lines += ["", "## "+LABELS[model], "",
                  "| Panel | Comparison | AUROC before | AUROC after | Δ AUROC | SD of Δ | Gap reduction | Δ AP |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for panel, arm, first in itertools.product(PANELS, ARMS, (1,2)):
            row = dict(model=model, panel=panel, arm=arm, first=arm+str(first),
                       second=arm+str(first+2), runs=len(seeds),
                       evaluation="standard" if first==1 else "node_weighted")
            for key in ("auroc","ap","gap"):
                a,b = np.array([[lookup[i,model,arm,panel,s][key] for s in seeds]
                                for i in (first, first+2)])
                stats(row, "standard_train_"+key, a)
                stats(row, "weighted_train_"+key, b)
                stats(row, "gap_reduction" if key=="gap" else "delta_"+key,
                      a-b if key=="gap" else b-a)
            rows.append(row)
            sd = "—" if len(seeds)==1 else f"{row['delta_auroc_sd']:.5f}"
            lines.append(f"| {panel} | {row['first']} → {row['second']} | "
                         f"{row['standard_train_auroc']:.5f} | {row['weighted_train_auroc']:.5f} | "
                         f"{row['delta_auroc']:+.5f} | {sd} | {row['gap_reduction']:+.5f} | {row['delta_ap']:+.5f} |")
    write(out/"all_configurations.csv", all_scores)
    write(out/"training_comparison.csv", rows)
    (out/"training_comparison.md").write_text("\n".join(lines)+"\n",encoding="utf8")


# The earlier grid started at zero and jumped to 0.25. By that point,
# the degree-only ranking in arm D had already changed.
# Smaller steps near zero help locate the change and show how much
# effective sample size remains. The original settings provide a check
# that the earlier results can still be reproduced.
STRENGTHS = (0., .01, .025, .05, .10, .15, .20, .25, .50, .75, 1.)


def blend(w, strength):
    """Move each full training weight part of the way from one."""
    if not 0 <= strength <= 1:
        raise ValueError("Weight strength must be between zero and one")
    # Example: with lambda = .25, a weight of 5 becomes 2.
    # The full weights already average one within each class, so this
    # operation keeps the class totals and the scale of the loss unchanged.
    return (1 - strength) + strength * w


def weight_summary(w):
    # If a few pairs dominate the loss, ESS can be much smaller than len(w).
    return float(w.sum()**2 / (w @ w))


def curve_report(out, name, raw, heading):
    # Subtract the baseline for the same seed before computing the SD.
    # This keeps variation in the negative draw out of the comparison
    # as far as possible. The test pairs are fixed across all five seeds.
    groups = {}
    for row in raw:
        key = (row["model"],row["panel"],row["evaluation"],row["arm"])
        groups.setdefault(key, {}).setdefault(row["strength"], {})[row["seed"]] = row
    table = []
    lines = [heading, "", "Each row is a mean across training draws. Changes use λ = 0 as the baseline.",
             "Positive gap reduction means the ranking moved closer to chance. A high AUROC shows that the features can rank these pairs. It cannot establish the biological reason.",
             "A = uniform, B = Yılmaz, C = bin matching, D = hybrid. AP depends on class prevalence."]
    previous = None
    for (model,panel,mode,arm), values in sorted(groups.items()):
        if previous != (model,panel,mode):
            previous = (model,panel,mode)
            lines += ["", f"## {LABELS[model]} · {panel} · {mode}", "",
                      "| Arm | λ | AUROC | Δ AUROC | Mean absolute gap | Gap reduction | AP |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
        seeds = sorted(values[0])
        for strength in sorted(values):
            r = dict(model=model,panel=panel,evaluation=mode,arm=arm,
                     strength=strength,runs=len(seeds))
            for metric in ("auroc","gap","ap"):
                scores = np.array([values[strength][s][metric] for s in seeds])
                stats(r, metric, scores)
                for ref in (0,1,.25):
                    baseline = np.array([values[ref][s][metric] for s in seeds])
                    change = scores-baseline
                    key = "gap_reduction" if metric=="gap" else "delta_"+metric
                    stats(r, key+"_vs_"+str(ref).replace(".","_"), -change if metric=="gap" else change)
            table.append(r)
            lines.append("| {arm} | {strength:.3f} | {auroc:.5f} | {delta_auroc_vs_0:+.5f} | {gap:.5f} | {gap_reduction_vs_0:+.5f} | {ap:.5f} |".format(**r))
    write(out/(name+".csv"),table)
    (out/(name+".md")).write_text("\n".join(lines)+"\n", encoding="utf8")


def weak_report(out, scores, checks, coefficients, heading):
    # Compare degree coefficients alongside the scores. Even a small change
    # in the sign of one coefficient can change the ranking of many pairs.
    # Check whether the identity gap falls while the degree gap rises.
    rows = []
    lines = [heading, "", "## Training weights and shortcut probes", "",
             "Standard test evaluation, averaged over seeds.",
             "ESS is the effective sample size as a share of each training class. TV compares the weighted joint degree bins.",
             "The coefficients refer to the smaller and larger log degrees in the degree-only model.",
             "For shortcut probes compare distance from 0.5 in either direction. The CSV averages that distance across seeds."]
    for arm in ARMS:
        for panel in PANELS:
            lines += ["", f"### {arm} · {ARMS[arm]} · {panel}", "",
                      "| λ | ESS + | ESS − | Joint TV | β low | β high | Degree AUROC | Identity AUROC | Degree + CN AUROC |",
                      "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for strength in sorted({r["strength"] for r in checks}):
                def matching(data):
                    return [r for r in data if r["arm"]==arm and r["strength"]==strength]
                row = dict(arm=arm,panel=panel,strength=strength)
                for key in ("positive_share","negative_share","joint_bin_tv","degree_ks","endpoint_tv"):
                    stats(row,key,[r[key] for r in matching(checks)])
                for key in ("coef_low","coef_high"):
                    stats(row,key,[r[key] for r in matching(coefficients) if r["model"]=="degree"])
                for model in MODELS:
                    subset = [r for r in matching(scores) if r["model"]==model
                              and r["panel"]==panel and r["evaluation"]=="standard"]
                    for metric in ("auroc","gap"):
                        stats(row,model+"_"+metric,[r[metric] for r in subset])
                rows.append(row)
                lines.append(("| {strength:.3f} | {positive_share:.1%} | {negative_share:.1%} | {joint_bin_tv:.5f} | "
                              "{coef_low:+.5f} | {coef_high:+.5f} | {degree_auroc:.5f} | {identity_auroc:.5f} | "
                              "{degree_plus_cn_auroc:.5f} |").format(**row))
    write(out/"lambda_overview.csv",rows)
    (out/"lambda_overview.md").write_text("\n".join(lines)+"\n",encoding="utf8")


# Evaluation uses five bins independently of the training sampler.
# Sorting the endpoints puts (2, 4) and (4, 2) in the same cell.
# The first batch starts with the fixed heuristics. Later batches start
# with fitted models, whose dictionaries put the panel first. Every batch
# must follow the same header when rows are appended to a single CSV.
JOINT_COLUMNS = ("model", "arm", "seed", "strength", "panel", "evaluation",
                 "bin_low", "bin_high", "positives", "negatives",
                 "comparison_mass", "auroc", "abs_gap")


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


def joint_report(out, rows):
    grouped = {}
    fields = ("panel", "evaluation", "model", "arm", "strength")
    for row in rows:
        grouped.setdefault(tuple(row[k] for k in fields), []).append(row)
    report = []
    for key, runs in sorted(grouped.items()):
        result = dict(zip(fields, key), runs=len(runs))
        for k in ("eligible_bins", "positive_coverage", "negative_coverage"):
            result[k] = runs[0][k]
        for k in ("within_auc", "mean_abs_gap", "macro_auc", "macro_abs_gap"):
            if runs[0][k] is None:
                result[k] = result[k+"_sd"] = ""
            else:
                stats(result, k, [r[k] for r in runs])
        report.append(result)
    write(out/"joint5_comparison.csv", report)


# Coverage depends on the frozen panel and its weights, so calculate it
# once per panel. The same observations are used for all training arms.
def mean_distance(x, y, wx, wy):
    """Mean absolute difference across all positive-negative comparisons."""
    # A full matrix would require billions of entries on the random panel.
    # Split the negatives at each positive and use cumulative sums instead.
    order = np.argsort(y)
    y, wy = y[order], wy[order]
    left = np.searchsorted(y, x)
    total = np.r_[0., np.cumsum(wy)]
    moment = np.r_[0., np.cumsum(wy*y)]
    distances = x * (2*total[left]-total[-1]) + moment[-1]-2*moment[left]
    return max(0., float(np.average(distances, weights=wx)/total[-1]))


def coverage_report(out, panels, cells, d):
    overview, profiles, bins_report = [], [], []
    for panel, (edges, y, weights_eval) in panels.items():
        deg = np.sort(d[edges], axis=1)
        for mode, w in (("standard", np.ones(len(y))), ("node_weighted", weights_eval)):
            key = dict(panel=panel, evaluation=mode)
            records = []
            for lo, hi, idx in cells[panel]:
                pos, neg = idx[y[idx]==1], idx[y[idx]==0]
                mass_pair = w[pos].sum()*w[neg].sum()
                gaps = [None, None]
                if mass_pair > 0:
                    gaps = [mean_distance(deg[pos,k], deg[neg,k], w[pos], w[neg])
                            for k in (0,1)]
                # Every positive is compared to every negative in its cell.
                # There is no nearest-neighbour assignment or repeated sampling.
                row = dict(**key, bin_low=lo, bin_high=hi, positives=len(pos),
                           negatives=len(neg), comparisons=len(pos)*len(neg),
                           comparison_mass=mass_pair, low_abs_diff=gaps[0],
                           high_abs_diff=gaps[1], eligible=mass_pair>0,
                           eligible20=mass_pair>0 and min(len(pos),len(neg))>=20)
                bins_report.append(row)
                records.append((idx,row))
            for minimum in (1,20):
                flag = "eligible" if minimum==1 else "eligible20"
                keep = np.zeros(len(y), dtype=bool)
                valid = []
                for idx, row in records:
                    if row[flag]:
                        keep[idx] = True
                        valid.append(row)
                masses = [r["comparison_mass"] for r in valid]
                count = sum(r["comparisons"] for r in valid)
                avg = lambda field: np.average([r[field] for r in valid], weights=masses) if valid else None
                summary = dict(**key, min_per_class=minimum, eligible_bins=len(valid),
                               comparisons=count, comparison_mass_share=sum(masses) /
                               (w[y==1].sum()*w[y==0].sum()),
                               low_abs_diff=avg("low_abs_diff"), high_abs_diff=avg("high_abs_diff"))
                for label, mask in (("positive", y==1), ("negative", y==0),
                                    ("all", np.ones(len(y),dtype=bool))):
                    retained = mask & keep
                    drugs = np.unique(edges[mask]).size
                    kept = np.unique(edges[retained]).size
                    summary.update({label+"_total":mask.sum(), label+"_retained":retained.sum(),
                                    label+"_excluded":mask.sum()-retained.sum(),
                                    label+"_coverage":retained.sum()/mask.sum(),
                                    label+"_weight_coverage":w[retained].sum()/w[mask].sum(),
                                    label+"_drugs":drugs, label+"_drugs_retained":kept,
                                    label+"_drug_coverage":kept/drugs})
                    for part, subset in (("retained",retained), ("excluded",mask & ~keep)):
                        a = w[subset]
                        profile = dict(**key, min_per_class=minimum, label=label, subset=part,
                                       pairs=len(a), drugs=np.unique(edges[subset]).size,
                                       ess=a.sum()**2/(a@a) if len(a) and a@a>0 else 0.)
                        for j, endpoint in enumerate(("low","high")):
                            x = deg[subset,j]
                            profile[endpoint+"_mean"] = x.mean() if len(x) else None
                            profile[endpoint+"_median"] = np.median(x) if len(x) else None
                        profiles.append(profile)
                # A positive contributes once per negative in the same cell.
                summary["comparisons_per_retained_positive"] = count/summary["positive_retained"] if valid else None
                overview.append(summary)
    write(out/"joint5_coverage.csv", overview)
    write(out/"joint5_profiles.csv", profiles)
    write(out/"joint5_support.csv", bins_report)


# Reuse the existing cell scores to check how sensitive the results are
# to removing bins with fewer than 20 observations in either class.
def sensitivity(out, rows):
    from scipy.stats import t
    from collections import defaultdict
    from statistics import mean, stdev
    by_run = defaultdict(list)
    fields = ("panel", "evaluation", "model", "arm", "strength")
    with (out/"joint5_bins.csv").open() as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in fields)
            if r["panel"] not in (*PANELS, "cres_val") or r["arm"] not in (*ARMS, "fixed"):
                raise ValueError("Unexpected joint-bin columns. Check the CSV header and row order.")
            if r["auroc"] and min(int(r["positives"]),int(r["negatives"]))>=20:
                by_run[key,r["seed"]].append((float(r["auroc"]),float(r["comparison_mass"])))
    groups = defaultdict(list)
    for row in rows:
        key = tuple(str(row[k]) for k in fields)
        data = by_run[key,str(row["seed"])]
        strict = dict(eligible_bins=len(data), within_auc=None, mean_abs_gap=None,
                      macro_auc=None, macro_abs_gap=None)
        if data:
            a, m = np.array(data).T
            gaps = abs(a-.5)
            strict.update(within_auc=np.average(a,weights=m),mean_abs_gap=np.average(gaps,weights=m),
                          macro_auc=a.mean(),macro_abs_gap=gaps.mean())
        groups[key,1].append(row)
        groups[key,20].append(strict)
    report = []
    for (key, minimum), runs in groups.items():
        result = dict(zip(fields,key), min_per_class=minimum, runs=len(runs),
                      eligible_bins=runs[0]["eligible_bins"])
        for metric in ("within_auc","mean_abs_gap","macro_auc","macro_abs_gap"):
            values = [float(r[metric]) for r in runs if r[metric] is not None]
            centre = mean(values) if values else None
            # The same test examples occur in every seed. The interval only
            # describes training randomness conditional on this fixed panel.
            margin = (t.ppf(.975,len(values)-1)*stdev(values)/np.sqrt(len(values))
                      if len(values)>1 else None)
            result[metric] = centre
            result[metric+"_seed_ci_low"] = centre-margin if margin is not None else None
            result[metric+"_seed_ci_high"] = centre+margin if margin is not None else None
        report.append(result)
    write(out/"joint5_sensitivity.csv",report)


def run(a, shared_ids=None, levels=STRENGTHS):
    data, paths = demo() if a.demo else load_data(a)
    n = 100 if a.demo else a.nodes
    blocked = validate(data, n, not (a.demo or a.custom))
    out = a.out
    if out.exists():
        raise FileExistsError(f"Choose a new output folder. Already exists: {out}")
    train = data["train"]
    d = degree(train, n)
    # All original training edges contribute to graph features, even if only
    # a subset can be used as labelled examples for fitting.
    bins, cuts = degree_bins(d, a.n_bins)
    # Keep all graph edges for features. Only the labelled fitting rows change.
    pool = train if shared_ids is None else train[shared_ids]
    ids, groups, coverage = plan(pool, blocked, d, bins,
                                 a.allow_partial and shared_ids is None, a.subset_seed)
    if shared_ids is not None:
        ids = shared_ids[ids]
    reference, ref_cuts = degree_bins(d, 50)
    def reference_mass(edges, weights):
        return np.bincount(strata(edges, reference), weights=weights,
                           minlength=2500) / len(edges)
    pos = train[ids]
    m = len(pos)
    ref_pos = reference_mass(pos, None)
    label = "SYNTHETIC DEMO" if a.demo else ("Custom dataset" if a.custom else "Frozen r5")
    heading = (f"# {label} — four training samplers\n\n"
               f"Shared training positives per arm: {m:,}/{len(train):,} ({m/len(train):.2%}). "
               f"Each arm uses {m:,} negatives. Degrees use the full positive training graph.")
    if m < len(train):
        heading += " Partial matching. A and B were uniformly subsampled after generation."
    print(heading, flush=True)
    cn = common_counts(train,n)
    panels, panel_positives = {}, {}
    manifest = dict(options=vars(a), arms=ARMS, models=MODELS, fixed=FIXED, evaluation="ordinary", additional_evaluation=dict(directory="weighted", method="node_weighted", steps=100, alpha=0.5, separate_classes=True), inputs={k:dict(path=paths.get(k),rows=len(e),
                    sha256=digest(e)) for k,e in data.items()}, panels={},
                    retained=m, retained_fraction=m/len(train), positive_sha256=digest(pos),
                    log_degree_cuts=cuts.tolist(), occupied_bins=len(np.unique(bins)),
                    versions=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                                  sklearn=sklearn.__version__),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for panel in PANELS:
        test = data["test"]
        if a.indices:
            idx = np.load(a.indices/(panel+".npy"), allow_pickle=False)
            if (idx.ndim != 1 or idx.dtype.kind not in "iu" or not len(idx)
                    or idx.min()<0 or idx.max()>=len(test) or len(np.unique(idx))!=len(idx)):
                raise ValueError(f"Invalid positive indices for {panel}")
            test = test[idx]
        neg = data[panel]
        panel_positives[panel] = test
        pairs = np.vstack((test,neg))
        panels[panel] = (features(pairs,d,cn),identity(pairs,n),
                         np.repeat([1,0],[len(test),len(neg)]))
        manifest["panels"][panel] = dict(positive_sha256=digest(test), negative_sha256=digest(neg),
                                          positives=len(test), negatives=len(neg))
    out.mkdir(parents=True, exist_ok=False)
    write(out/"coverage.csv", coverage)
    np.save(out/"retained_train_indices.npy", ids)
    # Report degree composition of omitted examples separately from retained ones.
    keep = np.zeros(len(train), dtype=bool)
    keep[ids] = True
    profiles = []
    for subset, edges in (("retained", pos), ("excluded", train[~keep])):
        deg = np.sort(d[edges], axis=1)
        profiles.append(dict(subset=subset, pairs=len(edges), drugs=np.unique(edges).size,
            lower_mean=deg[:,0].mean() if len(edges) else None,
            higher_mean=deg[:,1].mean() if len(edges) else None))
    write(out/"training_profiles.csv", profiles)
    def status(state):
        manifest["status"] = state
        (out/"manifest.json").write_text(json.dumps(manifest, default=str, indent=2))
    manifest["training"] = dict(losses=["standard","node_weighted"], steps=100,
                                separate_classes=True, weighted_directory="weighted_training",
                                mean_weight_per_class=1, alpha=0.5)
    manifest["strengths"] = levels
    manifest["reference_cuts"] = ref_cuts.tolist()
    manifest["retention_design"] = "variable" if shared_ids is None else "fixed"
    manifest["validation"] = dict(positive="val", negative="cres_val", selection="none")
    eval_bins, thresholds = degree_bins(d, 5)
    manifest["joint5"] = dict(requested_bins=5, occupied_bins=len(np.unique(eval_bins)),
                                log_degree_cuts=thresholds.tolist(), numbering="1-based")
    cells, details, summaries = {}, [], []
    for panel in PANELS:
        cells[panel] = joint_cells(np.vstack((panel_positives[panel], data[panel])), eval_bins)
    status("incomplete")
    weighted_out = out/"weighted"
    weighted_out.mkdir()
    diagnostics, cache, eval_weights, weighted_metrics = [], {}, {}, []
    for panel in PANELS:
        neg = data[panel]
        pos_test = panel_positives[panel]
        eval_weights[panel] = panel_weights(out,panel,pos_test,neg,n,cache,diagnostics)
    write(out/"weights.csv",diagnostics)

    def evaluate(model,arm,seed,panel,scores,labels,standard,weighted):
        args = (model,arm,seed,panel,scores,labels,manifest)
        standard.append(score_row(*args))
        weighted.append(dict(evaluation="node_weighted", **score_row(*args, w=eval_weights[panel])))

    xp = features(pos,d,cn)
    y = np.repeat([1,0],m)
    metrics, audit, fits = [], [], []
    # Both heuristics depend only on the graph. Score each once per panel.
    # The first ranks by (1+d_i)(1+d_j), which can differ from raw d_i × d_j.
    # The second preserves the ranking by the number of shared neighbours.
    for panel,(xf,_,yt) in panels.items():
        for name,scores in zip(FIXED,(xf[:,:2].sum(axis=1),xf[:,2])):
            joint_score(cells[panel], yt, scores, eval_weights[panel], details, summaries,
                        model=name, arm="fixed", seed=-1, strength="", panel=panel)
            evaluate(name,"fixed",-1,panel,scores,yt,metrics,weighted_metrics)
    # Calculate the positive weights only once because every arm uses
    # the same retained positives. Each new negative sample needs its own weights.
    wp, pos_info = weights(pos, n, 100)
    train_audit, balance, by_degree = [], [], []
    extra = out/"weighted_training"
    (extra/"weighted").mkdir(parents=True)
    extra_metrics, extra_eval, extra_fits = metrics.copy(), weighted_metrics.copy(), []
    runs = [(out, metrics, weighted_metrics, fits),
            (extra, extra_metrics, extra_eval, extra_fits)]
    # Keep the original output folders for the two endpoints.
    # All the extra fits share the very same training examples.
    for strength in levels[1:-1]:
        folder = out/f"lambda_{strength:.3f}"
        (folder/"weighted").mkdir(parents=True)
        runs.append((folder,metrics.copy(),weighted_metrics.copy(),[]))
    strengths = (0.,1.,*levels[1:-1])
    sweep, validation, checks, subgroups, coefficients = [], [], [], [], []

    # The frozen CRESCENDDI validation negatives provide a separate check
    # of the weighting curve before examining the three test populations.
    vp, vn = data["val"], data["cres_val"]
    ve = np.vstack((vp,vn))
    vy = np.repeat([1,0],[len(vp),len(vn)])
    cells["cres_val"] = joint_cells(ve, eval_bins)
    vf, vi = features(ve,d,cn), identity(ve,n)
    vw = np.concatenate([weights(e,n,100)[0] for e in (vp,vn)])

    support = {k:(np.vstack((panel_positives[k],data[k])), panels[k][2], eval_weights[k])
               for k in PANELS}
    support["cres_val"] = (ve, vy, vw)
    manifest["joint5"]["coverage_min_per_class"] = [1,20]
    coverage_report(out, support, cells, d)
    del support
    # Group pairs by the less connected drug to check which groups benefit.
    # Thresholds use training graph degrees only. Ties stay together.
    cuts_group = np.quantile(d, [1/3,2/3])
    manifest["degree_group_cuts"] = cuts_group.tolist()
    masks = {}
    for panel in PANELS:
        edges = np.vstack((panel_positives[panel],data[panel]))
        group = np.searchsorted(cuts_group, d[edges].min(axis=1), side="left")
        masks[panel] = [group==i for i in range(3)]
    ref_pos_full = reference_mass(pos, wp)
    for seed in a.seeds:
        for arm, name in ARMS.items():
            print(f"Seed {seed}  {arm}  {name}", flush=True)
            neg, short, fill = draw(arm, seed, groups, blocked, d, m)
            info = diagnose(pos, neg, d, bins)
            if arm in ("C","D") and info["joint_bin_tv"] != 0:
                raise RuntimeError("Bin quotas were violated")
            if a.save_negatives:
                np.save(out/f"{arm}_seed{seed}.npy",neg)
            x = np.vstack((xp, features(neg,d,cn)))
            audit.append(dict(arm=arm,sampler=name,seed=seed,pairs_per_class=m,
                              positive_sha256=manifest["positive_sha256"],negative_sha256=digest(neg),
                              quota_shortfall=short,topup=fill,**info))

            # Apply the same balancing procedure to the training
            # loss. Test weights never enter fit_classifier().
            wn, neg_info = weights(neg, n, 100)
            train_w = np.concatenate((wp,wn))  # positives first, just like x and y
            for label, w, class_info in (("positive",wp,pos_info), ("negative",wn,neg_info)):
                train_audit.append(dict(arm=arm, seed=seed, label=label, pairs=m,
                                        ess_fraction=class_info["effective_pairs"]/m,
                                        weight_sha256=hashlib.sha256(w.astype("<f8").tobytes()).hexdigest(), **class_info))
            ref_neg = reference_mass(neg, None)
            ref_neg_full = reference_mass(neg, wn)
            after = training_diagnostics(pos, neg, wp, wn, d, bins)
            balance.append(dict(arm=arm,seed=seed,shared_nodes=after["shared_nodes"],
                                **{"before_"+k:v for k,v in info.items()},
                                **{"after_"+k:after[k] for k in info}))
            # Recalculate balance using the actual weights in the loss.
            # Matching counts does not guarantee matching weighted mass.
            for strength in levels:
                p, q = blend(wp,strength), blend(wn,strength)
                diag = after if strength==1 else training_diagnostics(pos,neg,p,q,d,bins)
                checks.append(dict(arm=arm,seed=seed,strength=strength,
                    reference_tv=tv((1-strength)*ref_pos+strength*ref_pos_full,
                                    (1-strength)*ref_neg+strength*ref_neg_full),
                    positive_ess=weight_summary(p),negative_ess=weight_summary(q),
                    positive_share=weight_summary(p)/m,negative_share=weight_summary(q)/m,
                    positive_max=p.max(),negative_max=q.max(),**diag))
            for model in MODELS:
                print("  Fitting",len(levels),"strengths for", model, flush=True)
                cols = 2 if model=="degree" else 3
                xt = identity(np.vstack((pos,neg)),n) if model=="identity" else x[:,:cols]
                for j, (_, standard, weighted, fit_rows) in enumerate(runs):
                    strength = strengths[j]
                    # At zero, use the original unweighted v2 fit.
                    w = blend(train_w,strength) if strength else None
                    clf = fit_classifier(xt, y, w)
                    coeff = clf.coef_[0]
                    fit_rows.append(dict(model=model,arm=arm,seed=seed,iterations=clf.n_iter_[0],
                                         intercept=clf.intercept_[0],coef_l2=np.linalg.norm(coeff),
                                         coef_low=coeff[0] if model!="identity" else "",
                                         coef_high=coeff[1] if model!="identity" else "",
                                         coef_cn=coeff[2] if model=="degree_plus_cn" else ""))
                    coefficients.append(dict(strength=strength, **fit_rows[-1]))
                    vs = clf.decision_function(vi if model=="identity" else vf[:,:cols])
                    config = dict(model=model, arm=arm, seed=seed, strength=strength)
                    joint_score(cells["cres_val"], vy, vs, vw, details, summaries,
                                panel="cres_val", **config)
                    for mode, val_w in (("standard",None),("node_weighted",vw)):
                        auc = roc_auc_score(vy,vs,sample_weight=val_w)
                        validation.append(dict(model=model,arm=arm,seed=seed,strength=strength,
                            panel="cres_val",evaluation=mode,auroc=auc,gap=abs(auc-.5),
                            ap=average_precision_score(vy,vs,sample_weight=val_w)))
                    for panel,(xf,xi,yt) in panels.items():
                        xe = xi if model=="identity" else xf[:,:cols]
                        scores = clf.decision_function(xe)
                        joint_score(cells[panel], yt, scores, eval_weights[panel],
                                    details, summaries, panel=panel, **config)
                        evaluate(model,arm,seed,panel,scores,yt,standard,weighted)
                        sweep.append(dict(strength=strength,evaluation="standard",**standard[-1]))
                        sweep.append(dict(strength=strength,**weighted[-1]))
                        for label, mask in zip(("low","middle","high"),masks[panel]):
                            sub = yt[mask]
                            # AUROC is undefined if only one class is present.
                            valid = 0 < sub.sum() < len(sub)
                            group_score = dict(model=model,arm=arm,seed=seed,panel=panel,
                                group=label,positives=sub.sum(),negatives=len(sub)-sub.sum(),
                                auroc=roc_auc_score(sub,scores[mask]) if valid else "")
                            subgroups.append(dict(strength=strength,**group_score))
                            if j < 2:
                                by_degree.append(dict(model=model,arm=arm,seed=seed,panel=panel,
                                    configuration=arm+str(1+2*j),group=label,positives=sub.sum(),
                                    negatives=len(sub)-sub.sum(),auroc=group_score["auroc"]))
                del xt
            write(out/"sampling.csv",audit)
            write(out/"training_weights.csv",train_audit)
            write(out/"training_balance.csv",balance)
            for folder, standard, weighted, fit_rows in runs:
                write(folder/"fits.csv",fit_rows)
                write(folder/"metrics.csv",standard)
                write(folder/"weighted"/"metrics.csv",weighted)
            write(out/"lambda_metrics.csv",sweep)
            write(out/"lambda_validation_metrics.csv",validation)
            write(out/"lambda_fits.csv",coefficients)
            write(out/"lambda_balance.csv",checks)
            write(out/"lambda_degree_groups.csv",subgroups)
            # Save each completed arm before moving on to the next one.
            with (out/"joint5_bins.csv").open("a", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=JOINT_COLUMNS)
                if stream.tell() == 0:
                    writer.writeheader()
                writer.writerows(details)
            details.clear()
            write(out/"joint5_runs.csv", summaries)
    joint_report(out, summaries)
    sensitivity(out, summaries)
    weak_report(out,sweep,checks,coefficients,heading)
    curve_report(out,"lambda_validation",validation,heading+"\n\n## CRESCENDDI validation")
    curve_report(out,"lambda_comparison",sweep,heading+"\n\n## Frozen test panels")
    write(out/"degree_groups.csv",by_degree)
    for strength,(folder,standard,weighted,_) in zip(strengths,runs):
        title = heading + ("\n\nNode-weighted training loss." if folder==extra else "")
        if 0 < strength < 1:
            title += f"\n\nTraining weight strength λ = {strength:.3f}."
        for dest, scores, mode in [(folder,standard,"Ordinary"),(folder/"weighted",weighted,"Node-weighted")]:
            write(dest/"heuristics.csv",[r for r in scores if r["arm"]=="fixed"])
            summarize(dest,scores,audit,a.seeds,title,mode)
        compare_evaluations(folder,standard,weighted,diagnostics,title)
    baseline_report(out,manifest,metrics)
    training_report(out,(metrics,weighted_metrics,extra_metrics,extra_eval),a.seeds,heading)
    print("Training comparison:",out/"training_comparison.md")
    from numbered_reports import generate
    generate(out, out/"numbered_reports")
    status("complete")
    print("Report:",out/"lambda_comparison.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("/home/renku/work/data"))
    p.add_argument("--files", type=Path, help="JSON split map, paths relative to frozen_r5")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--report-only", type=Path, help="Completed hybrid_controls results directory")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--custom", action="store_true", help="Disable frozen row counts")
    p.add_argument("--nodes", type=int, default=4267)
    p.add_argument("--n-bins", type=int, default=20)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--subset-seed", type=int, default=0)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--indices", type=Path, help="Directory with random.npy, matched.npy, cres.npy")
    p.add_argument("--save-negatives", action="store_true")
    a = p.parse_args()
    if a.report_only:
        report_only(a.report_only)
        sys.exit(0)
    if min(a.seeds+[a.subset_seed])<0 or len(set(a.seeds))!=len(a.seeds) or a.nodes<2:
        p.error("Use unique nonnegative seeds and at least two nodes")
    if a.demo and (a.files or a.indices or a.custom):
        p.error("Do not mix demo data and file overrides")
    with threadpool_limits(limits=4):
        run(a)
