"""Bias-aware DDI experiment. Python 3.10+, numpy, scipy, scikit-learn, threadpoolctl.
Run python yilmaz_ddi.py --help. See the included guide for interpretation.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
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
    "random": "ogb_test_neg_random ogb_test_neg_rand test_neg_random random_test_neg test_neg_rand neg_random random_neg test_random_neg ogb_test_neg",
    "matched": "ogb_test_neg_matched ogb_test_neg_match test_neg_matched matched_test_neg test_neg_match neg_matched matched_neg test_matched_neg degree_matched_test_neg",
}
SIZES = dict(train=1066276, val=133263, test=133117, cres_train=2834,
             cres_val=404, cres=811, random=133117, matched=810)
PANELS = ("random", "matched", "cres")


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


def degree(x, n):
    return np.bincount(x.ravel(), minlength=n)


def sample(blocked, d, balanced, seed):
    """Algorithm 2 with randomized order and explicit handling of dense hubs."""
    rng = np.random.default_rng(seed)
    n, m = len(d), int(d.sum() // 2)
    used = blocked.copy()
    chunks, short = [], 0
    if balanced:
        for i in rng.permutation(np.flatnonzero(d)):
            candidates = np.flatnonzero((~used[i]) & (d > 0))
            quota = (d[i] + 1) // 2
            size = min(quota, len(candidates))
            short += quota - size
            if not size:
                continue
            p = d[candidates].astype(float)
            j = rng.choice(candidates, size, replace=False, p=p / p.sum())
            used[i, j] = used[j, i] = True
            chunks.append(i * n + j)
    selected = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)
    fill = max(0, m - len(selected))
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


def mass(e, w, n):
    i, j = e.T
    return (np.bincount(i, w, minlength=n) + np.bincount(j, w, minlength=n)) / 2


def tv(p, q):
    return float(np.abs(p - q).sum() / 2)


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


def features(e, d, cn):
    i, j = e.T
    return np.column_stack((np.sort(np.log1p(d[e]), axis=1), np.log1p(cn[i, j])))


def identity(e, n):
    return sparse.csr_matrix((np.ones(e.size), e.ravel(), np.arange(0, e.size+1, 2)),
                             shape=(len(e), n))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# Lefebvre, Tables 4-6. Keep full precision from Table 4.
REFERENCES = [
    ("Table 4", "degree", "random", [0.8799, .3280, .3289], [""]*3),
    ("Table 5", "GCN + PubMedBERT", "random", [.905, .637, .485], [.003, .009, .019]),
    ("Table 6", "degree", "CRESCENDDI", [.147, .695, .684], [.001, .010, .003]),
    ("Table 6", "GCN + PubMedBERT", "CRESCENDDI", [.659, .739, .687], [.005, .027, .016]),
]
ARMS = {("uniform", "ordinary"): "A", ("balanced", "ordinary"): "B",
        ("uniform", "node_weighted"): "C", ("balanced", "node_weighted"): "D"}


def comparisons(out, summary, results, synthetic, custom=False):
    """Join by model, training and evaluation. Never infer a checkpoint from a filename."""
    rows = []
    hist = np.array(REFERENCES[0][3])
    grouped = {}
    for record in summary:
        key = record["model"], record["training"], record["evaluation"]
        grouped.setdefault(key, {})[record["panel"]] = record

    def append(source, model, arm, training, evaluation, runs, scores, sd, panel_data=None):
        scores = np.asarray(scores)
        observed = panel_data is not None
        ref = observed and model == "degree" and training in ("uniform", "balanced") and not (synthetic or custom)
        baseline = grouped.get((model, "uniform", "ordinary")) if arm in ARMS.values() else None
        base = np.array([baseline[k]["mean_auc"] for k in PANELS]) if baseline else None
        row = dict(source=source, model=model, arm=arm, training=training, evaluation=evaluation,
                   runs=runs, reference="Lise Table 4 (historical)" if ref else "")
        for j, k in enumerate(PANELS):
            row[k+"_auc"] = scores[j]
            row[k+"_sd"] = sd[j]
        row["auc_range"] = np.ptp(scores)
        row["range_reduction_vs_A"] = np.ptp(base)-np.ptp(scores) if baseline else ""
        row["range_reduction_vs_Lise"] = np.ptp(hist)-np.ptp(scores) if ref else ""
        for j, k in enumerate(PANELS):
            r = panel_data[k] if observed else None
            gap = abs(scores[j]-.5)
            row[k+"_delta_auc_vs_A"] = scores[j]-base[j] if baseline else ""
            row[k+"_delta_auc_vs_Lise"] = scores[j]-hist[j] if ref else ""
            row[k+"_abs_mean_auc_minus_half"] = gap
            row[k+"_mean_seed_abs_auc_minus_half"] = r["mean_abs_auc_minus_half"] if observed else ""
            row[k+"_gap_reduction_vs_A"] = abs(base[j]-.5)-gap if baseline else ""
            row[k+"_gap_reduction_vs_Lise"] = abs(hist[j]-.5)-gap if ref else ""
            row[k+"_mean_ap"] = r["mean_ap"] if observed else ""
            row[k+"_prevalence"] = next((v["prevalence"] for v in results if v["panel"] == k), "") if observed else ""
        rows.append(row)

    if not (synthetic or custom):
        for table, model, train, vals, sd in REFERENCES:
            append("Lise "+table, model, "published", train, "ordinary",
                   5 if sd[0] != "" else 1, vals, sd)
    for (model, train, metric), panels in sorted(grouped.items(),
            key=lambda item: (item[0][0] != "degree", item[0][0], ARMS.get(item[0][1:], "Z"), item[0][2])):
        series = [panels[k] for k in PANELS]
        append("Synthetic" if synthetic else "Current run", model, ARMS.get((train, metric), "control"),
               train, metric, series[0]["runs"], [s["mean_auc"] for s in series],
               [s["sd_auc"] for s in series], panels)
    write(out / "comparison.csv", rows)

    def fmt(v):
        return "—" if v == "" else f"{v:.4f}"

    lines = ["# DDI comparison" + (" · synthetic test only" if synthetic else " · custom data" if custom else ""), "",
             "A uses uniform training and ordinary evaluation. B changes training to degree-balanced. "
             "C changes evaluation to node-weighted. D combines both changes.", "",
             "| Source | Model | Arm | Training | Evaluation | Runs | Random | Degree-matched | CRESCENDDI | Range |",
             "|---|---|---|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        cells = [str(r[k]).replace("|", "&#124;") for k in ("source","model","arm","training","evaluation","runs")]
        for k in PANELS:
            sd = r[k+"_sd"]
            cells.append(fmt(r[k+"_auc"]) + (" ± "+fmt(sd) if sd != "" else ""))
        lines.append("| " + " | ".join(cells + [fmt(r["auc_range"])]) + " |")
    lines += ["", "Values are mean AUROC ± sample SD where available. Range is the maximum minus minimum "
              "panel mean. A smaller range alone can also reflect uniformly poor predictions.", ""]
    if not (synthetic or custom):
        lines += ["Published results are historical context. Exact positive subsets and training draws may differ. "
                  "Use A for comparisons on the same pairs. Weighted metrics change the evaluation target. "
                  "External scores are listed by filename and have no assumed historical match.", ""]
    if any(r["model"] == "degree" and r["arm"] == "A" for r in rows):
        lines += ["## Degree-only shortcut", "",
                  "Positive gap reductions mean the mean AUROC moved closer to 0.5. "
                  "A positive range reduction means less variation across panels. All changes are absolute AUROC units.", ""]
        for target in (["A"] if synthetic or custom else ["A", "Lise"]):
            lines += ["### Changes relative to " + ("A" if target == "A" else "Lise’s Table 4"), "",
                      "| Arm | Panel | Δ AUROC | Gap reduction | Range reduction across panels |",
                      "|---|---|---:|---:|---:|"]
            for r in rows:
                if r["model"] == "degree" and r["arm"] in ARMS.values():
                    for k, title in zip(PANELS, ["Random", "Degree-matched", "CRESCENDDI"]):
                        cells = [r["arm"], title, fmt(r[k+"_delta_auc_vs_"+target]),
                                 fmt(r[k+"_gap_reduction_vs_"+target]),
                                 fmt(r["range_reduction_vs_"+target]) if k=="random" else ""]
                        lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
    lines += ["See comparison.csv for average precision, prevalence and per-seed distance from chance. "
              "Compare average precision within a panel at the same prevalence. Blank cells indicate unavailable "
              "or inapplicable comparisons."]
    (out / "comparison.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("Comparison saved to", out / "comparison.csv", "and", out / "comparison.md")


def run(a):
    data, paths = demo() if a.demo else load_data(a)
    n = 100 if a.demo else a.nodes
    blocked = validate(data, n, not (a.demo or a.custom))
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(options=vars(a), inputs={k: dict(path=paths.get(k), rows=len(e),
                    sha256=digest(e)) for k, e in data.items()})
    train = data["train"]
    d = degree(train, n)
    # Only positive training edges enter the graph. Adding/removing (i,j)
    # itself cannot change the number of common neighbours of i and j.
    adj = np.zeros((n, n), dtype=np.float32)
    i, j = train.T
    adj[i, j] = adj[j, i] = 1
    cn = adj @ adj.T
    del adj
    panels, audit, results, sampling = {}, [], [], []
    cache = {}
    for panel in PANELS:
        pos = data["test"]
        if a.indices and (a.indices / (panel + ".npy")).exists():
            idx = np.load(a.indices / (panel + ".npy"), allow_pickle=False)
            if (idx.ndim != 1 or idx.dtype.kind not in "iu" or not len(idx)
                    or idx.min() < 0 or idx.max() >= len(pos) or len(np.unique(idx)) != len(idx)):
                raise ValueError("Invalid positive indices for " + panel)
            pos = pos[idx]
        neg = data[panel]
        e = np.vstack((pos, neg))
        y = np.repeat([1, 0], [len(pos), len(neg)])
        parts = []
        for label, x in zip(["positive", "negative"], [pos, neg]):
            h = digest(x)
            if h not in cache:
                cache[h] = weights(x, n, a.steps)
            w, info = cache[h]
            parts.append(w)
            audit.append(dict(panel=panel, label=label, pairs=len(x), sha256=h, **info))
        w = np.concatenate(parts)
        panels[panel] = e, y, w, features(e, d, cn)
        np.savez_compressed(out / (panel + "_evaluation.npz"), pairs=e, labels=y, weights=w)

    def evaluate(model, regime, seed, panel, s):
        e, y, w, _ = panels[panel]
        if s.shape != y.shape or not np.isfinite(s).all():
            raise ValueError("Expected one finite score per pair")
        for metric, wt in [("ordinary", np.ones(len(y))), ("node_weighted", w)]:
            p, q = (mass(e[y == k], wt[y == k] / wt[y == k].sum(), n) for k in [1, 0])
            auc = roc_auc_score(y, s, sample_weight=wt)
            results.append(dict(model=model, training=regime, seed=seed, panel=panel,
                                evaluation=metric, auroc=auc, distance_from_chance=abs(auc-.5),
                                average_precision=average_precision_score(y, s, sample_weight=wt),
                                prevalence=np.average(y, weights=wt), endpoint_tv=tv(p, q)))
    for panel, (_, _, _, x) in panels.items():
        evaluate("degree_product_log1p", "fixed", -1, panel, x[:, :2].sum(axis=1))
        evaluate("common_neighbors", "fixed", -1, panel, x[:, 2])
    if len(set(p.stem for p in a.scores)) != len(a.scores):
        raise ValueError("External score filenames must have distinct stems")
    for path in a.scores:
        with np.load(path, allow_pickle=False) as z:
            for panel, (e, y, _, _) in panels.items():
                if not np.array_equal(z[panel+"_pairs"], e) or not np.array_equal(z[panel+"_labels"], y):
                    raise ValueError("External pair order or labels differ: " + panel)
                evaluate(path.stem, "external", -1, panel, z[panel+"_scores"])
    if not a.evaluate_only:
        xp = features(train, d, cn)
        y = np.repeat([1, 0], len(train))
        for seed in a.seeds:
            for regime in ("uniform", "balanced"):
                print("Training", seed, regime, flush=True)
                neg, short, fill = sample(blocked, d, regime == "balanced", seed)
                dn = degree(neg, n)
                sampling.append(dict(training=regime, seed=seed, n=len(neg), sha256=digest(neg),
                                     endpoint_tv=tv(d/d.sum(), dn/dn.sum()), quota_shortfall=short,
                                     topup=fill, degree_ks=ks_2samp(d[train].ravel(), d[neg].ravel(),
                                                                   method="asymp").statistic))
                if a.save_negatives:
                    np.save(out / f"{regime}_{seed}.npy", neg)
                x = np.vstack((xp, features(neg, d, cn)))
                for name, cols in [("degree", 2), ("degree_plus_cn", 3), ("identity", 0)]:
                    xt = x[:, :cols] if cols else identity(np.vstack((train, neg)), n)
                    clf = LogisticRegression(max_iter=500, tol=1e-7).fit(xt, y)
                    if clf.n_iter_[0] >= 500:
                        raise RuntimeError("Logistic model failed to converge")
                    for panel, (e, _, _, xf) in panels.items():
                        xe = xf[:, :cols] if cols else identity(e, n)
                        evaluate(name, regime, seed, panel, clf.decision_function(xe))
                    del xt
                write(out / "sampling.csv", sampling)
                write(out / "metrics.csv", results)
    write(out / "metrics.csv", results)
    write(out / "weights.csv", audit)
    summary = []
    groups = {}
    for row in results:
        key = tuple(row[k] for k in ("model", "training", "panel", "evaluation"))
        groups.setdefault(key, []).append(row)
    for (model, regime, panel, metric), rows in groups.items():
        vals = [r["auroc"] for r in rows]
        summary.append(dict(model=model, training=regime, panel=panel, evaluation=metric,
                            runs=len(rows), mean_auc=np.mean(vals),
                            sd_auc=np.std(vals, ddof=1) if len(vals)>1 else "",
                            mean_abs_auc_minus_half=np.mean([abs(v-.5) for v in vals]),
                            mean_ap=np.mean([r["average_precision"] for r in rows])))
    write(out / "summary.csv", summary)
    comparisons(out, summary, results, a.demo, a.custom)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print("Synthetic data only." if a.demo else "Completed.", out)


def demo():
    rng = np.random.default_rng(123)
    pairs = np.column_stack(np.triu_indices(100, 1))
    prob = np.exp(-pairs.sum(axis=1)/45)
    idx = rng.choice(len(pairs), 900, replace=False, p=prob/prob.sum())
    rest = rng.permutation(np.delete(pairs, idx, axis=0))
    return dict(train=pairs[idx[:600]], val=pairs[idx[600:700]], test=pairs[idx[700:]],
                cres_train=rest[:40], cres_val=rest[40:50], cres=rest[50:100],
                random=rest[100:300], matched=rest[300:350]), {}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("/home/renku/work/data"))
    p.add_argument("--files", type=Path, help="JSON file mapping split names to .npy files")
    p.add_argument("--out", type=Path, required=True, help="New directory")
    p.add_argument("--demo", action="store_true", help="Synthetic plumbing test only")
    p.add_argument("--custom", action="store_true", help="Disable Table 1 row-count checks")
    p.add_argument("--nodes", type=int, default=4267)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--indices", type=Path, help="Optional original test positive row indices per panel")
    p.add_argument("--save-negatives", action="store_true")
    p.add_argument("--scores", type=Path, nargs="*", default=[], help="External score NPZ files")
    p.add_argument("--evaluate-only", action="store_true", help="Skip all fitted models")
    args = p.parse_args()
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error("Use positive steps and unique seeds")
    with threadpool_limits(limits=4):
        run(args)
