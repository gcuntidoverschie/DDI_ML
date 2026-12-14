#!/usr/bin/env python3
#DDI degree-shortcut experiment (v7: historical and controlled benchmark comparison).
# Based on Paper: Aiyappa et al., arXiv:2405.14985, Algorithm 1.

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime

import csv
import statistics
import sys

# VS Code Run button settings. Set REPORT_RUN to a specific completed folder if needed.
DATA = Path("/home/renku/work/data")
REPORT_RUN = None  # Example: DATA / "results_GCD" / "results_comparison_v6_..."
FORCE_NEW_TRAINING = False
LISE_RESULTS = DATA / "results"
LABELS = {
    "lise_standard": {"random", "standard", "random_neg_test", "random_neg"},
    "lise_degree_matched": {"degree_matched", "degmatched", "degmatched_neg_test"},
    "lise_cres": {"cres", "crescenddi", "cres_test"},
}


def read_lise(folder, benchmarks):
    """Read only the original random/PubMedBERT test rows documented in DATA.md."""
    records, audit_log = {}, []
    for seed in range(5):
        file = folder / f"gcn_random_pubmedbert_seed{seed}.csv"
        digest, rows, error = "", [], ""
        try:
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            with file.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f, strict=True)
                required = set("seed epoch features train_neg split neg_set auroc n_pos n_neg".split())
                missing = required.difference(reader.fieldnames or [])
                if missing:
                    raise ValueError(f"missing columns {sorted(missing)}")
                rows = [r for r in reader if r["split"].strip().lower() == "test"
                        and float(r["epoch"]) == 400]
        except (OSError, ValueError, TypeError, AttributeError, csv.Error) as exc:
            error = str(exc)
        for name, aliases in LABELS.items():
            if name not in benchmarks:
                continue
            status, value = error, None
            try:
                if not error:
                    candidates = [r for r in rows if (r["neg_set"] or "").strip().lower()
                                  .replace("-", "_").replace(" ", "_") in aliases]
                    if len(candidates) != 1:
                        labels = sorted({str(r["neg_set"]) for r in rows})
                        raise ValueError(f"{len(candidates)} matches. Observed labels {labels}")
                    r = candidates[0]
                    if (float(r["seed"]) != seed or r["features"].strip().lower() != "pubmedbert"
                            or r["train_neg"].strip().lower() != "random"):
                        raise ValueError("seed, feature or training regime mismatch")
                    test = benchmarks[name]
                    if (float(r["n_pos"]), float(r["n_neg"])) != (test["n_positive"], test["n_negative"]):
                        raise ValueError("test pair counts differ")
                    score = float(r["auroc"])
                    if not 0 <= score <= 1:
                        raise ValueError("invalid AUROC")
                    records.setdefault(name, {})[seed] = value = score
                    status = "accepted by label and counts"
            except (ValueError, TypeError, AttributeError) as exc:
                status = str(exc)
            audit_log.append(dict(file=str(file), sha256=digest, seed=seed, epoch=400,
                                  benchmark=name, auroc=value, status=status))
    return records, audit_log


def write_table(path, rows):
    if rows:
        with path.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def stats(values):
    v = list(values)
    return (statistics.mean(v) if v else None, statistics.stdev(v) if len(v) > 1 else None)


def report(run_dir, history_dir, output_root):
    """Report completed runs using JSON and CSV only. Never load weights or train."""
    run_dir = Path(run_dir).resolve()
    summary = json.loads((run_dir / "comparison_summary.json").read_text())
    raw = (run_dir / "split_manifest.json").read_bytes()
    manifest = json.loads(raw)
    if manifest["protocol"] not in ("degree_comparison_v6", "degree_comparison_v7"):
        raise ValueError("Expected a completed v6 or v7 comparison.")
    seeds = sorted(summary["seeds"])
    expected = {(row["train_sampler"], row["test_sampler"]) for row in summary["rows"]}
    runs, settings, tests = {}, None, {}
    for path in sorted(run_dir.glob("*/metrics.json")):
        result = json.loads(path.read_text())
        c = result["config"]
        mode, seed = c["train_neg"], c["seed"]
        if c["split_manifest_sha256"] != hashlib.sha256(raw).hexdigest():
            raise ValueError(f"Split manifest mismatch in {path}")
        cfg = {k: c[k] for k in ("feature_sha256", "selection", "epochs", "hidden",
                                 "dropout", "lr", "decoder", "symmetrise", "standardise")}
        if settings is not None and settings != cfg:
            raise ValueError("Different training configurations in one results folder.")
        settings = cfg
        if seed in runs.setdefault(mode, {}):
            raise ValueError(f"Duplicate seed for {mode}")
        runs[mode][seed] = result["test"]
        for name, test in result["test"].items():
            prior = tests.setdefault(name, test)
            if any(prior[k] != test[k] for k in ("n_positive", "n_negative",
                                                  "reference_training_negative_overlap")):
                raise ValueError(f"Inconsistent test counts for {name}")
    if not runs or not seeds or any(sorted(group) != seeds for group in runs.values()):
        raise ValueError("Incomplete run. Check the seed folders and metrics.json files.")
    if any({(mode, name) for mode, group in runs.items() for name in group[s]} != expected
           for s in seeds):
        raise ValueError("Test sets differ from comparison_summary.json")
    history, log = read_lise(history_dir, tests)
    rows, details = [], []
    for mode, name in sorted(expected):
        current = {s: runs[mode][s][name] for s in seeds}
        test = current[seeds[0]]
        old = history.get(name, {})
        overlap = max(t["training_negative_overlap"] for t in current.values())
        ref_overlap = test["reference_training_negative_overlap"]
        cov = manifest["coverage"]
        controlled = name.startswith("controlled_")
        label = ("controlled subset" if controlled else "overlap-free subset" if name not in LABELS
                 else "missing or incomplete historical CSVs" if len(old) != 5
                 else "historical benchmark, descriptive only")
        auc, sd = stats(t["auroc"] for t in current.values())
        ap, ap_sd = stats(t["average_precision"] for t in current.values())
        historical, historical_sd = stats(old.values())
        # Do not compute a historical gap from a partial archive.
        gap = auc - historical if len(old) == 5 else None
        diag = manifest["diagnostics"].get(name.removeprefix("controlled_"), {}).get("test", {})
        pa = test.get("degree_product_auroc", diag.get("preferential_attachment", {}).get("auroc"))
        logistic = manifest["degree_logistic_test"].get(mode, {}).get(name.removeprefix("controlled_"), {})
        row = dict(benchmark=name, training=mode, comparison=label,
                   auroc_mean=auc, auroc_sd=sd, lise_auroc_mean=historical,
                   lise_auroc_sd=historical_sd, delta_vs_lise=gap,
                   model_seeds=",".join(map(str, seeds)), lise_seeds=",".join(map(str, sorted(old))),
                   n_lise=len(old), n_models=len(seeds), average_precision_mean=ap,
                   average_precision_sd=ap_sd, n_positive=test["n_positive"],
                   n_negative=test["n_negative"], positive_fraction=test["positive_fraction"],
                   train_positive_coverage=1.0 if mode == "full_frozen_reference" else cov["train"]["retained_fraction"],
                   test_positive_coverage=cov["test"]["retained_fraction"] if controlled else 1.0,
                   training_negative_overlap=overlap, reference_training_overlap=ref_overlap,
                   clean_for_all_training_arms=not (overlap or ref_overlap),
                   degree_product_auroc=pa, degree_logistic_auroc=logistic.get("auroc"),
                   checkpoint=settings["selection"], epochs=settings["epochs"])
        for base, suffix in (("full_frozen_reference", "reference"), ("uniform", "restricted_uniform")):
            baseline = runs.get(base, {})
            values = [baseline[s][name]["auroc"] for s in seeds if s in baseline]
            delta = [current[s]["auroc"] - baseline[s][name]["auroc"] for s in seeds if s in baseline]
            row[suffix + "_auroc"], row[suffix + "_sd"] = stats(values)
            row["delta_vs_" + suffix], row["paired_delta_sd_vs_" + suffix] = stats(delta)
        rows.append(row)
        for s in seeds:
            details.append(dict(benchmark=name, training=mode, seed=s, auroc=current[s]["auroc"],
                                historical_same_seed_label_auroc=old.get(s),
                                average_precision=current[s]["average_precision"]))
    out = output_root / ("comparison_tables_v7_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=False)
    write_table(out / "comparison_vs_lise.csv", rows)
    write_table(out / "historical_csv_audit.csv", log)
    write_table(out / "per_seed.csv", details)
    (out / "provenance.json").write_text(json.dumps(dict(
        source_run=str(run_dir), original_results=str(history_dir), settings=settings,
        protocol=manifest["protocol"], source_hashes=manifest["sha256"]), indent=2))
    def fmt(x):
        return "—" if x is None else f"{x:.4f}"
    lines = ["# DDI comparison", "", f"Source run `{run_dir}`", "",
             "AUROC is shown as mean ± sample SD over model seeds. Gaps are new minus baseline.",
             "Lise's random PubMedBERT GCN comes from epoch 400 test CSVs. Historical gaps require all five records.",
             "Historical labels and counts cannot prove pair identity or identical preprocessing. Interpret these gaps descriptively.",
             "Compare sampling methods against restricted uniform within each benchmark. The full reference uses more supervision when coverage drops.",
             "Overlap counts show test negatives seen during training by this arm or the reference. Prefer overlap-free rows for sensitivity checks.",
             "Controlled and filtered sets have no historical comparator. Positive-class AP differs from Lise's aupr_neg.",
             "Degree product uses training degrees. Logistic degree baselines cover restricted controlled tests. Blank entries are unavailable.",
             "", "|Benchmark|Training|New AUROC|Lise AUROC|Δ Lise|Δ full|Δ uniform|Overlap arm / ref|",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        original = (f"{fmt(r['lise_auroc_mean'])} ± {fmt(r['lise_auroc_sd'])}"
                    if r["n_lise"] == 5 else "—")
        lines.append(f"|{r['benchmark']}|{r['training']}|{fmt(r['auroc_mean'])} ± {fmt(r['auroc_sd'])}|"
                     f"{original}|{fmt(r['delta_vs_lise'])}|{fmt(r['delta_vs_reference'])}|"
                     f"{fmt(r['delta_vs_restricted_uniform'])}|{r['training_negative_overlap']} / {r['reference_training_overlap']}|")
    (out / "comparison_vs_lise.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Source run: {run_dir}\nComparison table: {out / 'comparison_vs_lise.csv'}")
    if any(len(history.get(name, {})) != 5 for name in LABELS):
        print("Incomplete historical data. See historical_csv_audit.csv for missing or rejected rows.")
    return out


def report_requested():
    if len(sys.argv) > 1 and sys.argv[1] == "--report-only":
        p = argparse.ArgumentParser(description="Create tables without training.")
        p.add_argument("--report-only", type=Path, required=True)
        p.add_argument("--lise-results", type=Path, default=LISE_RESULTS)
        p.add_argument("--output-root", type=Path, default=DATA / "results_GCD")
        a = p.parse_args()
        report(a.report_only, a.lise_results, a.output_root)
        return True
    if len(sys.argv) != 1 or FORCE_NEW_TRAINING:
        return False
    root = DATA / "results_GCD"
    if REPORT_RUN:
        report(REPORT_RUN, LISE_RESULTS, root)
        return True
    folders = sorted(root.glob("results_comparison_v[67]_*"), key=lambda f: f.name.split("_", 3)[-1], reverse=True)
    for folder in folders:
        summary = folder / "comparison_summary.json"
        if summary.is_file():
            rows = json.loads(summary.read_text())["rows"]
            if len({r["train_sampler"] for r in rows}) == 4:
                report(folder, LISE_RESULTS, root)
                return True
    if folders:
        raise RuntimeError("No completed four-arm run found. Set REPORT_RUN for a smaller completed run or FORCE_NEW_TRAINING = True for a fresh experiment.")
    return False


if __name__ == "__main__" and report_requested():
    sys.exit(0)


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ks_2samp, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.nn import GCNConv

def default_results_dir():
    """Use a fresh run folder under the configured Renku results mount."""
    return (DATA / "results_GCD") / (
        "results_comparison_v7_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )


MODES = ("uniform", "degree_weighted", "positive_matched")
TRAIN_MODES = ("full_frozen_reference",) + MODES
HISTORICAL = {
    "lise_standard": "random_neg_test.npy",
    "lise_degree_matched": "degmatched_neg_test.npy",
    "lise_cres": "cres_test.npy",
}


def historical_inputs(source, n_nodes):
    """Read frozen historical negatives without modifying or relabeling them."""
    names = ["random_neg_train.npy", "random_neg_val.npy", *HISTORICAL.values()]
    return {name: canonical_pairs(np.load(source / name, allow_pickle=False), n_nodes)
            for name in dict.fromkeys(names)}


def evaluation_sets(splits):
    """Every model gets the exact same saved positives and negatives per benchmark."""
    load = lambda name: np.load(splits / name, allow_pickle=False)
    sets = {"controlled_" + m: (load("test_pos.npy"), load(f"{m}_test_neg.npy"))
            for m in MODES}
    original_pos = load("historical_test_pos.npy")
    train_neg = load("reference_train_neg.npy")
    n = len(load("train_degrees.npy"))
    for name in HISTORICAL:
        neg = load(name + "_neg.npy")
        sets[name] = (original_pos, neg)
        clean = ~np.isin(pair_keys(neg, n), pair_keys(train_neg, n))
        if not clean.all() and clean.any():
            sets[name + "_overlap_free"] = (original_pos, neg[clean])
    return sets



def canonical_pairs(pairs, n_nodes, *, unique=True):
    """Validate integer IDs, loops and duplicate undirected pairs."""
    p = np.asarray(pairs)
    if p.ndim != 2 or p.shape[1] != 2 or (not np.issubdtype(p.dtype, np.integer)):
        raise ValueError("Pairs must be an integer (n, 2) array.")
    if np.any(p < 0) or np.any(p >= n_nodes) or np.any(p[:, 0] == p[:, 1]):
        raise ValueError("Invalid node ID or self-loop.")
    p = np.sort(p.astype(np.int64), axis=1)
    if unique and len(np.unique(pair_keys(p, n_nodes))) != len(p):
        raise ValueError("Duplicate undirected pairs (including reversed pairs).")
    return p


def pair_keys(pairs, n_nodes):
    """Encode each unordered pair as a unique integer."""
    p = np.sort(pairs, axis=1)
    return p[:, 0].astype(np.int64) * n_nodes + p[:, 1]


def training_degrees(train_pos, n_nodes):
    """Compute degrees using original training positives only."""
    p = canonical_pairs(train_pos, n_nodes)
    return np.bincount(p.ravel(), minlength=n_nodes)


def degree_bins(degrees, n_bins=20):
    """Quantile bins of log(1 + degree); keep tied degrees together."""
    if n_bins < 1:
        raise ValueError("n_bins must be positive.")
    logd = np.log1p(degrees)
    cuts = np.unique(np.quantile(logd, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return (np.searchsorted(cuts, logd, side="right"), cuts)


def strata(pairs, bins):
    """Encode the unordered pair of endpoint-degree bins."""
    b = np.sort(bins[pairs], axis=1)
    return b[:, 0] * (int(bins.max()) + 1) + b[:, 1]


class NegativePool:
    """Eligible non-edges: paper-inspired weighting or positive-bin matching."""

    def __init__(self, n_nodes, forbidden, degrees, bins):
        self.n_nodes = n_nodes
        self.degrees = np.asarray(degrees)
        self.bins = np.asarray(bins)
        if self.degrees.shape != (n_nodes,) or self.bins.shape != (n_nodes,):
            raise ValueError("One degree and bin required per node.")
        i, j = np.triu_indices(n_nodes, k=1)
        keys = i.astype(np.int64) * n_nodes + j
        keep = ~np.isin(keys, np.asarray(forbidden, dtype=np.int64))
        self.pairs = np.column_stack((i[keep], j[keep])).astype(np.int32)
        self.keys = keys[keep]
        self.available = np.ones(len(self.pairs), dtype=bool)
        self.strata = strata(self.pairs, bins)
        self.order = np.argsort(self.strata, kind="stable")
        labels, starts = np.unique(self.strata[self.order], return_index=True)
        ends = np.r_[starts[1:], len(self.order)]
        self.groups = {int(k): self.order[a:b] for k, a, b in zip(labels, starts, ends)}

    def reset(self, excluded=()):
        """Reserve excluded pairs, then reset candidate availability."""
        self.available[:] = ~np.isin(self.keys, np.asarray(excluded, dtype=np.int64))

    def sample(self, n, mode, rng):
        """Paper adaptation: sample unique pairs with mass proportional to k_i*k_j."""
        if mode not in ("uniform", "degree_weighted"):
            raise ValueError(mode)
        idx = np.flatnonzero(self.available)
        weights = None
        if mode == "degree_weighted":
            d = self.degrees[self.pairs[idx]].astype(np.float64)
            # Paper: endpoint probabilities imply pair mass k_i * k_j.
            w = d[:, 0] * d[:, 1]
            keep = w > 0
            idx, w = (idx[keep], w[keep])
            weights = w / w.sum() if len(w) else None
        if n < 0 or n > len(idx):
            raise ValueError(
                f"{mode}: requested {n} unique pairs; only {len(idx)} eligible."
            )
        chosen = rng.choice(idx, size=n, replace=False, p=weights)
        self.available[chosen] = False
        return self.pairs[chosen].astype(np.int64)

    def match(self, positives, rng, *, allow_partial=False):
        """Extension: match joint positive degree-bin counts; report shortages."""
        labels = strata(positives, self.bins)
        retained, negatives, shortages = ([], [], [])
        for label in np.unique(labels):
            target = np.flatnonzero(labels == label)
            candidates = self.groups.get(int(label), np.empty(0, dtype=int))
            candidates = candidates[self.available[candidates]]
            count = min(len(target), len(candidates))
            if count < len(target):
                shortages.append(
                    dict(
                        stratum=int(label),
                        requested=len(target),
                        available=len(candidates),
                    )
                )
            retained.append(rng.choice(target, size=count, replace=False))
            negatives.append(rng.choice(candidates, size=count, replace=False))
        if shortages and (not allow_partial):
            raise ValueError(
                f"Insufficient non-edges in positive degree strata: {shortages}. Use fewer bins or explicitly allow partial matching."
            )
        ids = np.concatenate(retained) if retained else np.empty(0, dtype=int)
        chosen = np.concatenate(negatives) if negatives else np.empty(0, dtype=int)
        self.available[chosen] = False
        order = rng.permutation(len(ids))
        return (ids[order], self.pairs[chosen[order]].astype(np.int64), shortages)


def degree_features(pairs, degrees):
    """Symmetric log-degree features for logistic regression."""
    return np.sort(np.log1p(degrees[pairs]), axis=1)


def metrics(pos_scores, neg_scores):
    """AUROC and average precision at the saved evaluation prevalence."""
    y = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    scores = np.r_[pos_scores, neg_scores]
    return dict(
        auroc=float(roc_auc_score(y, scores)),
        average_precision=float(average_precision_score(y, scores)),
        n_positive=len(pos_scores),
        n_negative=len(neg_scores),
        positive_fraction=float(y.mean()),
    )


def audit(pos, neg, degrees, bins):
    """Measure degree imbalance and preferential-attachment performance."""
    dp, dn = (degrees[pos].ravel(), degrees[neg].ravel())
    sp, sn = (strata(pos, bins), strata(neg, bins))
    width = (int(bins.max()) + 1) ** 2
    hp = np.bincount(sp, minlength=width) / len(pos)
    hn = np.bincount(sn, minlength=width) / len(neg)
    return dict(
        n_positive=len(pos),
        n_negative=len(neg),
        positive_mean_degree=float(dp.mean()),
        negative_mean_degree=float(dn.mean()),
        endpoint_degree_ks=float(ks_2samp(dp, dn, method="asymp").statistic),
        joint_bin_total_variation=float(np.abs(hp - hn).sum() / 2),
        preferential_attachment=metrics(
            np.prod(degrees[pos].astype(float), axis=1),
            np.prod(degrees[neg].astype(float), axis=1),
        ),
    )


def degree_baselines(positive, negative, degrees):
    """Fit on training pairs; compare all three test negative sets."""
    result = {}
    for train_mode in MODES:
        pos, neg = (positive["train"], negative[train_mode]["train"])
        x = np.vstack((degree_features(pos, degrees), degree_features(neg, degrees)))
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        model = LogisticRegression(max_iter=1000).fit(x, y)
        result[train_mode] = {
            mode: metrics(
                model.decision_function(degree_features(positive["test"], degrees)),
                model.decision_function(
                    degree_features(negative[mode]["test"], degrees)
                ),
            )
            for mode in MODES
        }
    return result


def match_splits(pool, original, rng, *, allow_partial=False):
    """Allocate scarce negatives proportionally, before any arm reserves pairs."""
    splits = ("train", "val", "test")
    labels = {s: strata(original[s], pool.bins) for s in splits}
    pos_parts = {s: [] for s in splits}
    neg_parts = {s: [] for s in splits}
    coverage = {
        s: dict(original=len(original[s]), retained=0, shortages=[], by_stratum=[])
        for s in splits
    }
    for label in np.unique(np.concatenate(list(labels.values()))):
        ids = [np.flatnonzero(labels[s] == label) for s in splits]
        demand = np.array([len(x) for x in ids], dtype=np.int64)
        candidates = pool.groups.get(int(label), np.empty(0, dtype=int))
        candidates = candidates[pool.available[candidates]]
        total = int(demand.sum())
        count = min(total, len(candidates))
        if count < total and not allow_partial:
            raise ValueError(
                f"Stratum {label}: all splits need {total} distinct negatives, "
                f"but only {len(candidates)} exist. Full matching is impossible. "
                "Use --allow-partial for a documented subset comparison."
            )
        # Largest-remainder allocation: each split is within one pair of its share.
        quotas = count * demand.astype(float) / total
        allocation = np.floor(quotas).astype(np.int64)
        remainder = count - int(allocation.sum())
        rank = np.lexsort((rng.random(len(splits)), -(quotas - allocation)))
        allocation[rank[:remainder]] += 1
        chosen = rng.choice(candidates, size=count, replace=False)
        offset = 0
        for index, split in enumerate(splits):
            keep = int(allocation[index])
            selected = rng.choice(ids[index], size=keep, replace=False)
            pos_parts[split].append(original[split][selected])
            neg_parts[split].append(pool.pairs[chosen[offset : offset + keep]])
            offset += keep
            entry = dict(
                stratum=int(label), requested=int(demand[index]), retained=keep
            )
            coverage[split]["by_stratum"].append(entry)
            if keep < demand[index]:
                coverage[split]["shortages"].append(entry.copy())
        pool.available[chosen] = False
    positive, negative = {}, {}
    for split in splits:
        positive[split] = np.concatenate(pos_parts[split]).astype(np.int64)
        negative[split] = np.concatenate(neg_parts[split]).astype(np.int64)
        count = len(positive[split])
        if not count:
            raise ValueError(f"No matchable positives remain for {split}.")
        order = rng.permutation(count)
        positive[split], negative[split] = (
            positive[split][order],
            negative[split][order],
        )
        coverage[split].update(
            retained=count,
            excluded=len(original[split]) - count,
            retained_fraction=count / len(original[split]),
        )
    return positive, negative, coverage


def build(source, output, n_nodes=4267, n_bins=20, seed=0, allow_partial=False):
    """Freeze three sampling arms with shared positives and held-out reserves."""
    source, output = (Path(source), Path(output))
    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite {output}; choose a new directory."
        )
    files = [source / f"ogb_{s}_pos.npy" for s in ("train", "val", "test")]
    files += [source / f"cres_{s}.npy" for s in ("train", "val", "test")]
    print("Loading and validating frozen input pairs...", flush=True)
    arrays = [canonical_pairs(np.load(f, allow_pickle=False), n_nodes) for f in files]
    original = dict(zip(("train", "val", "test"), arrays[:3]))
    all_pos = np.concatenate(arrays[:3])
    canonical_pairs(all_pos, n_nodes)
    historical = historical_inputs(source, n_nodes)
    files += [source / name for name in historical]
    for name, pairs in historical.items():
        if np.intersect1d(pair_keys(all_pos, n_nodes), pair_keys(pairs, n_nodes)).size:
            raise ValueError(f"Historical negative/positive conflict in {name}; inputs unchanged.")
    cres = np.concatenate(arrays[3:])
    canonical_pairs(cres, n_nodes)
    if np.intersect1d(pair_keys(all_pos, n_nodes), pair_keys(cres, n_nodes)).size:
        raise ValueError(
            "CRESCENDDI / positive conflict; resolve upstream, do not relabel here."
        )
    if any((len(p) == 0 for p in original.values())):
        raise ValueError("Every positive split must be nonempty.")
    # Held-out positive edges are excluded, never used to compute degrees.
    degrees = training_degrees(original["train"], n_nodes)
    bins, cuts = degree_bins(degrees, n_bins)
    print("Building eligible negative pool...", flush=True)
    pool = NegativePool(
        n_nodes, pair_keys(np.concatenate(arrays + list(historical.values())), n_nodes), degrees, bins
    )
    rng = np.random.default_rng(seed)
    print("Allocating matched pairs across splits...", flush=True)
    positive, matched, coverage = match_splits(
        pool, original, rng, allow_partial=allow_partial
    )
    negative = {m: {} for m in MODES}
    negative["positive_matched"] = matched
    matched_keys = {s: pair_keys(matched[s], n_nodes) for s in original}
    # Protect every split's matched allocation before sampling other arms.
    heldout = []
    for split in ("val", "test", "train"):
        reserved = np.concatenate(
            [matched_keys[s] for s in original if s != split]
            + [np.asarray(heldout, dtype=np.int64)]
        )
        for mode in MODES[:2]:
            pool.reset(reserved)
            negative[mode][split] = pool.sample(len(positive[split]), mode, rng)
        heldout.extend(
            np.unique(
                np.concatenate([pair_keys(negative[m][split], n_nodes) for m in MODES])
            ).tolist()
        )
    print("Computing degree diagnostics and baselines...", flush=True)
    diagnostics = {
        mode: {
            s: audit(positive[s], negative[mode][s], degrees, bins)
            for s in ("train", "val", "test")
        }
        for mode in MODES
    }
    baselines = degree_baselines(positive, negative, degrees)
    manifest = dict(
        protocol="degree_comparison_v7",
        seed=seed,
        n_nodes=n_nodes,
        n_bins_requested=n_bins,
        log_degree_cuts=cuts.tolist(),
        degree_source="original training positives only",
        allow_partial=allow_partial,
        coverage=coverage,
        historical_train_test_overlap={
            name: int(np.intersect1d(pair_keys(historical["random_neg_train.npy"], n_nodes),
                                    pair_keys(historical[file], n_nodes)).size)
            for name, file in HISTORICAL.items()
        },
        additional_exclusions="All frozen reference training/validation/test negatives excluded from new pool",
        historical_note="Original sets preserved. Overlap-free sensitivity sets remove reference training negatives for every model.",
        allocation="joint proportional largest remainder; random tie breaking",
        evaluation_population="shared retained positives in all arms",
        message_passing_graph="full original training positive graph",
        interpretation="Subset comparison; no claim of removing all degree or identity bias",
        source=str(source.resolve()),
        sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        diagnostics=diagnostics,
        degree_logistic_test=baselines,
    )
    output.mkdir(parents=True)
    np.save(output / "reference_train_pos.npy", original["train"])
    np.save(output / "reference_train_neg.npy", historical["random_neg_train.npy"])
    np.save(output / "historical_test_pos.npy", original["test"])
    for name, file in HISTORICAL.items():
        np.save(output / (name + "_neg.npy"), historical[file])
    # Keep the full training graph even if matching reduces supervision.
    # Preserve endpoint order for the directed GCN, as in 05_gcn_experiment.py.
    np.save(output / "message_passing_train_pos.npy", np.load(files[0], allow_pickle=False))
    np.save(output / "train_degrees.npy", degrees)
    np.save(output / "degree_bins.npy", bins)
    for split in ("train", "val", "test"):
        np.save(output / f"{split}_pos.npy", positive[split])
        for mode in MODES:
            np.save(output / f"{mode}_{split}_neg.npy", negative[mode][split])
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Created {output}", flush=True)
    for split, info in coverage.items():
        print(
            f"{split}: retained {info['retained']:,}/{info['original']:,} "
            f"({info['retained_fraction']:.1%}); excluded {info['excluded']:,}",
            flush=True,
        )
    print("Per-stratum coverage and degree diagnostics: manifest.json", flush=True)
    return manifest


class Encoder(nn.Module):
    """Original three-layer GCN; input features are not standardised."""

    def __init__(
        self, in_dim: int, hidden: int = 256, n_layers: int = 3, dropout: float = 0.3
    ):
        super().__init__()
        dims = [in_dim] + [hidden] * n_layers
        self.convs = nn.ModuleList(
            [GCNConv(dims[i], dims[i + 1]) for i in range(n_layers)]
        )
        self.dropout = dropout

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                if self.dropout:
                    x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class Decoder(nn.Module):
    """Symmetric dot-product or Hadamard-product MLP decoder."""

    def __init__(self, dim: int = 256, mode: str = "dot"):
        super().__init__()
        assert mode in ("dot", "mlp")
        self.mode = mode
        if mode == "mlp":
            self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))

    def forward(self, z, pairs):
        h = z[pairs[:, 0]] * z[pairs[:, 1]]
        return h.sum(-1) if self.mode == "dot" else self.mlp(h).squeeze(-1)


def train_epoch(encoder, decoder, x, edge_index, pairs, labels, optimizer, batch):
    """Accumulate decoder gradients in chunks; backpropagate encoder once."""
    encoder.train()
    decoder.train()
    optimizer.zero_grad(set_to_none=True)
    z = encoder(x, edge_index)
    leaf = z.detach().requires_grad_(True)
    total = 0.0
    for start in range(0, len(pairs), batch):
        end = start + batch
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            decoder(leaf, pairs[start:end]), labels[start:end], reduction="sum"
        ) / len(pairs)
        loss.backward()
        total += loss.item()
    z.backward(leaf.grad)
    torch.nn.utils.clip_grad_norm_(
        list(encoder.parameters()) + list(decoder.parameters()), 1.0
    )
    optimizer.step()
    return total


@torch.no_grad()
def scores(decoder, z, pairs, batch):
    """Score pairs in batches using already-computed node embeddings."""
    device = z.device
    return np.concatenate(
        [
            decoder(z, torch.as_tensor(pairs[i : i + batch], device=device))
            .cpu()
            .numpy()
            for i in range(0, len(pairs), batch)
        ]
    )


def run(a):
    """Train a fresh model; evaluate final/default or validation-selected weights."""
    if a.epochs < 1 or a.eval_every < 1 or a.pair_batch < 1:
        raise ValueError("epochs, eval-every and pair-batch must be positive.")
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite {a.out}.")
    manifest_path = a.splits / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["protocol"] != "degree_comparison_v7":
        raise ValueError("Unexpected split protocol.")
    load = lambda name: np.load(a.splits / name, allow_pickle=False)
    x_np = np.load(a.features, allow_pickle=False)
    if (
        x_np.ndim != 2
        or x_np.shape[0] != manifest["n_nodes"]
        or (not np.isfinite(x_np).all())
    ):
        raise ValueError(
            "Features must have one finite row per OGB node in original node order."
        )
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    device = torch.device(a.device)
    x = torch.as_tensor(x_np, dtype=torch.float32, device=device)
    edges = load("message_passing_train_pos.npy")
    edge_index = torch.as_tensor(edges.T.copy(), dtype=torch.long, device=device)
    if a.symmetrise:
        edge_index = torch.cat((edge_index, edge_index.flip(0)), dim=1)
    if a.train_neg == "full_frozen_reference":
        pos, neg = load("reference_train_pos.npy"), load("reference_train_neg.npy")
    else:
        pos, neg = load("train_pos.npy"), load(f"{a.train_neg}_train_neg.npy")
    pairs = torch.as_tensor(np.concatenate((pos, neg)), dtype=torch.long, device=device)
    labels = torch.as_tensor(
        np.r_[np.ones(len(pos)), np.zeros(len(neg))], dtype=torch.float32, device=device
    )
    encoder = Encoder(x.shape[1], a.hidden, dropout=a.dropout).to(device)
    decoder = Decoder(a.hidden, a.decoder).to(device)
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()), lr=a.lr
    )
    val_pos = load("val_pos.npy")
    # All training arms use the same validation criterion.
    val_neg = load("positive_matched_val_neg.npy")
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    config.update(
        selection=a.selection,
        feature_sha256=hashlib.sha256(a.features.read_bytes()).hexdigest(),
        split_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        standardise=False,
        torch_version=str(torch.__version__),
    )
    a.out.mkdir(parents=True)
    best, best_epoch, history = (-np.inf, None, [])
    for epoch in range(1, a.epochs + 1):
        loss = train_epoch(
            encoder, decoder, x, edge_index, pairs, labels, optimizer, a.pair_batch
        )
        if epoch % a.eval_every == 0 or epoch == a.epochs:
            encoder.eval()
            decoder.eval()
            with torch.no_grad():
                z = encoder(x, edge_index)
                val = metrics(
                    scores(decoder, z, val_pos, a.pair_batch),
                    scores(decoder, z, val_neg, a.pair_batch),
                )
            history.append(dict(epoch=epoch, loss=loss, validation=val))
            print(
                f"epoch {epoch}: loss={loss:.5f} matched val AUROC={val['auroc']:.4f}",
                flush=True,
            )
            if val["auroc"] > best:
                best, best_epoch = (val["auroc"], epoch)
                torch.save(
                    dict(
                        encoder=encoder.state_dict(),
                        decoder=decoder.state_dict(),
                        config=config,
                        epoch=epoch,
                    ),
                    a.out / "best.pt",
                )
    torch.save(dict(encoder=encoder.state_dict(), decoder=decoder.state_dict(),
                    config=config, epoch=a.epochs), a.out / "last.pt")
    selected = "last.pt" if a.selection == "final" else "best.pt"
    ckpt = torch.load(a.out / selected, map_location=device, weights_only=True)
    encoder.load_state_dict(ckpt["encoder"])
    decoder.load_state_dict(ckpt["decoder"])
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        z = encoder(x, edge_index)
        evaluation = {}
        reference_keys = pair_keys(load("reference_train_neg.npy"), manifest["n_nodes"])
        training_keys = pair_keys(neg, manifest["n_nodes"])
        degrees = load("train_degrees.npy").astype(float)
        for name, (test_positive, test_negative) in evaluation_sets(a.splits).items():
            ps = scores(decoder, z, test_positive, a.pair_batch)
            ns = scores(decoder, z, test_negative, a.pair_batch)
            np.save(a.out / f"{name}_pos_scores.npy", ps)
            np.save(a.out / f"{name}_neg_scores.npy", ns)
            value = metrics(ps, ns)
            value["degree_product_auroc"] = metrics(
                degrees[test_positive].prod(axis=1), degrees[test_negative].prod(axis=1)
            )["auroc"]
            value["training_negative_overlap"] = int(np.intersect1d(
                training_keys, pair_keys(test_negative, manifest["n_nodes"])).size)
            value["reference_training_negative_overlap"] = int(np.intersect1d(
                reference_keys, pair_keys(test_negative, manifest["n_nodes"])).size)
            value["clean_for_all_training_arms"] = value["reference_training_negative_overlap"] == 0
            evaluation[name] = value
        # Post-hoc cosine diagnostic; not a separately trained model.
        unit_z = torch.nn.functional.normalize(z, dim=1)
        dot_decoder = Decoder(a.hidden, "dot").to(device)
        cosine_pos = scores(dot_decoder, unit_z, load("test_pos.npy"), a.pair_batch)
        cosine = {
            mode: metrics(
                cosine_pos,
                scores(dot_decoder, unit_z, load(f"{mode}_test_neg.npy"), a.pair_batch),
            )
            for mode in MODES
        }
        norm = z.norm(dim=1).cpu().numpy()
        rho = spearmanr(norm, load("train_degrees.npy")).statistic
    result = dict(
        config=config,
        selected_epoch=int(ckpt["epoch"]),
        best_validation_auroc=best,
        test=evaluation,
        cosine_diagnostic=cosine,
        norm_degree_spearman=float(rho) if np.isfinite(rho) else None,
        history=history,
    )
    (a.out / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(evaluation, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lise-results", type=Path, help="Historical CSV folder, default DATA/results")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "prepare", "train"), default="all")
    parser.add_argument("--splits", type=Path, help="Default: DATA/degree_comparison_v7")
    parser.add_argument("--results", type=Path, help="Default: timestamped run under /home/renku/work/data/results_GCD")
    parser.add_argument(
        "--features", type=Path, help="Default: DATA/pubmedbert_embeddings.npy"
    )
    parser.add_argument("--n-nodes", type=int, default=4267)
    parser.add_argument("--n-bins", type=int, default=20)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allocate scarce pairs jointly; keep the same positive subset in ALL arms.",
    )
    parser.add_argument("--train-neg", choices=("all",) + TRAIN_MODES, default="all")
    parser.add_argument("--selection", choices=("final", "matched_validation"), default="final",
                        help="Final epoch matches the inspected original script; apply consistently to all arms.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--pair-batch", type=int, default=16384)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--decoder", choices=("dot", "mlp"), default="dot")
    parser.add_argument("--symmetrise", action="store_true")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct.")
    if args.n_nodes < 2 or args.n_bins < 1:
        parser.error("Require at least two nodes and one degree bin.")
    if min(args.epochs, args.eval_every, args.pair_batch, args.hidden) < 1:
        parser.error(
            "Epochs, intervals, batch size and hidden dimension must be positive."
        )
    if not 0 <= args.dropout < 1 or args.lr <= 0:
        parser.error("Require 0 <= dropout < 1 and lr > 0.")

    args.data_dir = args.data_dir.resolve()
    splits = args.splits or args.data_dir / "degree_comparison_v7"
    results = args.results or default_results_dir()
    features = args.features or args.data_dir / "pubmedbert_embeddings.npy"
    source = args.data_dir / "frozen_r5"

    if args.stage in ("all", "prepare"):
        if splits.exists():
            # Reuse only a matching, unchanged split recipe and source data.
            manifest = json.loads((splits / "manifest.json").read_text())
            expected = dict(
                protocol="degree_comparison_v7",
                seed=args.split_seed,
                n_nodes=args.n_nodes,
                n_bins_requested=args.n_bins,
                allow_partial=args.allow_partial,
            )
            if any(manifest.get(k) != v for k, v in expected.items()):
                raise ValueError(
                    "Existing split recipe differs; choose a new --splits directory."
                )
            for name, digest in manifest["sha256"].items():
                if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
                    raise ValueError(
                        f"Source changed: {name}; choose a new --splits directory."
                    )
            print(f"Reusing matching splits: {splits}", flush=True)
        else:
            build(
                source,
                splits,
                args.n_nodes,
                args.n_bins,
                args.split_seed,
                args.allow_partial,
            )
    if args.stage == "prepare":
        return

    manifest = json.loads((splits / "manifest.json").read_text())
    if manifest["protocol"] != "degree_comparison_v7":
        raise ValueError("Prepare fresh v7 splits; earlier splits lack historical holdout exclusions.")
    for name, digest in manifest["sha256"].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed: {name}. Prepare a fresh benchmark.")

    modes = TRAIN_MODES if args.train_neg == "all" else (args.train_neg,)
    jobs = []
    for mode in modes:
        for seed in args.seeds:
            jobs.append(
                argparse.Namespace(
                    splits=splits,
                    features=features,
                    out=results / f"{mode}_{features.stem}_seed{seed}",
                    train_neg=mode,
                    selection=args.selection,
                    seed=seed,
                    epochs=args.epochs,
                    eval_every=args.eval_every,
                    pair_batch=args.pair_batch,
                    hidden=args.hidden,
                    dropout=args.dropout,
                    lr=args.lr,
                    decoder=args.decoder,
                    symmetrise=args.symmetrise,
                    device=args.device,
                )
            )
    if results.exists() and any(results.iterdir()):
        raise FileExistsError(f"Run outputs already exist in {results}. Choose a fresh --results folder.")
    if not features.is_file():
        raise FileNotFoundError(f"Missing embeddings: {features}")

    results.mkdir(parents=True, exist_ok=True)
    # Preserve coverage/source provenance alongside the model results.
    (results / "split_manifest.json").write_text((splits / "manifest.json").read_text())
    completed = {mode: [] for mode in modes}
    for job in jobs:
        print(f"\nTraining {job.train_neg}, seed {job.seed}", flush=True)
        completed[job.train_neg].append(run(job))
    print("\nTrain sampler | Test sampler | AUROC mean | SD across model seeds")
    summary = []
    for mode, runs in completed.items():
        for test_mode in runs[0]["test"]:
            auc = np.array([r["test"][test_mode]["auroc"] for r in runs])
            sd = f"{auc.std(ddof=1):.4f}" if len(auc) > 1 else "n/a (one seed)"
            print(f"{mode} | {test_mode} | {auc.mean():.4f} | {sd}")
            ap = np.array([r["test"][test_mode]["average_precision"] for r in runs])
            summary.append(dict(
                train_sampler=mode, test_sampler=test_mode, n_seeds=len(runs),
                auroc_mean=float(auc.mean()),
                auroc_sd=float(auc.std(ddof=1)) if len(runs) > 1 else None,
                average_precision_mean=float(ap.mean()),
                average_precision_sd=float(ap.std(ddof=1)) if len(runs) > 1 else None,
                n_positive=runs[0]["test"][test_mode]["n_positive"],
                n_negative=runs[0]["test"][test_mode]["n_negative"],
                positive_fraction=runs[0]["test"][test_mode]["positive_fraction"],
                selection=args.selection,
                training_negative_overlap=runs[0]["test"][test_mode]["training_negative_overlap"],
                clean_for_all_training_arms=runs[0]["test"][test_mode]["clean_for_all_training_arms"],
            ))
    with (results / "comparison_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (results / "comparison_summary.json").write_text(
        json.dumps(dict(seeds=args.seeds, splits=str(splits.resolve()), rows=summary),
                   indent=2, allow_nan=False) + "\n"
    )
    # Pair seeds against the full-data reference on each identical benchmark.
    if "full_frozen_reference" in completed:
        paired = []
        for mode, runs in completed.items():
            if mode == "full_frozen_reference":
                continue
            for benchmark in runs[0]["test"]:
                for metric in ("auroc", "average_precision"):
                    delta = np.array([
                        r["test"][benchmark][metric] - ref["test"][benchmark][metric]
                        for r, ref in zip(runs, completed["full_frozen_reference"])
                    ])
                    paired.append(dict(train_sampler=mode, benchmark=benchmark,
                        metric=metric, n_seeds=len(delta), mean_delta=float(delta.mean()),
                        sd_delta=float(delta.std(ddof=1)) if len(delta) > 1 else None,
                        clean_for_all_training_arms=runs[0]["test"][benchmark]["clean_for_all_training_arms"]))
        if paired:
            with (results / "paired_differences_vs_reference.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(paired[0]))
                writer.writeheader()
                writer.writerows(paired)
    report(results, args.lise_results or args.data_dir / "results", results.parent)
    print(f"Finished. Model outputs: {results.resolve()}", flush=True)


if __name__ == "__main__":

    # Run button reaches here only when a new training run is needed.
    # Interrupted training is not resumed.
    # Explicit CLI arguments bypass these defaults.
    if len(sys.argv) == 1:
        project_dir = Path(__file__).resolve().parent
        results_dir = default_results_dir()
        print(f"Full experiment: 20 models, 400 epochs each. Results: {results_dir}", flush=True)
        sys.argv.extend([
            "--data-dir", str(DATA), "--lise-results", str(LISE_RESULTS),
            "--splits", str(project_dir / "degree_comparison_v7"),
            "--results", str(results_dir),
            "--n-bins", "20",
            "--allow-partial",
            "--stage", "all",
            "--train-neg", "all",
            "--seeds", "0", "1", "2", "3", "4",
            "--epochs", "400",
            "--eval-every", "10",
        ])

    main()
