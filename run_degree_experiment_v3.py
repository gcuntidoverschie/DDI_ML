#!/usr/bin/env python3
"""Run the DDI degree-shortcut experiment (v3: Run-button preparation defaults).

Dependencies: numpy scipy scikit-learn torch torch-geometric
Input: DATA/frozen_r5/{ogb_{train,val,test}_pos,cres_{train,val,test}}.npy
       DATA/pubmedbert_embeddings.npy (rows in OGB node order)

Example:
  python run_degree_experiment_v3.py --data-dir /home/renku/work/data
  python run_degree_experiment_v3.py --data-dir /path/to/data --seeds 0 1 2 3 4

Paper: Aiyappa et al., arXiv:2405.14985, Algorithm 1.
Degree-weighted sampling adapts that algorithm using training-only degrees.
Positive-bin matching is an additional control, not the paper's algorithm.
Matching bins does not remove every degree or node-identity shortcut.
V2 reserves matched negatives jointly across splits. With --allow-partial,
scarce pairs are allocated in proportion to each split's positive counts.
All arms use the same retained positives; results describe that subset.
Default graph direction matches the original repository; --symmetrise is
an explicit ablation to apply consistently across all sampling arms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ks_2samp, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.nn import GCNConv

MODES = ("uniform", "degree_weighted", "positive_matched")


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
    arrays = [canonical_pairs(np.load(f, allow_pickle=False), n_nodes) for f in files]
    original = dict(zip(("train", "val", "test"), arrays[:3]))
    all_pos = np.concatenate(arrays[:3])
    canonical_pairs(all_pos, n_nodes)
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
    pool = NegativePool(
        n_nodes, pair_keys(np.concatenate(arrays), n_nodes), degrees, bins
    )
    rng = np.random.default_rng(seed)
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
    diagnostics = {
        mode: {
            s: audit(positive[s], negative[mode][s], degrees, bins)
            for s in ("train", "val", "test")
        }
        for mode in MODES
    }
    baselines = degree_baselines(positive, negative, degrees)
    manifest = dict(
        protocol="degree_control_v2",
        seed=seed,
        n_nodes=n_nodes,
        n_bins_requested=n_bins,
        log_degree_cuts=cuts.tolist(),
        degree_source="original training positives only",
        allow_partial=allow_partial,
        coverage=coverage,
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
    # Keep the full training graph even if matching reduces supervision.
    np.save(output / "message_passing_train_pos.npy", original["train"])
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
    """Select by matched validation AUROC, then evaluate all test arms."""
    if a.epochs < 1 or a.eval_every < 1 or a.pair_batch < 1:
        raise ValueError("epochs, eval-every and pair-batch must be positive.")
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite {a.out}.")
    manifest_path = a.splits / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["protocol"] != "degree_control_v2":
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
    pos, neg = (load("train_pos.npy"), load(f"{a.train_neg}_train_neg.npy"))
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
        selection="max positive_matched validation AUROC; earliest tie",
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
    ckpt = torch.load(a.out / "best.pt", map_location=device, weights_only=True)
    encoder.load_state_dict(ckpt["encoder"])
    decoder.load_state_dict(ckpt["decoder"])
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        z = encoder(x, edge_index)
        test_pos = scores(decoder, z, load("test_pos.npy"), a.pair_batch)
        np.save(a.out / "test_pos_scores.npy", test_pos)
        evaluation = {}
        for mode in MODES:
            test_neg = scores(decoder, z, load(f"{mode}_test_neg.npy"), a.pair_batch)
            np.save(a.out / f"{mode}_test_neg_scores.npy", test_neg)
            evaluation[mode] = metrics(test_pos, test_neg)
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
        selected_epoch=best_epoch,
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
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "prepare", "train"), default="all")
    parser.add_argument("--splits", type=Path, help="Default: DATA/degree_control_v2")
    parser.add_argument("--results", type=Path, help="Default: DATA/results_degree_v2")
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
    parser.add_argument("--train-neg", choices=("all",) + MODES, default="all")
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
    splits = args.splits or args.data_dir / "degree_control_v2"
    results = args.results or args.data_dir / "results_degree_v2"
    features = args.features or args.data_dir / "pubmedbert_embeddings.npy"
    source = args.data_dir / "frozen_r5"

    if args.stage in ("all", "prepare"):
        if splits.exists():
            # Reuse only a matching, unchanged split recipe and source data.
            manifest = json.loads((splits / "manifest.json").read_text())
            expected = dict(
                protocol="degree_control_v2",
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

    modes = MODES if args.train_neg == "all" else (args.train_neg,)
    jobs = []
    for mode in modes:
        for seed in args.seeds:
            jobs.append(
                argparse.Namespace(
                    splits=splits,
                    features=features,
                    out=results / f"{mode}_{features.stem}_seed{seed}",
                    train_neg=mode,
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
    existing = [str(job.out) for job in jobs if job.out.exists()]
    if existing:
        raise FileExistsError(
            "Choose a fresh --results directory; outputs already exist: "
            + ", ".join(existing)
        )
    if not features.is_file():
        raise FileNotFoundError(f"Missing embeddings: {features}")

    completed = {mode: [] for mode in modes}
    for job in jobs:
        print(f"\nTraining {job.train_neg}, seed {job.seed}", flush=True)
        completed[job.train_neg].append(run(job))
    print("\nTrain sampler | Test sampler | AUROC mean | SD across model seeds")
    for mode, runs in completed.items():
        for test_mode in MODES:
            auc = np.array([r["test"][test_mode]["auroc"] for r in runs])
            sd = f"{auc.std(ddof=1):.4f}" if len(auc) > 1 else "n/a (one seed)"
            print(f"{mode} | {test_mode} | {auc.mean():.4f} | {sd}")


if __name__ == "__main__":
    import sys

    # No arguments (Run button): prepare data beside this script.
    # Explicit arguments retain the existing command-line behavior.
    if len(sys.argv) == 1:
        project_dir = Path(__file__).resolve().parent
        sys.argv.extend([
            "--data-dir", "/home/renku/work/data",
            "--splits", str(project_dir / "degree_control_v2"),
            "--n-bins", "20",
            "--allow-partial",
            "--stage", "prepare",
        ])

    main()
