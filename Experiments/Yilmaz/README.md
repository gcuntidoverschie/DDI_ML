# Do DDI rankings survive a change in drug representation?

This experiment adapts Algorithms 1 and 2 of [Yılmaz et al. (2025)](https://doi.org/10.1073/pnas.2416646122) to Lise Lefebvre's frozen ogbl-ddi study (Table 1, sections 3.5 and 4, Table 4 and section 7). It isolates training and evaluation effects. No GCN training, embeddings or new test draws are required.

## Run from the extracted directory

Use Python 3.10+ in your Renku environment. The full graph uses dense 4267 by 4267 work arrays and large training matrices. Allow several GB of RAM. Use a fresh output path for each run.

```bash
python -m pip install -r requirements.txt
python -m unittest test_yilmaz_ddi
python yilmaz_ddi.py --demo --out synthetic_check --seeds 0
python yilmaz_ddi.py --data-dir /home/renku/work/data \
  --out /home/renku/work/data/results_GCD/yilmaz_v1 --seeds 0 1 2 3 4
```

The demo uses synthetic panels with arbitrary labels for testing only. To export new training negatives for a separate GCN experiment, add --save-negatives. Keep its training graph, initializations, features, training duration and decoder fixed across arms. The saved negatives are static within seed.

## Inputs and comparability

The loader checks frozen_r5 under the provided directory or uses the directory directly. Supply integer N by 2 or 2 by N .npy arrays with zero-based drug IDs. The included example JSON lists the eight logical names and illustrative filenames. If needed, edit it and add --files example_files.json. Relative paths resolve under frozen_r5. Automatic lookup stops on missing or ambiguous names. Use the original arrays, especially for random and matched. The script cannot infer provenance from counts. It never generates missing test pairs. Only use --custom --nodes N for a different dataset.

By default every model uses the same 133,117 positives against 133,117 random, 810 degree-matched and 811 CRESCENDDI negatives, following section 3.5. Matched refers to matching CRESCENDDI degrees. Sections describing positive subsampling (including Fig. 2) can yield different values. For exact subsets, use --indices DIR containing random.npy, matched.npy and/or cres.npy with original zero-based row indices into test positives. Missing index files mean all positives. Compare weights.csv pair hashes across runs. Row counts alone cannot establish an exact replication.

## Read the results

1. In sampling.csv compare endpoint_tv (total variation between the positive and negative frequencies of individual drugs) and degree_ks (maximum CDF gap for training degrees at edge endpoints). Smaller is closer. Algorithm 2 draws up to ceil(degree/2) nonedges per drug, sampling partners proportional to training degree without replacement. Node order is shuffled. Dense hubs can exhaust their options. We report unmet quotas and fill any overall shortfall from unused eligible pairs proportional to degree product. Excess pairs are randomly trimmed. All positive splits, all CRES pairs and both other test panels are forbidden. No validation tuning takes place.
2. In summary.csv first compare uniform and balanced training under ordinary evaluation within each panel. Compare degree and additive identity logistic models using mean_abs_auc_minus_half. An AUROC of 0.33 still indicates strong reverse ranking. A tiny coefficient can retain a useful ranking. Check the sampler diagnostics as well. The fixed log degree product and common-neighbour count require no training. Degree features use sorted log(1+d) from training positives only. The identity model fits one additive coefficient per drug and cannot memorize arbitrary pair interactions.
3. Compare degree_plus_cn with degree within each setting. A gain suggests incremental ranking information from shared neighbours conditional on this particular degree model. It cannot establish biological mechanism or exclude nonlinear degree effects. This is a feature ablation, not exact common-neighbour matching.
4. Hold the fitted scores fixed and compare ordinary with node_weighted. Algorithm 1 is adapted to undirected pairs by scaling each edge by the geometric mean of the two target/current endpoint mass ratios. The best L2 iterate targets uniform mass over drugs present separately in each class, preserving class totals. This class-wise extension keeps prevalence fixed. It cannot make absent drugs appear. Inspect residual tv_after, effective_pairs and max_share in weights.csv. Sparse stars can make uniformity impossible. The endpoint_tv in metrics.csv measures remaining cross-class drug imbalance. Identity effects can persist. A drug-disjoint GCN experiment would address a separate question.
5. metrics.csv has per-seed AUROC and non-interpolated average precision. AP depends strongly on prevalence, especially with all positives against 810 or 811 negatives. Compare AP within panel and positive subset only. Summary SD describes training randomness on fixed examples. It is not a confidence interval. These controls do not test embedding geometry. CRESCENDDI labels are event-derived controls and random nonedges can include unknown interactions.

## Optional existing GCN scores

Run with --evaluate-only to export evaluation NPZ files and fixed baselines without fitting. Score each exported pair in order with a frozen checkpoint, higher meaning more likely positive. Epoch-level AUROCs alone cannot be reweighted. Example for one checkpoint, with predict supplied by your inference code:

```python
import numpy as np
from pathlib import Path
bundle = {}
for panel in ("random", "matched", "cres"):
    with np.load(Path("export") / (panel + "_evaluation.npz")) as f:
        bundle[panel+"_pairs"] = f["pairs"]
        bundle[panel+"_labels"] = f["labels"]
        bundle[panel+"_scores"] = np.asarray(predict(f["pairs"])).reshape(-1)
np.savez("gcn_seed0.npz", **bundle)
```

Use the same inputs and indices with --evaluate-only --scores gcn_seed0.npz --out rescored. The script checks pair order and labels. It cannot verify checkpoint training provenance. External file stems identify separate models. The manifest records input hashes and command options.

## Automatic comparison reports

Open comparison.md first. The benchmark run presents Tables 4–6 from Lefebvre alongside current controls, then compares the degree-only model to A (same test pairs) and Table 4 (historical). Custom and demo runs suppress published comparisons. The script leaves historical deltas blank for models without a directly mapped comparator, including external predictions. An evaluation-only run omits fitted arms.

Use comparison.csv for one row per model, training regime and evaluation method. Delta AUROC equals current minus reference. Gap reduction equals |reference mean AUROC − 0.5| minus |current mean AUROC − 0.5|. Range reduction equals reference range minus current range. Positive reductions indicate a smaller gap or range. The separate mean_seed_abs_auc_minus_half averages absolute deviations before pooling seeds to detect reversals. Historical SD is reported only when available. The historical values are included for context and do not verify dataset identity.
