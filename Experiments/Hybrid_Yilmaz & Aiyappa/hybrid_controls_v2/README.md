## New baseline tables

New runs write baseline_comparison.md and baseline_comparison.csv with a separate table for each fitted predictor. Standard frozen runs include Lise’s Table 4 degree-only AUROCs as a historical reference in each section. The two fixed controls are repeated for convenience. Only the four fitted rows vary by section. Historical figures are omitted for demo, custom and explicit index runs.

baseline_deltas.csv contains mean AUROC minus each reference and reference distance from 0.5 minus mean absolute per-seed distance from 0.5. Interpret distance as a shortcut diagnostic, not predictive accuracy. Deltas against Lise’s rounded values are descriptive. Check coverage and protocol differences before drawing conclusions.

To add the tables to an existing completed hybrid_controls run, use the new script with the old results folder. Only manifest.json and metrics.csv are required. This regenerates only the three baseline files and leaves all previous experiment outputs intact.

```bash
python hybrid_controls.py --report-only /home/renku/work/data/results_GCD/hybrid_controls_v1
```

# Four DDI samplers with five graph-based predictors

Run from this extracted folder with Python 3.10+. No torch or embeddings required.
Use a fresh output directory each time. Allow several GB of memory for the full graph.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_hybrid_controls
python hybrid_controls.py --demo --allow-partial --out synthetic_check
python hybrid_controls.py --data-dir /home/renku/work/data \
  --files frozen_r5_files.json --n-bins 20 --allow-partial \
  --seeds 0 1 2 3 4 --out /home/renku/work/data/results_GCD/hybrid_controls_v2
```

The demo only checks the pipeline. For real data confirm the eight filenames in frozen_r5_files.json. Names resolve inside frozen_r5 if present. The map uses the previously reported Renku filenames for random and matched. The script checks counts, IDs, duplicate undirected edges and forbidden overlap. Inputs remain unchanged. The optional --save-negatives writes one N by 2 int64 array per arm and seed (up to about 341 MB for 20 draws). Add --indices DIR only when you have all three original positive row-index arrays random.npy, matched.npy and cres.npy. Use --custom --nodes N for other datasets.

## Protocol

All four arms fit three logistic models on identical sampled pairs using the same full positive training graph for feature computation. Training is balanced one to one. Ordinary AUROC and average precision use all original test positives by default, paired with each of the original random, degree-matched and CRESCENDDI negative panels. No test generation, node weighting, hyperparameter tuning, GCN or PubMedBERT. The arm letters here differ from the earlier Yılmaz factorial experiment.

- A draws unique eligible nonedges uniformly.
- B uses the attached Yılmaz adaptation of Algorithm 2, with shuffled node quotas, degree-weighted partners, shortage handling and trimming. Reference https://doi.org/10.1073/pnas.2416646122
- C uses v7 quantiles of log(1+degree), preserving ties. It samples uniformly within each unordered positive bin combination.
- D uses C's quotas and samples without replacement with weights d_i times d_j inside each bin combination. This proposed hybrid differs from the node quota loop in B. If all candidates are used, C and D necessarily select the same pairs there. If products are equal within a bin, weighting cannot change the sampling distribution.

The common exclusion mask follows the uploaded Yılmaz script. All positive splits, CRES splits, random test and matched test pairs, self-pairs and reverse duplicates are excluded. Historical random training and validation negatives are unused and are not separately excluded as they were in v7. C and D require nonzero degrees at both endpoints. A retains the original uniform support. Training pairs may overlap between arms.

Unlike v7, quotas are for training only, as all evaluation panels are frozen. For each bin pair the shared capacity is the smaller of demand and eligible supply. Without --allow-partial the program stops on any shortage. With that flag it samples a single retained positive subset (--subset-seed 0) across every arm and seed. Original training edges still determine degrees, even those excluded from supervised fitting. A and B generate full draws and then subsample uniformly to the retained size. Thus partial results compare samplers on a common subset, and cannot be interpreted as exact replications of full-data A/B. Inspect coverage.csv before drawing conclusions. Lost high-degree strata can change the question. For a sensitivity run reduce --n-bins and change --out.

## Models and output

All three logistic models use the original solver settings (L2, C=1, lbfgs, tolerance 1e-7 and up to 500 iterations). Graph features use the original training positives even when fitting on a common subset. A convergence warning stops the run.

- degree uses the two sorted log(1+degree) values.
- degree_plus_cn adds log(1+number of shared neighbours) from the adjacency matrix times its transpose.
- identity uses sparse binary indicators for the two drug IDs. The score is an intercept plus two drug-specific coefficients. It measures additive drug effects.
- degree_product_log1p is the fixed sum of the two log degrees, equivalent in rank to (1+d_i)(1+d_j).
- common_neighbors is the fixed log(1+shared neighbours), equivalent in rank to the raw count.

Read comparison.md first. The key sampling contrast is C → D. For degree and identity, positive gap reduction means closer to chance under the selected model. For degree_plus_cn compare signed changes in AUROC and AP. Inspect cn_increment.csv to see what adding shared neighbours changes at the same seed, arm and panel. A gain alone cannot establish biological mechanism. A linear degree probe can miss nonlinear shortcuts. Compare AP within a panel because prevalence differs. SD measures variation across training draws on fixed examples, not population uncertainty.

With five seeds, fits.csv contains 60 fits and coefficient diagnostics. metrics.csv contains 180 fitted evaluations plus 6 fixed controls (arm fixed, seed -1). heuristics.csv repeats those 6 for convenience. Never count the fixed values as independent replicates. summary.csv contains 36 fitted summaries. comparison.csv contains 54 paired contrasts with mean and sample SD. Delta is second minus first. Gap reduction is the seed mean of |AUROC_first − 0.5| minus |AUROC_second − 0.5|. SD is blank for a single seed.

Check manifest.json for complete status, panel hashes and retained fraction. coverage.csv documents shortages. retained_train_indices.npy indexes original training rows. sampling.csv contains one row per seed and arm, including negative hashes, drug-frequency TV, endpoint degree KS, joint bin TV and degree-product KS. B shortage counts refer to the draw before thinning. The product KS uses raw degree products, unlike the fixed log1p control. For C and D the joint bin TV must equal zero.

To share the results, run the following inside the results directory.

```bash
python -m zipfile -c hybrid_reports.zip baseline_comparison.md baseline_comparison.csv baseline_deltas.csv comparison.md comparison.csv summary.csv metrics.csv cn_increment.csv heuristics.csv fits.csv sampling.csv coverage.csv manifest.json
```
