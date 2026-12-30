# Weak weighting with five evaluation bins

Use Python 3.11 with the existing experiment dependencies. From this directory in Renku run

```bash
python -m unittest -v
python hybrid_controls.py --data-dir /home/renku/work/data --files frozen_r5_files.json --n-bins 20 --allow-partial --seeds 0 1 2 3 4 --out /home/renku/work/data/results_GCD/hybrid_v2_joint5_coverage
```

Choose a fresh output directory for every run. For a small synthetic check use
`python hybrid_controls.py --demo --allow-partial --out demo_joint5`.
Old aggregate reports lack pair scores, so use a new run to generate the diagnostics.

## Reading the results

Training still uses 20 bins. Evaluation uses five quantile bins of log(1 + degree) across all drugs in the positive training graph. Tied degrees stay together. Duplicate thresholds can reduce the number of occupied bins. See manifest.json under joint5. Bin IDs start at 1. Each unordered pair belongs to one of 15 cells.

- joint5_comparison.csv averages each diagnostic across seeds. Start with cres_val before comparing random, matched and cres. Compare with lambda_validation.csv or lambda_comparison.csv using panel, model, arm, strength and evaluation.
- joint5_runs.csv contains each seed. Fixed heuristics appear once per test panel and evaluation mode with seed -1 and blank strength.
- joint5_bins.csv lists every cell, counts, comparison mass, AUROC and absolute distance from 0.5. Empty or single-class cells and cells without positive comparison mass have blank metrics. Coverage measures the fraction of each class in eligible cells by count.
- Standard comparisons use mass equal to positives times negatives. Node-weighted comparisons use the product of the two class weight sums in the cell, preserving the original panel weights.
- within_auc averages cell AUROCs by comparison mass. mean_abs_gap averages absolute distances from 0.5 using the same mass. Opposite directions can cancel in the first measure. Macro versions give each eligible cell equal influence. SD describes variation over training draws only.

Check counts and coverage first. Sparse cells can inflate absolute gaps even under chance ranking, especially in the macro average. Within-cell comparisons exclude all cross-cell comparisons. They cannot establish that degree information has disappeared. No new training or model selection rule uses these results.

## Extension 5 — evaluation coverage

Start with joint5_coverage.csv. Compare min_per_class 1 (original) and 20 (sensitivity check) for the same panel and evaluation mode. The threshold applies to raw counts of each class, and each class also needs positive weight. No training observations are removed by these checks.

* joint5_coverage.csv reports class counts, distinct drugs and retained fractions relative to the supplied evaluation panel. Weight coverage sums the retained weights relative to each class total. Comparison mass share divides eligible within-cell comparison mass by all possible positive-negative comparison mass, including across cells. A value below 1 is expected even with full pair coverage.
* joint5_profiles.csv compares included and excluded pairs. Degree means and medians use raw training degrees and unweighted counts. A drug can occur in both subsets. ESS describes weight concentration within each subset.
* joint5_support.csv includes all 15 cells. Low and high absolute differences are mean absolute differences in raw degree between lower endpoints and between higher endpoints of positive and negative pairs. Each comparison receives the product of its two panel weights. Standard weights equal one. The overview averages these differences by comparison mass. Every retained positive is compared with every negative in its cell, so the negative count gives its comparison frequency. There is no individual matching step.
* joint5_sensitivity.csv compares the original and stricter rules for every model and configuration. Blank AUROCs mean no eligible comparisons. Approximate 95% Student t intervals describe the mean over independent training seeds conditional on the fixed data, subset and evaluation weights. They are unadjusted, can extend outside metric bounds and are omitted for single runs including fixed heuristics. They do not quantify uncertainty from sampling different drugs or test examples. Treat small cells and five-seed intervals cautiously.

The original coverage.csv concerns training sampling only. The new reports use the joint5_ prefix. No permutation test or matching tolerance is applied.

## CSV column order fix

The joint-bin writer uses a single explicit header across all batches. The pipeline test checks all arm and seed identifiers against the independent run table and verifies eligible cell counts for the stricter threshold.

To recover an older run, use a fresh output directory and the original, unedited CSVs.

```bash
python repair_joint5.py /home/renku/work/data/results_GCD/hybrid_v2_joint5_coverage /home/renku/work/data/results_GCD/joint5_repaired
```

This reads joint5_bins.csv and joint5_runs.csv and produces corrected joint5_bins.csv and joint5_sensitivity.csv. All original files stay intact.
