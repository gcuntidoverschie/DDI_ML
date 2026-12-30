# Training bin sensitivity for drug interaction prediction

Run bin_sweep.py from this directory. The original hybrid_controls.py entry point remains available for reproducing the earlier single-grid, eleven-strength experiment.

## Running on Renku

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python bin_sweep.py --out /home/renku/work/data/results_GCD/hybrid_bin_sensitivity
```

The default uses frozen_r5 under /home/renku/work/data, the bundled JSON mapping and seeds 0–4. For a small synthetic check use `python bin_sweep.py --demo --seeds 0 --out demo_bins`. For one design only append `--design variable` or `--design fixed` and choose a fresh output path.

A full run fits 7 grids × 7 strengths × 4 strategies × 3 models × 5 seeds × 2 designs = 5,880 models. Fixed heuristics require no training. Expect substantial runtime and storage. Training negatives are only saved with --save-negatives. Resume by repeating the same command with --resume. It verifies the saved inputs and settings, skips completed grids and moves incomplete grids aside before restarting them. It does not resume individual fits. Keep the same code and environment.

## Design

Training bins are 1, 5, 10, 15, 20, 30 and 40. One bin removes the joint degree restrictions. Strategies C and D still exclude zero-degree endpoints, and D samples by degree product. These controls can differ from uniform and Yılmaz sampling. Training strength (λ) takes 0, 0.01, 0.05, 0.10, 0.25, 0.50 and 1. The four sampling strategies, evaluation panels, classifiers and five evaluation bins remain unchanged.

Variable retention keeps the maximum available matches per training cell. Each grid shares positives across strategies. Even the two non-binned samplers can change across grids because the fitting subset and number of negatives can change.

Fixed retention uses the intersection of the seven variable positive subsets. It is feasible for every grid but can be smaller and more selective than a maximum common subset. All training positives still contribute to graph features. Fixed uniform and Yılmaz fits repeat across grids as a consistency check. They are not independent replications.

## Reading the sweep

Start with retention.csv at the output root. Then open comparison/training_bin_comparison.xlsx. Corresponding descriptive CSV tables are in comparison/. Each design/bins_NN folder contains its own full experiment reports.

- Retention and Degree profiles show the retained fraction, saturated cells and the degree composition of omitted observations. In a saturated cell both matched samplers must take every candidate.
- Balance reports means over seeds. Reference TV compares weighted degree combinations on the same 50-bin quantile grid throughout. Own-grid TV uses the sampler's bins and can be zero by construction. Ties can leave fewer occupied bins. ESS shares are fractions of the retained class.
- Review Validation before Test. Test uses the stricter minimum of 20 per class for both within-bin columns. Sensitivity uses one. Missing values indicate insufficient support. Reference a result as Variable-20-R138 or Fixed-20-R138. Unused strengths leave gaps in the original ID sequence.
- Heatmaps show standard CRESCENDDI test diagnostics and training balance. Shading is relative to each block. Compare actual numbers between blocks. Low shortcut gaps can hide cancellation. Use the validation and within-bin columns alongside the maps.
- Detailed training coverage in fixed folders is conditional on the common subset. The root retention file reports shortages relative to the entire graph. Validation and test panels stay frozen. Existing test results are exploratory.

## Single-grid reference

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

The single-grid example uses 20 training bins. Evaluation uses five quantile bins of log(1 + degree) across all drugs in the positive training graph. Tied degrees stay together. Duplicate thresholds can reduce the number of occupied bins. See manifest.json under joint5. Bin IDs start at 1. Each unordered pair belongs to one of 15 cells.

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

## Numbered reporting

The full_names folder contains 13 files. All numbered reports use descriptive labels and the heading `Training strength (λ)`. Result IDs remain stable. Existing files from earlier exports are left intact.

Install the dependencies with `python -m pip install -r requirements.txt`. New experiments automatically create numbered_reports/full_names. The original files remain available. The original --report-only option still refreshes the baseline only.

To build the new tables from existing results without fitting models, run the following from the code directory. Omit --repaired if the corrected joint5_sensitivity.csv is already in the results folder. Use a new destination to preserve earlier reports.

```bash
python numbered_reports.py /home/renku/work/data/results_GCD/hybrid_v2_joint5_coverage /home/renku/work/data/results_GCD/numbered_reports --repaired /home/renku/work/data/results_GCD/joint5_repaired
```

The required inputs are lambda_comparison.csv, lambda_validation.csv, heuristics.csv, weighted/heuristics.csv, joint5_coverage.csv and the corrected joint5_sensitivity.csv from the same experiment. An inconsistent eligibility count stops the export.

The folder includes a filterable Excel workbook with a guide, the six tables, and test subsets by model and population. CSV keeps the original numeric precision. Markdown and Excel display four decimal places. Use the result ID and evaluation column together, for example R138, Within-bin.

The main order is strategy A–D, increasing training strength, models degree, identity, degree plus common neighbours, then random, matched and CRESCENDDI. In the eleven-strength reference, R001–R396 use the 20-per-class rule. S001–S396 repeat the same configurations at one per class. V001–V132 cover validation and H001–H006 cover the two fixed heuristics. The minimum applies only to within-bin scores. The shortcut and increment tables include test, sensitivity and validation rows with the source IDs. The degree reference ID in the increment table identifies the model subtracted from the combined model.
