# Hybrid v2 • Weak node weighting

The experiment compares equal weighting of training pairs with increasingly strong corrections for unequal drug representation.

Each arm draws negatives once per seed. All eleven fits of each classifier share the same pairs. Full weights average one within each class. The applied weight is (1 − λ) + λ × full_weight. For a pair with full weight 9, λ = 0.025 gives a weight of 1.2, while λ = 0.25 gives 3. The maximum stays at 100 updates for every λ.

## Why test smaller steps?

In the previous run, the degree-only ranking in arm D had already changed at λ = 0.25. Smaller steps help identify how early the change occurs and whether the identity probe moves closer to chance first.

The grid covers 0, 0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75 and 1. The four arms are uniform sampling (A), Yılmaz sampling (B), degree-bin matching (C) and hybrid sampling (D). Only the training weights vary with λ. The evaluation weights stay fixed across all fits.

After validation, open lambda_overview.md to compare the three probes against training ESS and joint bin TV. The CSV includes means and sample standard deviations across seeds. In lambda_comparison.csv and lambda_validation.csv, columns ending in _vs_0_25 use the previous weakest nonzero setting as the reference. A positive gap reduction means the absolute distance to chance fell. Changes in AUROC and AP are new minus reference.

The grid can narrow down where a change occurs. It cannot locate an exact threshold between two values. Treat the test results as exploratory evidence since the original test results motivated this follow-up.

## Run in a Renku terminal

Use Python 3.10 or later. Start in this extracted directory. Check the environment with python --version. If dependencies are missing, use python -m pip install -r requirements.txt in your project environment. Pick a fresh output directory.

```bash
python -m unittest -v
python hybrid_controls.py --demo --allow-partial --out demo_weak
python hybrid_controls.py --data-dir /home/renku/work/data \
  --files frozen_r5_files.json --n-bins 20 --allow-partial \
  --seeds 0 1 2 3 4 --out /home/renku/work/data/results_GCD/hybrid_v2_weak
```

The demo uses invented examples. The five-seed experiment has four samplers, three logistic classifiers, eleven strengths and five seeds, giving 660 fits. The two fixed heuristics have no fitted parameters. All features use the original positive training graph. With partial matching all arms share the retained supervised positives. Check coverage.csv for excluded pairs.

## Reading the output

1. Start with lambda_validation.md. The validation set uses ogb_val_pos.npy and cres_val.npy. Validation, test and training weights are computed separately. No strength is selected automatically. To choose a setting, define the research objective and select λ using validation before viewing test results. CRESCENDDI validation may not generalise to the other two panels.
2. In lambda_balance.csv, check positive and negative effective sample sizes, their fractions of the original counts, maximum weights, endpoint TV, joint bin TV, degree KS and degree-product KS. Lower distances indicate closer weighted distributions. Even exact matching of counts can leave unequal weighted mass. ESS describes concentration, not independent observations.
3. In lambda_comparison.md, compare strengths within an arm, model, test population and evaluation method. CSV tables give paired differences against both endpoints and sample SD across draws. Positive gap reduction means a smaller mean absolute distance from 0.5. A high AUROC for degree plus common neighbours shows that topology ranks the pairs. It does not prove a biological mechanism or a shortcut. A near-chance score alone cannot exclude other forms of dependence.
4. lambda_metrics.csv holds all 3,960 fitted test scores. lambda_validation_metrics.csv holds 1,320 validation scores. lambda_fits.csv contains coefficients and iteration counts. lambda_degree_groups.csv uses ordinary evaluation and groups by the lower endpoint degree using training tertiles. Blank scores mean one class is absent. Check counts before interpreting small groups.
5. The old all_configurations.csv and training_comparison files still cover only the two endpoints. The root folder uses λ = 0 and weighted_training uses λ = 1. Intermediate folders use three decimals, for example lambda_0.025 and lambda_0.250. Each weighted subfolder changes evaluation only. Fixed heuristics repeat for reference. Compare historical scores only under ordinary evaluation. The report-only option refreshes historical tables only.

## Share the compact results

Run inside the output directory.

```bash
python -m zipfile -c weak_results.zip lambda_*.csv lambda_*.md manifest.json coverage.csv sampling.csv weights.csv training_weights.csv heuristics.csv baseline_comparison.csv
```
