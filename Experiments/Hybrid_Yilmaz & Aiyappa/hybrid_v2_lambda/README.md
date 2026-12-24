# Hybrid v2 • Moderate node weighting

In the first experiment I gave every training pair the same weight. In the second I gave some pairs much more influence so that individual drugs contributed more equally. Here I check what happens in between.

For each arm and seed I draw the negatives once. I use the same positive and negative rows for all five fits of each classifier. I compute full weights separately for the two classes, each with mean one. Then I use (1 − λ) + λ × full_weight. For a pair with full weight 9, the five weights are 1, 3, 5, 7 and 9. The original maximum of 100 updates stays fixed. λ controls the final mixture, not the number of updates.

## Run in a Renku terminal

Use Python 3.10 or later. Start in this extracted directory. Check the environment with python --version. If dependencies are missing, use python -m pip install -r requirements.txt in your project environment. Pick a fresh output directory.

```bash
python -m unittest -v
python hybrid_controls.py --demo --allow-partial --out demo_lambda
python hybrid_controls.py --data-dir /home/renku/work/data \
  --files frozen_r5_files.json --n-bins 20 --allow-partial \
  --seeds 0 1 2 3 4 --out /home/renku/work/data/results_GCD/hybrid_v2_lambda
```

The demo uses invented examples. The five-seed experiment has four samplers, three logistic classifiers, five strengths and five seeds, giving 300 fits. The two fixed heuristics have no fitted parameters. I use the original positive training graph for features. With partial matching all arms share the retained supervised positives. Check coverage.csv for excluded pairs.

## How I read the output

1. I start with lambda_validation.md. This uses ogb_val_pos.npy and cres_val.npy. It is the only validation population specified here. I keep validation and test weights separate from the training weights. No strength is selected automatically. If I need a single setting, I define the research objective and choose using validation before opening test results. CRESCENDDI validation may not generalise to the other two panels.
2. In lambda_balance.csv I check positive and negative effective sample sizes, their fractions of the original counts, maximum weights, endpoint TV, joint bin TV, degree KS and degree-product KS. Lower distances indicate closer weighted distributions. Even exact matching of counts can leave unequal weighted mass. ESS describes concentration, not independent observations.
3. In lambda_comparison.md I compare strengths within an arm, model, test population and evaluation method. CSV tables give paired differences against both endpoints and sample SD across draws. Positive gap reduction means a smaller mean absolute distance from 0.5. A high AUROC for degree plus common neighbours shows that topology ranks the pairs. It does not prove a biological mechanism or a shortcut. A near-chance score alone cannot exclude other forms of dependence.
4. lambda_metrics.csv holds all 1,800 fitted test scores. lambda_validation_metrics.csv holds 600 validation scores. lambda_fits.csv contains coefficients and iteration counts. lambda_degree_groups.csv uses ordinary evaluation and groups by the lower endpoint degree using training tertiles. Blank scores mean one class is absent. Check counts before interpreting small groups.
5. The old all_configurations.csv and training_comparison files still cover only the two endpoints. The root folder uses λ = 0 and weighted_training uses λ = 1. Intermediate folders are lambda_0.25, lambda_0.50 and lambda_0.75. Each weighted subfolder changes evaluation only. Fixed heuristics repeat for reference. Compare historical scores only under ordinary evaluation. The report-only option refreshes historical tables only.

## Share the compact results

Run inside the output directory.

```bash
python -m zipfile -c lambda_results.zip lambda_*.csv lambda_*.md manifest.json coverage.csv sampling.csv weights.csv training_weights.csv heuristics.csv baseline_comparison.csv
```
