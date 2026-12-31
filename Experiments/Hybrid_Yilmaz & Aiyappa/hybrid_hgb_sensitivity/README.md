# Histogram gradient boosting sensitivity

This degree-only experiment checks how much the measured shortcut changes with model settings and training weights. It keeps the earlier frozen data, variable retention at 30 training bins, five evaluation bins and all four negative samplers. Each row uses the two sorted log(1 + degree) values from the full positive training graph. The same retained positives and sampled negatives are used for both training strengths and all tree settings within a seed and sampler.

## Renku

Extract into a new folder and commit the source files. From that folder in the remote terminal run

    source /home/renku/work/.venv/bin/activate
    python -m pip install -r requirements.txt
    python -m unittest -v
    tmux new -s hgb

In tmux run

    time bash run.sh

The launcher checks the frozen inputs and each draw against the earlier hybrid_nonlinear_lambda3 experiment.json and checkpoints in /home/renku/work/data/results_GCD. Keep that folder available. It uses the same virtual environment. Four threads are allowed by default. For a smaller CPU allocation use bash run.sh --threads 2. The launcher uses Linux flock to prevent overlapping launches. Use one process per output directory, including when running Python directly.

Detach with Ctrl+B then D. A Renku pause may stop Python. After resuming, verify no sweep.py process is active and repeat the command in the same folder. Existing checkpoints are reused when data, model code and library versions agree. Changing the source or environment can require a new output directory.

    base=/home/renku/work/data/results_GCD
    ls "$base"/hybrid_hgb_sensitivity/checkpoints/*.json | wc -l
    tail -n 10 "$base"/hybrid_hgb_sensitivity.log

Expect 648 JSON checkpoints and the final Complete message after reporting. If reporting fails, correct the reporting issue and rerun. Training checkpoints also support regenerating reports. Results are in hybrid_hgb_sensitivity/comparison under the base directory.

For synthetic data use python sweep.py --demo --threads 1 --out demo_results. This exercises the full grid with small arrays and a minimum of one example per class in evaluation cells. Never combine this folder with a real run. For a different machine use python sweep.py --data-dir DATA --previous PREVIOUS --out NEW_OUTPUT. Omitting --previous disables the historical hash check.

## Design

The grid crosses 7, 15 and 31 maximum leaves, 20, 50 and 200 minimum observations per leaf, L2 penalties 0, 1 and 10, and 80 or 150 boosting rounds. Learning rate stays at 0.08 with early stopping disabled. Predictions at round 80 reuse the first 80 trees in the 150-round model. The staged prediction test checks both weighted and ordinary fits against independent models. Each seed (0, 1, 2), sampling strategy and training strength λ (0 or 0.10) therefore needs 27 fits for 54 settings. The original reference is 80 rounds, 15 leaves, 50 observations and L2 of 1. Compare using the same three seeds because the previous study used five.

## Reading the workbook

The Excel workbook and eight CSV files contain the same tables. Start with Shortcut Robustness and Training Weighting Sensitivity. A smaller absolute gap from AUROC 0.5 indicates less discrimination by that fitted classifier. A negative paired change means weighting moved closer to chance. Settings improved counts the 54 three-seed averages, while seed pairs improved counts up to 162 comparisons. Values within 1e-12 of equality count as ties.

- Hyperparameter overview lists the seed mean, sample SD and mean of absolute AUROC gaps for every setting. Hyperparameter sensitivity describes the distribution of 54 seed means. Parameter effects averages over the remaining settings.
- Gap heatmaps show mean absolute gaps. Filter by population, evaluation, sampler and strength. Darker orange indicates stronger discrimination in either direction.
- Validation selection chooses the largest mean absolute gap on CRESCENDDI validation separately per sampling strategy, strength and evaluation method. Ties favour smaller parameter values in displayed order. This deliberately probes recoverable degree signal in either direction. The validation choice is carried unchanged to test panels. No test score selects the model. Test extrema are exploratory.
- Per seed contains coverage, AUROCs and gaps computed inside cells before averaging. Eligible joint cells have at least 20 observations per class. Empty scores mean insufficient support. Within-bin AUROC weights cells by available comparison mass.

A near-chance result for one classifier cannot establish that degree information is absent. Seeds reuse the same graph and evaluation panels. The grid explores sensitivity on these data and provides no independent external validation.
