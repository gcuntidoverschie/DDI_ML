# Extended histogram gradient boosting sensitivity

## Renku execution

Use a separate folder. The original nonlinear experiment and frozen arrays must remain available. From the extracted hybrid_hgb_extended folder in a Renku terminal run

    source /home/renku/work/.venv/bin/activate
    python -m pip install -r requirements.txt
    python -m unittest -v
    tmux new -s hgb_extended

Inside tmux run

    time bash run.sh

The launcher uses four threads by default. Use bash run.sh --threads 2 on a two-core machine. Keep the same thread limit across restarts. Detach with Ctrl+B then D. A paused Renku session can interrupt training. After confirming no active process remains, repeat the launch command in the same directory. Linux flock protects the launcher against concurrent launches. Direct Python calls bypass the lock. Only one process may use a destination at a time.

    base=/home/renku/work/data/results_GCD
    tail -n 10 "$base/hybrid_hgb_extended.log"
    find "$base/hybrid_hgb_extended/checkpoints" -name '*.json' | wc -l

Expect 17,280 checkpoints and the final Complete message after reporting. The launcher checks prior experiment inputs and training-pair hashes against hybrid_nonlinear_lambda3/experiment.json and its 40 checkpoint files. Training results from earlier projects are not reused. The new output goes to hybrid_hgb_extended under the same results root. Each completed model has one atomic checkpoint with both stages and all panels. An interrupted fit is repeated. Resume checks inputs, library versions, settings and training code. Use a new output directory for incompatible runs.

For alternative paths use python sweep.py --data-dir DATA --previous PRIOR_NONLINEAR --out NEW_DIRECTORY. Omitting --previous skips historical pair checks. To test locally use python sweep.py --demo --out demo_extended --threads 1 in a separate destination. The demo uses two seeds, two tree settings and smaller synthetic data with one example per class required in each cell.

## Experimental questions

The degree-only model tests whether the sampled population still allows drug pairs to be ranked by degree. The extended features add log(1 + shared neighbour count). Endpoint log degrees are sorted for undirected pairs. All original training positives contribute to graph features, even the examples excluded from classifier fitting. Variable retention at 20 and 30 bins changes the fitted population. Differences across bin counts can therefore reflect both retention and matching.

For each bin count, seed 0–4 and sampler (uniform, Yılmaz, joint matching, hybrid), a single training draw is reused across all tree settings, feature sets and training λ values (0, 0.01, 0.10). Training weights blend unit and node-uniform weights. Frozen evaluation uses ordinary, node-weighted, within-bin and weighted within-bin AUROCs. Five evaluation bins remain fixed and cells require at least 20 examples per class. Blank values mean insufficient support.

The 72 tree settings combine maximum leaves 7/15/31/63, minimum samples per leaf 20/50/200, L2 penalty 0/1/10 and learning rate 0.04/0.08. Early stopping is off. The 80-round score reuses the first 80 trees of the 150-round model. This gives 144 settings per seed and 34,560 evaluated configurations including seeds. Each uses one validation and three test populations.

## Reading comparison/hgb_extended.xlsx

Every worksheet has a matching CSV. Filter by population and evaluation before interpreting changes.

- Reference Settings reproduces the previous model settings (80 rounds, 15 leaves, minimum 50, L2 of 1, rate 0.08).
- Validation Selection chooses the largest mean absolute gap from chance for degree-only models and the largest mean AUROC for combined models. Selection uses CRESCENDDI validation only, per sampler, bin count, λ, feature set and evaluation. Ties favour smaller iterations, leaves, minimum samples, L2 and learning rate in that order. Each selection is carried unchanged to all test populations. Do not subtract separately selected models to attribute gains to a feature.
- Common Neighbour Summary uses identical settings and seeds for each feature comparison. Raw gain equals combined minus degree AUROC. Adjusted gain subtracts 0.5 plus the absolute degree gap from combined AUROC before averaging. Reversing a ranking based on its measured direction is a diagnostic only.
- Training Weighting Sensitivity compares all three pairs of training strengths. Negative gap change indicates weaker discrimination. For combined models use AUROC change to assess predictive gain. Settings improved counts seed-averaged changes below −1e-12.
- Shortcut Robustness and Gap Heatmaps show absolute gaps, computed before averaging seeds. Darker orange means stronger degree discrimination. Interpret shortcut strength for degree-only rows.
- Hyperparameter Sensitivity describes variation of seed means. Parameter Effects averages over the other tree settings. Test extremes are exploratory.

Three larger files are CSV-only. Hyperparameter overview has all 110,592 evaluation rows with result IDs, mean AUROC and seed SD. Common neighbour gain gives 55,296 paired estimates. Per seed contains 138,240 rows with coverage and within-cell gaps. Filter by settings when comparing to earlier runs, since result IDs are local to this sweep.

The same graph and test pairs occur across many comparisons. The rows are correlated. Repeated test exploration and choosing among many settings limit claims of generalisation.
