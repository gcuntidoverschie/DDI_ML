# Nonlinear degree controls

Run from the extracted folder in the Renku terminal. Keep the earlier bin sweep results in place. Use the same environment as the previous run. Installing requirements without --upgrade should leave compatible installed versions in place.

    source /home/renku/work/.venv/bin/activate
    python -m pip install -r requirements.txt
    python -m unittest -v
    tmux new -s nonlinear

Inside tmux run the pilot, then the full experiment.

    bash run.sh --pilot
    bash run.sh

The pilot trains seed 0 across all settings (96 fits). The full run reuses those fits and adds 384. It is also fine to start directly with bash run.sh. The default thread limit is four. Use bash run.sh --threads 2 on a two-core allocation. Detach with Ctrl+B then D. Reconnect with tmux attach -t nonlinear. The Renku session must stay active. Only one process should write to the same destination. After interruption, repeat the same command. A completed block contains twelve fits for one bin count, sampler and seed. The last interrupted block is repeated. For a changed code version or environment choose a fresh output path. Check progress with

    ls /home/renku/work/data/results_GCD/hybrid_nonlinear_lambda3/checkpoints/*.json | wc -l

Expect 40 blocks and a final Complete message after reporting. Logs append to /home/renku/work/data/results_GCD/hybrid_nonlinear_lambda3.log. For other paths or without the earlier results use

    python nonlinear.py --out NEW_DIRECTORY --data-dir DATA_DIRECTORY

Add --previous PREVIOUS_DIRECTORY to include the linear comparison. This needs the original extracted sweep root containing variable/ and comparison/. The pilot checks previous data and training pair hashes. The complete run also joins the earlier five-seed means. Without --previous the linear comparison is omitted. A separate synthetic smoke test uses python nonlinear.py --demo --out demo_results.

## Design

Variable retention, training bins 20 and 30, four samplers, training λ of 0, 0.01 and 0.10, seeds 0–4. The training degrees and shared neighbour counts use all original positive training edges, as in the previous sweep. Changing bins also changes retained labels, including for uniform and Yılmaz sampling. Interpret differences across bin counts as combined effects. Each pair of classifiers and feature sets shares the same draws. No identity classifier, fixed retention or heuristic reruns.

Quadratic logistic regression expands sorted log degrees with squares and interactions and scales columns on training data. Common neighbours enter as log(1+count) with squares and interactions in the extended version. Logistic C is 1. Histogram gradient boosting uses the original log features and 80 fixed rounds with at most 15 leaves and no early stopping. These are exploratory settings. Scaling changes effective regularisation relative to the earlier linear model. The tree algorithm's internal histogram is independent of the matching bins.

## Reading the reports

Start in /home/renku/work/data/results_GCD/hybrid_nonlinear_lambda3/comparison/ or pilot/ for seed 0. Each worksheet also has a CSV. Filter by population before comparing rows.

- Evaluation overview contains 384 rows, four AUROCs, between-seed SD and average absolute gaps from chance. Blank SD indicates one seed. The two within-cell gap columns average absolute deviations before combining cells to reduce cancellation.
- Linear comparison shows changes in the absolute distance of the mean AUROC from 0.5. Positive values for degree-only models indicate stronger detectable ranking. These changes use the earlier reported means and differ from averaging absolute gaps across seeds.
- Common neighbour gain is the paired AUROC difference after adding the feature, with SD across seeds. Inspect raw scores alongside the gain, especially for reversed rankings. It does not establish biological relevance.
- Per seed contains the underlying results. Evaluation uses the frozen validation and three test populations. Within-bin AUROCs use five degree bins, at least 20 observations per class in each eligible joint cell (one for demos), and comparison-mass weighting. Coverage refers to examples in eligible cells. Empty scores indicate insufficient support.

Use validation to guide decisions. Test results are exploratory because the earlier test results informed the grid. Small seed SD describes sampling stability on these data only. For stronger evidence about graph signal, consider computing training features without the target edge in a separate sensitivity study.
