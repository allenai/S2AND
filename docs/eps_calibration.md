# EPS calibration and paired clustering evaluation

For the earlier development screen, go to [Compare frozen fits](#compare-frozen-fits).
Use the full sweep after [fitting the linker](release.md#fit-the-linker). The candidate starts with
a training cut and provisional gates. Return to [the runbook](release.md#replay-both-arms)
with a reviewed complete bundle. The 1.4 cut of 0.38 is historical.

## Freeze the inputs

Use the shell variables from [preparation](release.md#stage-1-prepare). Freeze `GRID`, a Bash
array of at least two distinct cuts strictly above 0.32 and at most 1, and the rule for extending
or refining it before drawing any cutoff judgments. Freeze `SNAPSHOT_YEAR` from the export date,
`RECENT_YEARS` as a positive number of whole publication years and `CUTOFF_DESIGN` as the
[cutoff design file](judged_bank.md#capture-production-decisions).

Check the year histogram of each `gate_thresh` block before registering the simulation.
`--recent-years` selects the newest distinct years **within each block** through the required
`--max-year`. Later and undated records enter neither seeds nor queries. Inspect `future_dated`,
`undated`, `held_out_years` and counts per year. A sparse year within the window still counts
as a whole year. Keep the ceiling and window fixed across checkpoints and any redraw. Rebuild
old simulations lacking a ceiling before starting a new study.

The sweep reads the full `eps_cal` role. It hides ORCIDs during pair scoring, subblocking,
constraints and linker attachment. Keep every unknown signature in the request. The ledger
determines which mentions can contribute to scores. The commands below never read `final_test`.

## Run the sweep

Inspect a plan first. For a bounded smoke, set `DATASET` to one calibration dataset and run the
second command in its own directory. Smoke output cannot enter calibration.

~~~bash
INITIAL="$RUN/finalized/$BUNDLE"
uv run --offline --no-sync python -m scripts.eps.evaluate_clustering sweep \
  "${LEDGER[@]}" "${RESOURCES[@]}" --model-path "$INITIAL" --sweep-root "$RUN/plan" \
  --eps-values "${GRID[@]}" --dry-run
uv run --offline --no-sync python -m scripts.eps.sweep_eps_on_linking_gold \
  "${LEDGER[@]}" "${RESOURCES[@]}" --dataset "$DATASET" --arrow-root "$LINKER/requests" \
  --model-path "$INITIAL" --output-dir "$RUN/smoke" --route bulk \
  --max-subblocks 1 --subblock-selection smallest --compute-missing-dists --eps-values "${GRID[@]}"
~~~

After approval, perform the complete sweep and construct the two cutoff populations.
The helper runs once with provisional gates and again after each reviewed change.
Each invocation uses a fresh directory. Set the arrival window in UTC, inclusive start and
exclusive end. Keep the same requests, quotas, seeds, batching threshold and grid throughout.

~~~bash
build_cutoff_frame() {
  local model=$1 dir=$2
  shift 2
  local fit=("${LEDGER[@]}" --model-path "$model" --sweep-root "$dir/sweep")
  local gate=("${LEDGER[@]}" "${RESOURCES[@]}" --model-path "$model"
    --role gate_thresh --calibration "$dir/selection.json")
  uv run --offline --no-sync python -m scripts.eps.evaluate_clustering sweep \
    "${fit[@]}" "${RESOURCES[@]}" --eps-values "${GRID[@]}" --allow-full-run \
    --distance-cache-dir "$RUN/calibration-distances"
  uv run --offline --no-sync python -m scripts.eps.evaluate_clustering calibrate \
    "${fit[@]}" --output-json "$dir/selection.json"
  uv run --offline --no-sync python -m scripts.linker.replay "${gate[@]}" \
    --incremental-requests "$INCREMENTAL_ROOT/gate_thresh" \
    --arrivals "$ARRIVAL_ROOT/gate_thresh.parquet" --since "$SINCE" --until "$UNTIL" \
    --requests-per-block "$REQUESTS_PER_BLOCK" --output-dir "$dir/natural"
  uv run --offline --no-sync python -m scripts.linker.replay "${gate[@]}" \
    --recent-years "$RECENT_YEARS" --max-year "$SNAPSHOT_YEAR" --output-dir "$dir/simulated"
  uv run --offline --no-sync python -m scripts.judging.draw cutoff \
    "${LEDGER[@]}" --model-path "$model" --calibration "$dir/selection.json" \
    --natural "$dir/natural/replay.json" --simulated "$dir/simulated/replay.json" \
    --design "$CUTOFF_DESIGN" --output-json "$dir/draw.json" "$@"
}
build_cutoff_frame "$INITIAL" "$RUN/preliminary"
~~~

Resume incomplete stages with their exact arguments. Skip completed stages. Each block gets a
`plan.json` before scoring. A completed block has a `summary.json` containing the plan and all
scores. Reuse compatible native distances across cut and gate changes. Recompute linkage and all downstream
corrections and attachments. The cached route preserves production component keys through
attachment because those keys can break ties. Earlier sweep summaries cannot be mixed into this run.
Start with a fresh cache for the new workflow. The key now uses the validated pairwise bundle
binding and constraint settings. Use a separate cache when those, the requests or the distance policy change.

Before dispatch, inspect the cutoff draw's eligibility warnings and the per-block `population`.
One ineligible member of a proposed target removes **every** question aimed at that target,
including questions where the member would never be displayed. Count lost ordinary links and
abstentions separately. For substantial losses, break them down by block, score band and target
size using the replay captures. Check the original export and rejected Gold joins. Do not drop
individual members to recover questions. A supported crossing describes eligible choices only.
Sampling weights cannot recover the accuracy of excluded links. Record any gap before applying
the result and revisit coverage on the fresh snapshot.

## Select one global EPS

Within each block, an author's main profile has the most eligible mentions of that author.
Break ties by purity. Let `mixed` be the share of labeled members of that profile belonging to
others, and `split` the share of the author's labeled mentions outside it. For each author with
`n` labels, including singletons, use `w = ln(1 + n)`. Pool contributions over all blocks.

~~~text
U_log1p = 100 × sum(w × (1.5 × mixed + split)) / sum(w)
~~~

Choose the lowest loss, breaking exact ties toward smaller EPS. The output `selection.json`
records `selected_eps`, contributions from mixing and splitting, neighboring cuts, edge minima,
each block's weight share and effective block count. It repeats selection on 10,000 whole-block
bootstrap samples by default and omits each block in turn. These diagnose unstable choices.
Neither historical cluster counts nor B³ enters selection.

Inspect the preliminary result before spending any judgment budget. Apply a registered grid
refinement here, with a fresh output directory. If the final grid remains unsuitable, hold.
The same grid must be used after applying the new gates.

## Apply the reviewed settings

[Package and score](judged_bank.md#build-a-package) the first draw with `D="$RUN/preliminary"`.
Only a `ready` cutoff study may be applied. The input and the newly gated model remain private.

~~~bash
PREVIOUS="$RUN/preliminary/scored/result.json"
GATED="$RUN/gated/$BUNDLE"
uv run --offline --no-sync python -m scripts.eps.apply_reviewed_eps \
  --source-model "$INITIAL" --output-model "$GATED" --cutoff-study "$PREVIOUS"
CHECK="$RUN/recalibrated"
build_cutoff_frame "$GATED" "$CHECK" --previous "$PREVIOUS"
~~~

Read `$CHECK/draw.json`. A `stable` result needs no new questions. A `draw` result allows **one**
[redraw](judged_bank.md#build-a-package) with `D="$CHECK"` and `--previous "$PREVIOUS"`.
Only in that case, after scoring the redraw, run this block.

~~~bash
PREVIOUS="$CHECK/scored/result.json"
SECOND="$RUN/gated-again/$BUNDLE"
uv run --offline --no-sync python -m scripts.eps.apply_reviewed_eps \
  --source-model "$GATED" --output-model "$SECOND" --cutoff-study "$PREVIOUS"
GATED="$SECOND"
CHECK="$RUN/rechecked"
build_cutoff_frame "$GATED" "$CHECK" --previous "$PREVIOUS"
~~~

Hold on another change, inadequate support, failed controls or insufficient budget. Only a
`stable` frame can stamp the deployment minimum and clear `PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json`.

~~~bash
REVIEWED="$RUN/reviewed/$BUNDLE"
uv run --offline --no-sync python -m scripts.eps.apply_reviewed_eps \
  --source-model "$GATED" --output-model "$REVIEWED" --stable-frame "$CHECK/draw.json"
~~~

The separate `--eps` mode changes only linkage and optionally release version on an already
reviewed model. It cannot approve a provisional model or set gate cutoffs.

## Compare frozen fits

After the [fresh search](release.md#fresh-15-search), compare the AUC winners (`base`) with
the large-block study's fixed recipe (`control`). Both use the new training population and
the same two registered seeds. The control adds four head fits and two independent
calibrations. Its seed-free parameters come from the shipped 1.4 configuration with the
main head's advanced monotone method made explicit. The evaluator checks their digest.
Neither old boosters nor an old EPS enters the screen.

Search once. Reuse the retained base at its original seed and refit its parameters at the second seed.
Use the same 50/50 average, average linkage, bonus 8 below 0.05 and large-merge cut 0.32 for
pieces of size at least 20. Stamp the provisional training cut on every fit. Select a separate
screen EPS for each fit on `eps_cal` and replay only that cut on `dev_test`. Both roles omit
blocks above `LIMIT` because those require linker attachment.

~~~bash
FITS=()
for ARM in base control; do
  PARAMS="$RUN/search/$ARM.json"
  if [[ "$ARM" == control ]]; then PARAMS="$RUN/control.json"; fi
  for SEED in "$MODEL_SEED" "$SCREEN_SEED"; do
    FIT="$RUN/screen/$ARM/$SEED"
    PAIRWISE="$FIT/calibrated/$BUNDLE"
    mkdir -p "$FIT"
    if [[ "$ARM" == base && "$SEED" == "$MODEL_SEED" ]]; then
      PENDING="$RUN/pending-pairwise"
    else
      mkdir "$FIT/matrix"
      PENDING="$FIT/pending"
      uv run --offline --no-sync python -m scripts.pairwise.train_pairwise \
        --model-plan "$WORK/pairwise/model_plan.json" --name-counts-index-root "$WORK/name_counts_index" \
        --matrix-work-dir "$FIT/matrix" --output-dir "$PENDING" \
        --random-seed 1111 --train-pairs-size 100000 --validation-pairs-size 10000 \
        --model-seed "$SEED" --fixed-parameters "$PARAMS" --n-jobs "$N" --run-full
    fi
    pin_pairwise "$PENDING" "$PAIRWISE" "$FIT/benchmark-eps.json"
    PANEL=("${LEDGER[@]}" --model-path "$PAIRWISE")
    uv run --offline --no-sync python -m scripts.eps.evaluate_clustering sweep \
      "${PANEL[@]}" "${RESOURCES[@]}" --sweep-root "$FIT/cal" \
      --screen --eps-values "${GRID[@]}" --allow-full-run
    uv run --offline --no-sync python -m scripts.eps.evaluate_clustering calibrate \
      "${PANEL[@]}" --sweep-root "$FIT/cal" --screen-limit "$LIMIT" --output-json "$FIT/selection.json"
    uv run --offline --no-sync python -m scripts.eps.evaluate_clustering sweep \
      "${PANEL[@]}" "${RESOURCES[@]}" --sweep-root "$FIT/dev" \
      --screen --calibration "$FIT/selection.json" --allow-full-run
    FITS+=(--fit "$ARM" "$FIT/selection.json" "$FIT/dev")
  done
done
~~~

After all fits, compare the matched seeds and block samples together.

~~~bash
uv run --offline --no-sync python -m scripts.eps.evaluate_clustering compare \
  "${LEDGER[@]}" "${FITS[@]}" --output-json "$RUN/screen.json"
CALIBRATED="$RUN/screen/base/$MODEL_SEED/calibrated/$BUNDLE"
~~~

Any named arms can join `control`, for example `cand_0`, `cand_1` and `cand_2` from a
`--top-k-candidates` search. All arms need the same two seeds.
`versus_control.base` reports the AUC winners' loss minus the historical refit's loss. Positive
means worse. Inspect the pooled and 6,001–15,000 results, block influence, label coverage and
sign reversals. A missing band or zero scored blocks leaves that comparison unmeasured.
Investigate a loss against the control before fitting the linker. Record both seeds' changes in
mixing and splitting cost, cluster count and false joins. Check the largest block contributions
and how the paired estimate changes when each is omitted. For a spike in false joins, inspect
the contributing profiles. Compare both recipes at the same cut on the affected development
blocks to distinguish a change in the learned distances from a change in the selected cut.
Keep these diagnostic runs separate from the original screen. Do not use them to pick a new
seed, cut or recipe. Record any verified namesake collisions for the production comparison.
The control is diagnostic. [Fit one linker](release.md#fit-the-linker) for the AUC winners
at the release seed and repeat full calibration including giants.

For an upgrade experiment with complete models, omit `--screen` and `--screen-limit`, and
supply `--v14-assignments` to `compare` with the development reference: the `assignments.json`
of a frozen `dev_test` sweep or replay of this ledger. A bare directory or a manifest without
its role and ORCID-hidden binding is rejected. Preserve independent
selections, the registered cohorts and the [additional gates](release.md#promotion-gates-for-recipe-upgrades).

## Private anchor benchmark

Use [the anchor scorer](../scripts/eps/anchor_benchmark.py) to compare complete models
on mentions with and without Gold. Keep benchmark answers out of fitting and release
diagnostics. Account for any existing `dev_test` pins in the development panel.
This private experiment cannot grant release approval.

1. [Reserve both panels](../scripts/intake/README.md) and screen training exposure before
   fitting. Freeze the shortlist, historical refit, EPS grid and shipped comparator.
   Predict on the same ORCID-masked requests, including giants, for every system.
2. Use the same anchor sample and discovered neighbors across systems. Check
   `find_missing_judgments` before scoring. When adding systems, recompute inclusion
   probabilities and all scores on the expanded sample. Keep abstentions for sensitivity
   checks. Validate the blind judges on difficult examples before relying on their labels.
3. Run `score_systems` and `cal_select`. Report precision and recall separately alongside
   loss, profile counts and uncertainty. Show block sizes, surname-origin groups, sparse
   bylines, Gold coverage and empty cells. Recall only measures matches in the discovered
   pool. Pairs missed by every system and the frozen neighbor search remain invisible.
4. Stop if the incumbent is retained. Otherwise lock one recipe and cut before the
   one-time `dev_eval` comparison. Keep the sealed test separate.

## Compare two models

Use [paired production replays](release.md#replay-both-arms) and [the card](release.md#acceptance-card)
for the actual release. The card reports paired block uncertainty and diagnostics at the stamped cuts.
The separate full-fit experiment and single-dataset smoke cannot open the final role.

## Recorded release decisions

These historical decisions used the 1.3–1.4 models, populations, and review rules.

| Release | Linkage | Reviewed EPS | Key metrics | Review population and caveats |
| --- | --- | --- | --- | --- |
| `1.3` (2026-10-19) | Plain average linkage | `0.53` | Signature-weighted (2 × B3 precision + B3 recall) / 3 peaked at 90.09%, versus 88.99% at `0.57`. Benchmark outer-test B3 F1 rose from 0.963514 to 0.964372. | Nine internal exports outside the public snapshot. New `a_khan`, `a_silva`, and `j_smith` had ORCID references. Claimed blocks were `f_matsen`, `s_feldman`, `s_gupta`, `s_park`, `s_lee`, and `h_wang`. The same references selected and assessed EPS. |
| `1.3.1` | Same boosters and linker as `1.3`. Close-pair bonus `8` below `0.05`. | `0.40` | Pooled ORCID-B3 F1 peaked at 0.9317 over ten EPS values from `0.30` to `0.53`. Signature-weighted benchmark outer-test precision rose from 0.973500 to 0.978019, recall from 0.956478 to 0.959062, and F1 from 0.964702 to 0.968204. | Validation selected EPS with tolerance `0.001`, and the seven giants passed the same tolerance check. Validation F1 varied by less than 0.001 from `0.40` to `0.53`. Outer-test curves were inspected during development. |
| `1.4` (2026-11-23) | Retrained boosters (fixed-parameter refit) and linker. Close-pair bonus `8` below `0.05`. | `0.38` | Production route at the 15,000 limit on six giants: pooled ORCID-B3 F1 0.920700 at `0.38`, 0.000454 below the best (`0.40`). On all 152,819 gold-ORCID signatures of those giants, `0.38` was best (0.932566). Benchmark overlap F1 0.967360. | Rule: the most precise EPS within `0.001` of the best pooled giant F1. The development reference dropped every author with a final-test linker query, which removed 552 of 582 authors with ≥50 records; the all-author check confirmed `0.38`. On 27 fresh held-out production blocks (64,770 reference signatures), `1.4` at `0.38` scored 0.94790 vs `1.3.2` at `0.40` 0.94874 (difference −0.084 pts, 95% CI [−0.413, +0.243]); `0.38` led on Batches 1–3, while the cumulative 27-block curve peaked at `0.46` (0.94909, 0.00119 above `0.38`, exceeding the 0.001 tolerance used on the selection set). |
