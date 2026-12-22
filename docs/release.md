# S2AND release runbook (1.5.1 / 1.6)

**Choose EPS by author unhappiness. Check the resulting model against the shipped 1.5 baseline on the same rebuilt requests.**
Only a clear development decision opens the sealed evaluation. Only a clear final decision allows
packaging. Keep 1.5 on a failed release. Never try another seed or adjust EPS to clear a check.
Use model/data version `1.5.1` when feature contract 4 is unchanged, or `1.6` if the feature
contract changes. The published `s2and/1.5/inference/` prefix is immutable (interim `1.0.0b15`
inference-only beta) and must never be overwritten.

| Step | Decision | Fresh judgments |
| --- | --- | --- |
| [Prepare](#stage-1-prepare) | Freeze inputs, populations, designs, budgets and release seed | Resolve source errors that affect eligibility |
| [Search](#fresh-15-search) | Compare the AUC winners with a fresh refit of the historical recipe on two seeds | None |
| [Fit](#fit-the-linker) | Train one Gold ORCID linker on `fit_pool` | None |
| [Calibrate](eps_calibration.md) | Set both linker cutoffs on `gate_thresh` and minimize pooled log-weighted author unhappiness on `eps_cal` | One blind cutoff study |
| [Rehearse](#development-review) | Run the card on `dev_test` and check for past failures | On viable candidates, up to 300 ordinary changes and the required whole profiles. After a count change past 2%, also up to 120 join and 120 split events |
| [Decide](#sealed-comparison) | Apply the same card once on `final_test` | Blind comparison of changed linker decisions and the required whole profiles |

This is the baseline 1.5 procedure. Its main head trains with
[`B + L` supervision](#main-head-production-supervision-b--l-15-baseline). For later changes to supervision,
blend, linkage or assignment rules, including wheel-only corrections, complete the
[promotion gates](#promotion-gates-for-recipe-upgrades) first. Implementations with demonstrated assignment parity keep the same recipe. The
[public refit](reproduce.md) repeats the published settings without the private search and reviews.

The commands use Bash from the checkout with the [development environment](install.md#repo-checkout).
Keep absolute paths outside the checkout. Start with an absent `WORK` for gated data and a separate
`RUN` for private artifacts. Record the revision, installed wheels, inputs, resource allocations,
commands, timings and logs. Run a bounded sample before any approved full run. Use the same shell with `set -euo pipefail`
for the linked steps. Stop on errors and preserve failed evidence.

## Stage 1 Prepare

For an existing [private data home](../scripts/intake/README.md#refresh-the-private-data-home),
run `uv run --no-sync python -m scripts.intake.refresh_data` to prepare steps 1 and 2.
Record the catalog digest and review its permission, coverage, exposure and arrival checks.
Use only a verified `gated_intake` generation for this path. Copy its complete `work/` tree
to a fresh `WORK` before fitting. Keep the original immutable and the role-specific inputs
under `private/` separate from published bundles. A `data_only` refresh can check new papers
and match historical cases while role conflicts remain open. Use `private/gathering/` for
inventory across requests, including unassigned blocks. Only the separate frozen view
applies role eligibility. A data-only generation supplies no training plan or role assignments.
The remaining Stage 1 decisions and both release reviews still apply.

1. [Prepare and gate the corrected masters](../scripts/intake/README.md#prepare-the-next-data-update)
   with the archived 1.4 fold identities. Include the accepted augmentation. Recheck permissions,
   unknown-signature masks, held-out membership and overlap. Convert the surviving rows once and
   write `$WORK/pairwise/model_plan.json`. Keep `$WORK/name_counts_index` in place.
2. [Freeze the five roles](v15_training_design.md#freeze-block-roles) from one export. Reserve
   sealed full and incremental requests and any separate promotion holdout. Build the exposure
   inventory **before** allocation. Check coverage, pin conflicts, exclusions and shortfalls.
   The [label inventory](v15_training_design.md#which-labels-count) gives the purpose of each source.
3. Register the historical `C` control, trial budget, two fit seeds
   and which seed will ship. Freeze the training EPS, provisional cutoffs, deployment grid,
   arrival window, sample designs, [decisive support](judged_bank.md#decisive-support),
   protocols and spending limits.
   Prepare the [control pools](judged_bank.md#build-a-package) using only the appropriate role.
   Keep the final data, controls and baseline outputs sealed until authorized.

Set `V15` to the shipped `production_model_v1.5` directory beside its `name_counts_index`
(`d3ff6450…`). Set `V14` to the archived `production_model_v1.4` directory only if recovering
the historical `C` control parameters in Stage 2.
Set `RELEASE_VERSION` to the new immutable target (`1.5.1` when feature contract 4 is unchanged;
`1.6` on a contract change) and freeze it in `model_plan.json` before training.
Set `N` and `RAM_BYTES` to the approved resources. Use `MODEL_SEED` for the release seed and
`SCREEN_SEED` for the second fit seed. Set `FIT_POOL_EPS` to the training
cut above 0.32, `T_FULL` and `T_INIT` to the provisional gates, and `LINKER_TARGET` to the
reviewed G0 target, `$V15/reproducibility/incremental_linker_training_target.json`.
Define `GRID` as a Bash array of deployable cuts.
For each evaluation role, put its incremental archives in `$INCREMENTAL_ROOT/<role>/` and its
timestamped Parquet in `$ARRIVAL_ROOT/<role>.parquet`. Set `SINCE`, `UNTIL` and `REQUESTS_PER_BLOCK`
before replay. Keep `$RUN` private, including rendered packets until approved for judging.

Before training, stop on missing exports, pins, required slices or unattainable study support.
Use the export owner's coverage summary for sealed data. Check the calibration weight held
by each giant, the three namesake pins, the actual Slavic bulk count, available controls and
dated blocks in each view. Freeze `SNAPSHOT_YEAR` for the publication-year simulation.
Resolve rejected Gold joins at source or through verified, individual error reviews.

Each evaluation block needs an incremental request from the same snapshot as the full
request. Each `gate_thresh` block needs eligible insertions in `[SINCE, UNTIL)`. Check how
many initial-only queries survive the cap across all views. On `dev_test` and `final_test`,
a block is quiet only if **every** mention has a known insertion outside the window. Keep its
full predictions and giant attachments, with zero natural queries. An absent export, missing
timestamps or only ineligible arrivals cannot justify an empty capture. Check actual
disagreement support after replay. Publication year cannot substitute for insertion time.

For private title coverage counts, set `TITLES=(--shareable-papers "$SHAREABLE_PAPERS")`
using the approved paper ID allowlist. If unavailable use `TITLES=()` and record coverage
as unknown. Check sharing permissions before sampling.
The counts grant no permission to dispatch. Report how many changed decisions remain by
direction and target size if any papers must be withheld. A review of the shareable subset
cannot establish parity on omitted decisions. A rehearsal with only full assignments can
use the diagnostic clustering card, but it cannot clear the release decision.

~~~bash
mkdir -p "$RUN"
LINKER="$WORK/linker"
ROLES="$LINKER/freeze/assignments.json"
EVIDENCE="$LINKER/evidence/manifest.json"
LEDGER=(--block-role-assignments "$ROLES" --identity-evidence "$EVIDENCE")
LIMIT=15000
RESOURCES=(--n-jobs "$N" --total-ram-bytes "$RAM_BYTES" --batching-threshold "$LIMIT")
RELEASE_VERSION=1.5.1  # Use 1.6 if feature_contract_version changes.
BUNDLE="production_model_v${RELEASE_VERSION}"
~~~

## Stage 2 Train, review, and stamp

### Fresh 1.5 search

Recover the historical large-block study's `C` parameters from the verified 1.4 training
configuration. This gives a fixed recipe to retrain on the new data. Run two independent
searches on those data. Each ranks 25 trials by mean validation AUC
over the seven benchmarks, refits its winner on training rows only and saves that booster.
Augmentation enters training only. No clustering or judging runs inside Hyperopt.
Define `pin_pairwise` once to apply the same training cut and linkage to every fit.

~~~bash
uv run --offline --no-sync python -m scripts.eps.evaluate_clustering control \
  --v14-model "$V14" --output-json "$RUN/control.json"
mkdir "$RUN/matrix-work"
uv run --offline --no-sync python -m scripts.pairwise.train_pairwise \
  --model-plan "$WORK/pairwise/model_plan.json" --name-counts-index-root "$WORK/name_counts_index" \
  --matrix-work-dir "$RUN/matrix-work" --output-dir "$RUN/pending-pairwise" \
  --random-seed 1111 --train-pairs-size 100000 --validation-pairs-size 10000 \
  --model-seed "$MODEL_SEED" --search-dir "$RUN/search" \
  --trials-per-head 25 --trees 400 --max-leaves 64 --n-jobs "$N" --run-full

pin_pairwise() {
  uv run --offline --no-sync python -m scripts.pairwise.release_pairwise calibrate-eps \
    --source-bundle "$1" --model-plan "$WORK/pairwise/model_plan.json" \
    --output-bundle "$2" --output-report "$3" \
    --name-counts-index-root "$WORK/name_counts_index" --n-jobs "$N" \
    --pin-eps "$FIT_POOL_EPS" --pin-close-pair 8 0.05 --pin-large-merge 0.32 20
}
~~~

Inspect the training counts, class balance, recorded trial scores and `search/base.json`.
With `--top-k-candidates K` the search also writes up to `K` distinct top-AUC recipes as
`search/cand_0.json` (the same as `base.json`), `search/cand_1.json` and so on. Candidate `i`
pairs each head's `i`-th recipe after skipping near-duplicates within 10% on every value.
Fit each with `--fixed-parameters` into its own arm directory alongside `control`.
For a private comparison of complete models, use the
[anchor benchmark](eps_calibration.md#private-anchor-benchmark). AUC proposes recipes there.
The historical refit can win and shipped 1.4 can be retained. Keep that comparison separate
from the baseline release procedure below.

Check that `validation_group_counts` lists all seven benchmarks and excludes augmentation.
The trainer checks the augmented validation split for leakage and skips its feature matrix.
Run the [two-seed comparison](eps_calibration.md#compare-frozen-fits) before fitting the linker.
It sets `CALIBRATED` to the AUC winners at the release seed. The control measures how much the
fresh search gained or lost on non-giants. Investigate a regression before proceeding.
Keep this comparison while using Hyperopt. A one-seed pilot on exposed data with provisional
gates cannot replace the search. Retire the search and its screen together only after a fixed
recipe clears the [promotion gates](#promotion-gates-for-recipe-upgrades).

#### Main-head production supervision (`B + L`, 1.5 baseline)

The 1.5 baseline trains the `main` head with production-distribution additions: `B` sparse-view
exact-first Gold ORCID pairs plus `L` clean direct judged pairs, replicated exactly
`EXTRA_REPEAT=6` times, with the default `B` caps of 3 pairs per identity pair, 50 per ORCID and
1,500 per origin cell. The seven benchmarks, the accepted augmentation and the `nameless` head stay
unchanged. This is an owner baseline decision, not a promoted recipe upgrade. Without `B + L`,
the searched recipe failed the 1.4 acceptance card. `B + L` won Gold author unhappiness at
deployment and at every matched cluster count on `eps_cal`, won the paired blind event review on
count-matched non-giants, and won both blind missing-Gold pairs and paired event review at
deployment (where giants are count-matched). Changing the repeat, the caps or the sources is a
recipe upgrade that must pass the [promotion gates](#promotion-gates-for-recipe-upgrades).

Allocate pairwise supervision blocks to the first-class `pairwise_fit` role in
`scripts.intake.assign_block_roles` (separate from `fit_pool`, which remains strictly for linker
fitting). Pass `{"pairwise_fit": 0}` in `--giant-caps-json` to keep giants out of `pairwise_fit`
(and cap giants on calibration roles such as `eps_cal` and `gate_thresh` as well when reserving
all development giants for `fit_pool`). Because `pairwise_fit` and `fit_pool` are disjoint roles
in `$ROLES`, the master `IdentityLedger` automatically excludes cross-role ORCIDs across every role
(`fit_pool`, `eps_cal`, `gate_thresh`, `dev_test`, `final_test`) and
`scripts.linker.build_linker_inputs` trains only on `fit_pool`, keeping linker distances
out-of-sample.

Retain `$RUN/search/base.json` from the search step above. Build the extra supervision bundle once
per fit seed, then run `train_pairwise` and `pin_pairwise` into fresh output directories (never
reusing `$RUN/pending-pairwise` or `$CALIBRATED`). On the
first real run, inspect `mismatched_ids_links` and `excluded_source_links` in the emitted
`L_judged_direct.direct_records` provenance (upstream `case-links.parquet` keeps one link per pair
under the first source name, so `--allowed-source` filters on that source). Set `CASE_LINKS` to
the snapshot's `case-links.parquet`, `CASES` to the master judgments `cases.parquet`,
`JUDGED_SOURCE` to each approved clean direct source (repeat `--allowed-source` for multiple
sources) and `SUPERVISION_SEED` to the per-seed sampling seed. Row replication is exact; do not
substitute LightGBM `sample_weight`.

~~~bash
EXTRA_REPEAT=6
uv run --offline --no-sync python -m scripts.pairwise.production_supervision \
  --block-role-assignments "$ROLES" --identity-evidence "$EVIDENCE" \
  --case-links-parquet "$CASE_LINKS" --cases-parquet "$CASES" \
  --allowed-source "$JUDGED_SOURCE" \
  --name-counts-index-root "$WORK/name_counts_index" \
  --output-dir "$RUN/extra-main-train-s${MODEL_SEED}" \
  --seed "$SUPERVISION_SEED" --n-jobs "$N"
EXTRA_MAIN_TRAIN="$RUN/extra-main-train-s${MODEL_SEED}/extra_main_train.json"

uv run --offline --no-sync python -m scripts.pairwise.train_pairwise \
  --model-plan "$WORK/pairwise/model_plan.json" --name-counts-index-root "$WORK/name_counts_index" \
  --matrix-work-dir "$RUN/matrix-work" \
  --output-dir "$RUN/pending-pairwise-bl-s${MODEL_SEED}-r${EXTRA_REPEAT}" \
  --random-seed 1111 --train-pairs-size 100000 --validation-pairs-size 10000 \
  --fixed-parameters "$RUN/search/base.json" --model-seed "$MODEL_SEED" \
  --extra-main-train "$EXTRA_MAIN_TRAIN" \
  --extra-main-train-repeat "$EXTRA_REPEAT" --n-jobs "$N" --run-full

CALIBRATED_BL="$RUN/calibrated-bl-s${MODEL_SEED}-r${EXTRA_REPEAT}/$BUNDLE"
pin_pairwise "$RUN/pending-pairwise-bl-s${MODEL_SEED}-r${EXTRA_REPEAT}" \
  "$CALIBRATED_BL" "$RUN/pin-report-bl-s${MODEL_SEED}-r${EXTRA_REPEAT}.json"
~~~

The linker commands below pass `$CALIBRATED_BL` directly so they do not overwrite the two-seed
screen's `$CALIBRATED` directory. The extra bundle directory also holds `B.parquet` and
`L.parquet` (raw signature IDs, ORCIDs, and pair provenance), which stay private. The release
publishes only `extra_main_train.json` and `extra_main_train.npz`, which hold the 33 numeric
pairwise features (including corpus name-frequency counts), binary labels and aggregate counts.

The baseline refits the searched recipe with `--fixed-parameters`. Running `--search-dir`
Hyperopt on replicated rows changes the effective `min_child_samples` scaling and may select
different hyperparameters. Keep linker gate
calibration on `gate_thresh` using the two-judge `scripts/judging/` cutoff
procedure, and re-select global `EPS` only after gates are calibrated.

### Fit the linker

Use the pinned training cut to construct fitting seeds. Select the final cut
after fitting the linker, with the production route for giants.

~~~bash
TASKS="$RUN/linker-tasks/linker_tasks.json"
uv run --offline --no-sync python -m scripts.linker.build_linker_inputs \
  "${LEDGER[@]}" --model-path "$CALIBRATED_BL" --output-dir "$RUN/linker-inputs" --n-jobs "$N"
uv run --offline --no-sync python -m scripts.linker.build_linker_task_tables \
  "${LEDGER[@]}" --block-inputs "$RUN/linker-inputs/inputs.json" \
  --output-dir "$RUN/linker-tasks" --n-jobs "$N"
uv run --offline --no-sync python -m scripts.linker.train_linker_and_finalize \
  --linker-task-manifest "$TASKS" --block-role-assignments "$ROLES" \
  --target-json "$LINKER_TARGET" --pairwise-model-path "$CALIBRATED_BL" \
  --name-counts-index-root "$WORK/name_counts_index" --output-dir "$RUN/finalized" \
  --gate-cutoffs "$T_FULL" "$T_INIT" --n-jobs "$N" --oof-folds 5
~~~

Use the [frozen fitting windows](v15_training_design.md#freeze-linker-tasks) and G0 without
`c3` negatives. Check query coverage, seed purity and `linker_training_report.json`. Its
`out_of_fold` entry holds block-grouped ranker AUC and top-1 accuracy, and the link rate,
precision and recall at the gates, on Gold-labeled candidates. The five refits add about a
minute. Drop `--oof-folds` to skip them. On a storage failure keep the pending pairwise output
and rerun the failed stage with unchanged inputs and a fresh destination. Preserve the model
directory basename.

### Calibrate the complete model

Follow [EPS and cutoff calibration](eps_calibration.md#run-the-sweep) from
`$RUN/finalized/$BUNDLE` to `$RUN/reviewed/$BUNDLE`. A judged cutoff result still leaves the
model provisional. Only the EPS selected again with the judged gates clears that marker.
Reload the reviewed model and verify its cut, cutoffs, head hashes and frozen release seed.

### Replay both arms

Use the shipped 1.5 inference bundle at `V15` (`be6d25f4…dbb2`, paired with its `d3ff6450…`
`name_counts_index`) and an isolated interpreter for the published `1.0.0b15` wheel.
An editable checkout can report the same version or contract with newer local edits. On Windows
use `Scripts/python.exe` under the venv. The constraints file pins the wheel's dependencies to the
verified reference set. Use a local wheelhouse for an offline installation.

~~~bash
uv venv --python 3.12 "$RUN/v15"
V15_PYTHON="$RUN/v15/bin/python"
uv pip install --python "$V15_PYTHON" -c scripts/release/v15_reference_constraints.txt "s2and==1.0.0b15"
REVIEWED="$RUN/reviewed/$BUNDLE"

replay_release_role() {
  local role=$1 dir="$RUN/$1"
  shift
  local request=("${LEDGER[@]}" --role "$role" --batching-threshold "$LIMIT"
    --incremental-requests "$INCREMENTAL_ROOT/$role" --arrivals "$ARRIVAL_ROOT/$role.parquet"
    --since "$SINCE" --until "$UNTIL" --requests-per-block "$REQUESTS_PER_BLOCK"
    --n-jobs "$N" --total-ram-bytes "$RAM_BYTES")
  uv run --offline --no-sync python -m scripts.linker.replay "${request[@]}" "$@" \
    --model-path "$REVIEWED" --output-dir "$dir/candidate"
  uv run --offline --no-sync python -m scripts.linker.replay "${request[@]}" "$@" \
    --model-path "$V15" --shipped-python "$V15_PYTHON" --output-dir "$dir/incumbent"
  ARMS=(--candidate "$dir/candidate/replay.json" --incumbent "$dir/incumbent/replay.json")
}
~~~

Each arm records full assignments, full-block attachments and natural incremental decisions in
one replay. Both arms use the same masked signatures, arrivals and production seeds at their own
frozen settings. Resume incomplete runs in place with the identical command. Retain completed
`replay.json` files and all their referenced outputs. Never repeat a completed sealed evaluation.

### Development review

On `dev_test`, freeze the blind draw **before** looking up historical verdicts. Use
`BANK_VERSION` for the version directory, `PANELS` for the original sampling indexes,
`PILOT` for the combined Pilot-100 Parquet and `SOURCE_SIGNATURES` for the [source
mapping](judged_bank.md#look-up-old-failures). Use the registered `DRAW_SEED` and
the [paired linker design](judged_bank.md#capture-production-decisions) in `LINKER_DESIGN`.

~~~bash
DEV="$RUN/dev_test"
replay_release_role dev_test
uv run --offline --no-sync python -m scripts.eps.compare_assignments \
  "${LEDGER[@]}" "${ARMS[@]}" --role dev_test --seed "$DRAW_SEED" \
  "${TITLES[@]}" --output-json "$DEV/card.json" --draw "$DEV/draw.json"
uv run --offline --no-sync python -m scripts.judging.draw linker \
  "${LEDGER[@]}" "${ARMS[@]}" --role dev_test --design "$LINKER_DESIGN" --output-json "$DEV/linker-check.json"
uv run --offline --no-sync python -m scripts.judging.archive \
  "${LEDGER[@]}" "${ARMS[@]}" --draw "$DEV/draw.json" --bank-version "$BANK_VERSION" \
  --panels "$PANELS" --pilot "$PILOT" --source-signatures "$SOURCE_SIGNATURES" \
  --output-json "$DEV/archive.json"
~~~

1. Inspect the [card](#acceptance-card), historical alerts and `linker-check.json` before
   spending on judgments. Reconcile one-sided captures and check attainable support.
   The baseline linker check needs no judgments. Hold on numeric failures or missing bands.
   Skip ordinary and profile review on a failed card. After a count change past 2%, the draw
   also contains the [event review](v15_training_design.md#review-production-eps) of the
   candidate's joins and splits. Their paired net cost must be supported and not worse before the
   candidate advances.
2. On a viable card, [package and score](judged_bank.md#build-a-package) `$DEV/draw.json`.
   Stop spending on failed controls. Resolve an adverse ordinary result before continuing.
3. Review the [required profiles](#record-case-reviews), starting with the most labeled harm
   and then the largest changes. Stop on the first verified severe harm.

Use `REVIEW=()`
when there are no findings, or `REVIEW=(--review "$DEV/review.json")` after adjudication.
For a positive pooled change, append `REVIEW+=(--owner-decision "$DEV/owner.json")`
after the [owner's decision](#accept-a-tradeoff).

~~~bash
uv run --offline --no-sync python -m scripts.release.decision \
  --card "$DEV/card.json" --draw "$DEV/draw.json" --result "$DEV/scored/result.json" \
  --archive "$DEV/archive.json" "${REVIEW[@]}" --output-json "$DEV/decision.json"
~~~

Omit `--result` to record an early hold without judgments.

### Sealed comparison

Proceed only after `CLEAR` and owner authorization. Freeze all settings, including
`LINKER_DESIGN`, the predeclared [paired decision sampling design](judged_bank.md#capture-production-decisions).
Open `final_test` once. Reuse the same two replays for clustering and linker evidence.

~~~bash
FINAL="$RUN/final_test"
replay_release_role final_test --development "$DEV/decision.json"
uv run --offline --no-sync python -m scripts.eps.compare_assignments \
  "${LEDGER[@]}" "${ARMS[@]}" --role final_test --seed "$DRAW_SEED" \
  "${TITLES[@]}" --output-json "$FINAL/card.json"
uv run --offline --no-sync python -m scripts.judging.draw linker \
  "${LEDGER[@]}" "${ARMS[@]}" --role final_test --design "$LINKER_DESIGN" --output-json "$FINAL/draw.json"
~~~

Check the numeric card before spending on the sealed study. On a viable card,
[package and score](judged_bank.md#build-a-package) `$FINAL/draw.json` under `$FINAL` with its
own protocol, controls and blind verdicts. Reset `REVIEW=()` or set it to
`(--review "$FINAL/review.json")` for the new card. For a positive change, append
`REVIEW+=(--owner-decision "$FINAL/owner.json")` after a separate decision on that card.
A stopped study still writes its result.
Omit `--result` to record an existing stop or a hold on incomplete evidence.

~~~bash
uv run --offline --no-sync python -m scripts.release.decision \
  --card "$FINAL/card.json" --draw "$FINAL/draw.json" --result "$FINAL/scored/result.json" \
  "${REVIEW[@]}" --output-json "$FINAL/decision.json"
~~~

### Acceptance card

All changes are candidate minus shipped 1.5. Use every request, including unlabeled mentions in cluster counts
and event audits. Report pooled results and three block sizes, ≤1,000, 1,001–15,000 and >15,000.
Missing bands hold the decision. The central measure is [log-weighted author unhappiness](eps_calibration.md#select-one-global-eps).
Claim improvement only when the paired 95% upper bound is below zero
(`improvement_established: true`). `CLEAR` means the stage may advance. A positive point
estimate requires an explicit [owner decision](#accept-a-tradeoff) even if its interval spans zero.

| Check | Binding rule for 1.5 |
| --- | --- |
| Cluster count | No bar. A count has no cost of its own. When it changes by more than 2% pooled or in a band, judges review the [events behind it](v15_training_design.md#review-production-eps) on development: split events for a rise, join events for a fall. |
| Mention-weighted B³ on repeated Gold identities | Pooled F1 ≥ −0.30 points, precision ≥ −0.10 points and each band F1 ≥ −1.00 point. Report the singleton-inclusive scores too. |
| Unweighted author unhappiness, mixed weight 2, with singletons | Pooled ≤ +0.30 points and each band ≤ +1.00 point. |
| Large joins and splits | Review the required whole profiles once per direction. Stop on verified severe harm at that scale. |
| New linker or cutoffs | Run the [paired 4:1 study](v15_training_design.md#validate-on-fresh-blocks) for both views. Worse stops, unresolved or unmeasured holds. |

Check support in each changed view. Passing controls alone cannot clear a sparse study.
For sealed scores and decisions predating this check, rescore only the original frozen
judgments and reissue the decision in a fresh directory. Never reopen the sealed requests.

Numeric failures hold on development and stop on final. A clean review cannot waive those limits.
Historical changes, false-join spikes, swallowed singletons and surname-origin shifts guide
investigation. A warning alone cannot choose a cut, seed or model.

On development, inspect decision warnings about ordinary pairs excluded by eligibility and
insufficient decisive support. The exclusion denominator includes both labeled and missing-label
ordinary changes, with flagged profiles handled separately. Report sharing losses that arose
before intake separately. An inconclusive or empty sample cannot establish parity. Record
serious coverage gaps or adverse missing-label results as review concerns and explain their
disposition before advancing.

#### Record case reviews

For joins, split each candidate profile by incumbent membership. For splits, reverse the arms.
Flag every pair of fragments adding **more than 5,000** pairs with a smaller piece of **at least 20**.
Also review any candidate join that puts **at least 100** pairs of mentions with different Gold
ORCIDs in one profile, and any candidate split that separates **at least 1,000** pairs of mentions
with the same Gold ORCID, whatever its size. Such a case lists no events.
When no pair qualifies, flag a profile with more than 5,000 total new pairs and at least 20 signatures
outside its largest piece. This includes `260 + 10 + 10` and exempts `1,000 + 3 + 3`. The display
limit never changes the audit list. The card lists every flagged profile, and requires a case review
for every join with at least 100 different-Gold pairs, every split with at least 1,000 same-Gold
pairs, and the 10 largest flagged profiles in each direction by new pairs, ties broken by block and
profile ID. On the 195
development blocks of the 1.5 trial this kept 55 of 877 profiles. On development the event
review samples pieces of the rest when the count moves. Inspect each reviewed profile from both assignment
tables, including unlabeled pieces and fragments absent from the event list. In a
`270 + 22 + 10` profile only the first two pieces form a listed event. The other 2,920
changed pairs are also excluded from the ordinary draw. Both roles report this gap by
direction. Each profile lists every fragment, its size, counts of mentions with shareable
titles when checked, and references to the original events. Inspect all pieces, including
those without a public title. Keep unshareable records local to authorized reviewers or
leave the case unresolved. For ambiguous cases use permitted blind
cross-fragment examples and source-backed review. One bad pair alone cannot establish
a profile-scale failure. Keep the EPS + 0.02 sensitivity on development only.

Bind the private review to the card SHA-256. Use zero-based positions in `join_profiles`
and `split_profiles`, regardless of how many events each contains. For development status
`investigate`, also review `concern/ordinary_missing_label` against the exact scored result.
Record `supported` when independent evidence supports proceeding, `harmful` for verified
severe harm, or `unresolved` for an open case. Missing required cases hold. A finding on any
flagged profile, required or not, counts: `harmful` stops and `unresolved` holds. Use
`concern/<name>` for other findings. An `author_loss` finding cannot authorize a tradeoff.
Older fragment-only clearances need new decisions from the frozen evidence.

~~~json
{
  "card_sha256": "<digest of the original card.json>",
  "cases": {
    "join_profiles/0": {"verdict": "supported", "evidence": "Private review J1 covers all three fragments"},
    "split_profiles/0": {"verdict": "unresolved", "evidence": "Private review S1 needs two more source records"},
    "concern/ordinary_missing_label": {
      "result_sha256": "<digest of scored/result.json>",
      "verdict": "unresolved",
      "evidence": "Private review O1 needs independent source checks"
    }
  }
}
~~~

#### Accept a tradeoff

When pooled weighted unhappiness rises, the release owner must review the magnitude, interval,
affected populations and reason to proceed. Keep that record in the private approval system.
Verify the approver's authority there. The CLI validates the recorded disposition and card
binding but cannot authenticate the person. Supply a separate `--owner-decision` file with
the name of the owner and a reference to their decision. Use `reject` to stop the attempt.

~~~json
{
  "card_sha256": "<SHA-256 of this stage's card.json>",
  "owner": "<release owner>",
  "disposition": "accept_tradeoff",
  "approval_reference": "<private decision record including the rationale>"
}
~~~

Missing acceptance holds the stage. Acceptance cannot override a numeric failure, harmful
finding or missing evidence. Sealed replay and packaging also check acceptance on any positive
change. Reissue old decisions from the original evidence when needed. Do not rerun sealed data.

The decision command returns a nonzero exit on `HOLD` or `STOP`. `HOLD` lists missing evidence
and unresolved cases. Complete permitted reviews of the frozen outputs and write a new decision
file, retaining the earlier one. `STOP` ends the attempt. Only a clear sealed decision goes to
[Stage 3](#stage-3-publish-and-smoke). Keep the classic benchmark outer test separate.

### Promotion gates for recipe upgrades

The first [candidate to retest](v15_next_steps.md#first-upgrade-to-retest)
is publication-team splitting on fresh development blocks.

The baseline, including `B + L` at `EXTRA_REPEAT=6`, uses the acceptance card above. For an
upgrade after 1.5, register the
[three-seed comparison](v15_training_design.md#model-upgrade-experiment) with the owner
before fitting. Apply the [upgrade criteria](v15_training_design.md#upgrade-criteria) at each
model's calibrated cut and check matched counts in both directions. Protect namesakes and
singletons, enforce the slice and false-join limits and cap added inference time at 10%.
Use [clustering cards](v15_training_design.md#which-cards-to-run) per seed. On the blind
seed, run the [upgrade draw](judged_bank.md#draw-an-upgrade-comparison) for all distinct
reference partitions and any separate 4:1 linker comparison at deployment. Resolve all
checks before opening the separate promotion holdout.
Keep the registered rules for experiments already underway or concluded.

A failure ends the upgrade attempt. A passing recipe still needs its own
[sealed comparison with shipped 1.5](#sealed-comparison) on the rebuilt requests.

## Stage 3 Publish and smoke

Follow this exact order so the tested artifacts and the published PyPI release come from the same
workflow run:

1. Obtain `CLEAR` on `dev_test` and sealed `final_test` before cutting the release package.
2. Prepare the release commit with a fresh `VERSION` (`scripts/dev/sync_version.py`):
   - **Final release (`X.Y.Z`):** merge the reviewed PR to `main` (the push touching `VERSION`
     starts [release-rust.yml](../.github/workflows/release-rust.yml) and pauses at the protected
     `pypi` environment).
   - **Beta or hotfix pre-release (`X.Y.ZbN`):** cut/update a `release/*` branch and trigger
     `workflow_dispatch` on [release-rust.yml](../.github/workflows/release-rust.yml) (it verifies
     that `VERSION` is an unpublished pre-release, builds and tests all distributions, and pauses
     at the protected `pypi` environment).
   - **Rehearsal build (never publishes):** trigger `workflow_dispatch` on any other branch to
     download and test the Actions wheel artifacts locally without touching PyPI.
3. Download the tested candidate wheel from the paused `main` or `release/*` run, build the two S3
   bundles, run local acceptance and the installed-wheel smoke on that exact wheel, upload and
   independently verify both S3 prefixes (for any release shipping a model/dataset), and **only
   then** approve the protected `pypi` deployment. Never publish a wheel to PyPI using a local
   token before acceptance and S3 verification finish.
4. If a fix supersedes the candidate, cancel its pending `pypi` approval run and dispatch the
   workflow on the corrected commit. Use the replacement wheel for acceptance.

**Runtime hotfix lane:** Runtime bug fixes for the currently deployed feature contract ship off the
deployed `release/*` branch with a fresh pre-release `VERSION` (e.g., `1.0.0b16` — `sync_version.py`
does not accept `.postN` and PyPI rejects duplicate versions). Never rush a feature-contract bump
just to ship a runtime fix. Note that rolling back from `1.0.0b15` (contract 4) to unmodified PyPI
`1.0.0b14` (contract 1) requires swapping back to model `1.4` and reintroduces the 0-row
`specter.arrow` crash unless a patched contract-1 wheel from `release/1.0.0b14` is published first.

Write both bundles with the reviewed model, private task manifest, full roles, final decision
and the model's `B + L` supervision manifest. The decision stays private. Only the model and the
published data projection enter the bundles. `write_release_bundles.py` requires a `CLEAR`
`final_test` decision for every complete model regardless of release version, requires
`--extra-main-train` when the model's training configuration binds one, checks both digests against
it, and stages only `pairwise/extra_main_train/extra_main_train.json` and its NPZ, never
`B.parquet` or `L.parquet`.

~~~bash
uv run --offline --no-sync python -m scripts.release.write_release_bundles \
  --data-root "$WORK" --output-root "$RUN/bundles" --model "$REVIEWED" \
  --linker-tasks "$TASKS" --block-role-assignments "$ROLES" --decision "$FINAL/decision.json" \
  --extra-main-train "$EXTRA_MAIN_TRAIN"
~~~

### Accept the local copy

The writer validates the merged layout and scans for plaintext email. Freeze both the inputs and
bundles: the writer may hardlink them. Make an independent copy outside the checkout. Only the
identical `LICENSE.txt` files overlap.

~~~bash
LOCAL_ROOT="$RUN/accepted-root"
LOCAL_MODEL="$LOCAL_ROOT/$BUNDLE"
(
  set -eu
  mkdir "$LOCAL_ROOT"
  cp -R "$RUN/bundles/inference/." "$LOCAL_ROOT/"
  cp -Rf "$RUN/bundles/dataset/." "$LOCAL_ROOT/"
)
~~~

Run [held-out evaluation](reproduce.md#evaluate-held-out-benchmarks) with `ROOT="$LOCAL_ROOT"` and
`MODEL="$LOCAL_MODEL"`. Then run the [installed wheel smoke](../scripts/release/README.md#installed-release-smoke)
on that same copy. Keep the accepted root, reports, workflow `RUN_ID` and full commit SHA. If setup
fails, keep the logs and retry with fresh paths and a clean environment. Do not upload on failure.

### Publish the two bundles

**First upload only.** Get release-owner approval and exclusive write access to both reserved prefixes.
Listing is not a lock. Check both are empty before either write. Never upload the merged root, use
`--delete` or repeat this block after an interrupted upload. See [recovery](#recover-a-failed-publication).

~~~bash
(
  set -eu
  : "${RUN:?}" "${LOCAL_ROOT:?}" "${LOCAL_MODEL:?}" "${RELEASE_VERSION:?}" "${BUNDLE:?}"
  BUCKET=ai2-s2-research-public
  PREFIX="s3://$BUCKET/s2and/$RELEASE_VERSION"
  cmp "$RUN/bundles/dataset/manifest.json" "$LOCAL_ROOT/manifest.json"
  cmp "$RUN/bundles/dataset/checksums.json" "$LOCAL_ROOT/checksums.json"
  cmp "$RUN/bundles/inference/$BUNDLE/manifest.json" "$LOCAL_MODEL/manifest.json"
  for part in inference dataset; do
    count=$(aws s3api list-objects-v2 --bucket "$BUCKET" --prefix "s2and/$RELEASE_VERSION/$part/" \
      --no-paginate --max-keys 1 --query KeyCount --output text)
    test "$count" = 0
  done
  aws s3 sync "$RUN/bundles/inference/" "$PREFIX/inference/" --no-follow-symlinks
  aws s3 sync "$RUN/bundles/dataset/" "$PREFIX/dataset/" --no-follow-symlinks
)
~~~

Set `ROOT="$RUN/public-download"` and `unset MODEL`. Run [download and verify](reproduce.md#download-and-verify)
to create the new root, set `MODEL` and validate the public files. **Only after validation succeeds**,
compare against the independent local acceptance record:

~~~bash
(
  set -eu
  test "$ROOT" != "$LOCAL_ROOT"
  test "$MODEL" = "$ROOT/$BUNDLE"
  cmp "$LOCAL_ROOT/manifest.json" "$ROOT/manifest.json"
  cmp "$LOCAL_ROOT/checksums.json" "$ROOT/checksums.json"
  cmp "$LOCAL_MODEL/manifest.json" "$MODEL/manifest.json"
)
~~~

After all three comparisons pass, keep the prefixes immutable. Approve the protected PyPI environment
only for the accepted `main` or `release/*` run and SHA, then verify the published PyPI files and
SHA-256 digests match the tested artifacts. Record package, model and data versions, exact Git ref,
manifest hashes, decision, pooled held-out pair metrics, benchmark B-cubed F1 and population counts
in the [release notes](release_notes.md). Tag the reviewed commit after publication.

### Recover a failed publication

Stop and preserve logs and both roots. For a download error, repeat download, validation and comparison
in a new directory. For a mismatch, withhold approval and escalate to the release owner.

**Interrupted upload.** Confirm transfers have stopped and retain exclusive control. Inventory both
prefixes with pagination enabled. Use a fresh inventory directory for each attempt.

~~~bash
(
  set -eu
  : "${RUN:?}" "${RELEASE_VERSION:?}"
  mkdir "$RUN/recovery-inventory"
  for part in inference dataset; do
    aws s3api list-objects-v2 --bucket ai2-s2-research-public --prefix "s2and/$RELEASE_VERSION/$part/" \
      --query 'Contents[].Key' --output json > "$RUN/recovery-inventory/$part.json"
  done
)
~~~

Match each list to its frozen `$RUN/bundles/<part>/` tree, including both licenses. Download existing
objects separately and `cmp` each against its source. Stop on extra keys, different bytes or uncertain
ownership. For **one owner-approved missing key**, set `part` and `relative` from the staged file list:

~~~bash
(
  set -eu
  : "${RUN:?}" "${RELEASE_VERSION:?}" "${part:?}" "${relative:?}"
  case "$part" in inference|dataset) ;; *) exit 1 ;; esac
  source_file="$RUN/bundles/$part/$relative"
  test -f "$source_file"
  test "$(wc -c < "$source_file")" -lt 5000000000
  aws s3api put-object --bucket ai2-s2-research-public --key "s2and/$RELEASE_VERSION/$part/$relative" \
    --body "$source_file" --if-none-match '*'
)
~~~

Re-inventory an uncertain write. Stop on conflict, unsupported conditions or oversized files;
ask the owner for a conditional multipart plan or a new version. After repair, repeat the full
public download, validation and comparisons before approval.

**PyPI failure.** Do not upload the data again. Set `RUN_ID` to the accepted workflow run ID and
inspect the artifacts from its exact checkout:

~~~bash
(
  set -eu
  version=$(tr -d '[:space:]' < VERSION)
  recovery="$RUN/pypi-check-$RUN_ID"
  mkdir "$recovery"
  gh run download "$RUN_ID" --pattern 'dist-s2and-*' --dir "$recovery/tested"
  curl -sS -o "$recovery/version.json" -w '%{http_code}\n' "https://pypi.org/pypi/s2and/$version/json"
)
~~~

- **200:** Compare `urls` filenames and `digests.sha256` with every tested wheel and source archive.
  Exact match: reconcile with the owner without republishing. Partial or conflicting set: stop for a
  new package version and repeat acceptance. A workflow rerun or manual upload cannot repair it.
- **Confirmed 404:** Only the owner may resume protected publication of the same tested files.
- **Unknown status or missing evidence:** Stop and preserve evidence.
