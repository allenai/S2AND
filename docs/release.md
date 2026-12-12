# S2AND 1.5 release runbook

Use this runbook to prepare the private work root, train and review the complete model, and publish the two bundles.

Choose the release path **before fitting**:

- **Routine refit:** correct records under the accepted rules. Use one preselected seed and no search.
  An implementation change with demonstrated assignment parity does not change the recipe.
- **Upgrade first:** change the training sources or recipe, blend, linkage, or how identical inputs are
  assigned, even by a wheel-only post-link correction. Pass the [promotion gates](#promotion-gates-for-recipe-upgrades)
  before the release fit. Ask the release owner to resolve ambiguous cases before starting.

Both paths use the same [final acceptance card](#acceptance-card) against shipped 1.4. Never tune on
`final_test` or retry a failed check with a different seed. Record the path, recipe, Git revision,
runtime version, input digests and resource allocations. Start large jobs with a bounded sample and retain
the command, logs and process ID.
The [data guide](data.md) defines the published layout. The [public refit guide](reproduce.md) starts from the two bundles.

The commands use Bash and start at the repository root with the [development environment](install.md#repo-checkout) installed.
Set `N` to the approved thread budget. Use absolute paths outside the checkout: `WORK` must not exist
at the start, and `RUN` is a separate directory for outputs. Stop on any command failure; preserve
failed attempts and use fresh output paths.

## Stage 1 Prepare

Start with the corrected benchmark masters, their label and uncertainty sidecars, and the accepted
augmentation. Keep raw names and full paper text in the private masters. Review any new records,
label corrections, or reserved incremental scope before drawing splits.

1. Run `prepare_pairwise_inputs.py benchmarks` on the ungated records to freeze the outer test and
   development folds. Place the accepted augmentation at `PREPARED/augmented`. Regenerate variants
   and vectors when their source or recipe changes. [Benchmark and augmentation commands](../scripts/intake/README.md)
2. Run `gate_prepared_benchmarks.py` with the release's paper and abstract allowlists and `WORK` as
   its output. Retain each surviving signature's fold. Place the selected binary name-count index
   at `WORK/name_counts_index`. [Count index producers](../scripts/intake/counts/README.md)
3. Convert the gated benchmarks once into `WORK/benchmarks/` and augmentation once into
   `WORK/pairwise/augmented/`. Run `prepare_pairwise_inputs.py plan --work-root "$WORK" --release-version 1.5`
   to bind the Arrow datasets, split sidecars, permission receipt, and benchmark EPS policy.
   The receipt records the permission digests and the gated source hashes for each dataset.
4. Export full Arrow requests for the selected blocks. Prepare the private `gate_thresh` incremental
   requests with production seeds and the timestamped arrivals Parquet from the same snapshot.
   Ingest full requests into `WORK/linker/requests` using the same two allowlists and shared index.
   Build the identity ledger in `WORK/linker/evidence` and freeze the full assignments in
   `WORK/linker/freeze/assignments.json`. [Request intake and freeze commands](v15_training_design.md#freeze-block-roles)

Check preparation counts, retained folds, permission digests, identity joins, and freeze shortfalls.
Stop on leakage, missing evidence, digest mismatches or unexplained shortfalls.
Keep the private ledger, gate requests, and full role assignments available through review and publication.
Keep the benchmarks, augmentation, model plan, and common index at the same paths through the fit.

## Stage 2 Train, review, and stamp

**Current 1.5 baseline (`C`)** pending fresh exports:

- Fit both heads with `pairwise_incumbent_v14.json` on the seven benchmarks plus `augmented`
  (801,682 training pairs). Blend linearly with equal weights (0.5/0.5).
- Pin average linkage at EPS 0.38, with close-pair bonus 8 below distance 0.05 and Large-Merge Cut
  (`LMC_piece`) at 0.32 for pieces of size ≥ 20.
- Use the incumbent `G0` linker without `c3` negatives and [judge fresh cutoffs](v15_training_design.md#judge-and-set-the-gate-cutoffs).

Refit the accepted recipe without a hyperparameter or EPS search. Substitute a different recipe or
pins only after a passing [model upgrade experiment](v15_training_design.md#model-upgrade-experiment).
[Default 1.5 baseline](v15_training_design.md#default-15-baseline)

~~~bash
CALIBRATED="$RUN/calibrated/production_model_v1.5"
mkdir -p "$RUN/matrix-work"
uv run --offline --no-sync python -m scripts.pairwise.train_pairwise \
  --model-plan "$WORK/pairwise/model_plan.json" --name-counts-index-root "$WORK/name_counts_index" \
  --fixed-parameters scripts/pairwise/pairwise_incumbent_v14.json --matrix-work-dir "$RUN/matrix-work" \
  --random-seed 1111 --train-pairs-size 100000 --validation-pairs-size 10000 \
  --output-dir "$RUN/pending-pairwise" --n-jobs "$N" --run-full
uv run --offline --no-sync python -m scripts.pairwise.release_pairwise calibrate-eps \
  --source-bundle "$RUN/pending-pairwise" --model-plan "$WORK/pairwise/model_plan.json" \
  --output-bundle "$CALIBRATED" --output-report "$RUN/benchmark-eps.json" \
  --name-counts-index-root "$WORK/name_counts_index" --n-jobs "$N" --pin-eps 0.38 --pin-close-pair 8 0.05 \
  --pin-large-merge 0.32 20
~~~

For a routine refit, omit `--model-seed` to keep the recipe's seeds (`main` defaults to
`DEFAULT_SEARCH_FIT_SEED = 42` without `random_state`). For a promoted recipe, pass its preselected
release seed with `--model-seed` to replace all pinned seeds on both heads. The bundle records the
effective parameters in `fixed_parameters`.

`calibrate-eps` requires `--pin-eps` and `--pin-close-pair` (and accepts `--pin-large-merge LOW_EPS MIN_SIZE`; omit or pass `0 0` to disable). It checks the plan binding, the training population, the unknown-signature sidecars, the validation Arrow name-counts index digest, and the artifact hashes. It records `"selection_mode": "pinned"` in the report.

If calibration fails, keep `pending-pairwise` and the logs. Resolve input mismatches before proceeding.
For a storage failure, rerun only `calibrate-eps` with identical inputs, a new report path and a fresh
parent for `CALIBRATED`. Keep the basename `production_model_v1.5` for finalization and stamping.

Use the calibrated heads to cluster the fitting seeds. Reuse production seeds for `gate_thresh`.
Freeze the fitting and gate candidate windows, then materialize the fitting features and train the linker.
Set `T_FULL` and `T_INIT` to provisional values for this fit. The complete candidate inherits the calibrated
pairwise directory's basename. A fresh fit carries `PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json`. Release packaging
rejects it until `apply_reviewed_eps --gate-cutoffs` stamps the judged cutoffs.

~~~bash
LINKER="$WORK/linker"
TASKS="$RUN/linker-tasks/linker_tasks.json"
ROLES="$LINKER/freeze/assignments.json"
EVIDENCE="$LINKER/evidence/manifest.json"

uv run --offline --no-sync python -m scripts.linker.build_linker_inputs \
  --identity-evidence "$EVIDENCE" --block-role-assignments "$ROLES" --model-path "$CALIBRATED" \
  --incremental-requests "$GATE_REQUESTS" --arrivals "$ARRIVALS" --since "$ARRIVAL_CUTOFF" \
  --requests-per-block 300 --output-dir "$RUN/linker-inputs" --n-jobs "$N"
uv run --offline --no-sync python -m scripts.linker.build_linker_task_tables \
  --identity-evidence "$EVIDENCE" --block-role-assignments "$ROLES" \
  --block-inputs "$RUN/linker-inputs/inputs.json" --output-dir "$RUN/linker-tasks" --n-jobs "$N"
uv run --offline --no-sync python -m scripts.linker.train_linker_and_finalize \
  --linker-task-manifest "$TASKS" --block-role-assignments "$ROLES" \
  --target-json "$LINKER_TARGET" --pairwise-model-path "$CALIBRATED" \
  --name-counts-index-root "$WORK/name_counts_index" --output-dir "$RUN/finalized" \
  --gate-cutoffs "$T_FULL" "$T_INIT" --n-jobs "$N"
~~~

A routine release keeps the accepted linker target. A new target needs new cutoffs: fit it with
provisional `--gate-cutoffs` for cutoff judging, then stamp the judged cutoffs.

Set `GATE_REQUESTS` to a directory containing only selected gate archives. Set `ARRIVALS` to
the arrivals Parquet, `ARRIVAL_CUTOFF` to the inclusive UTC start, and `LINKER_TARGET` to the
reviewed training target JSON. Inspect seed coverage, request shortfalls, and the fit report.
[Linker fit design](v15_training_design.md#freeze-linker-tasks)

Judge the two gate cutoffs on frozen requests for every new ranker, and rehearse the acceptance card
against shipped 1.4 on `dev_test` (`--role dev_test`) before stamping. Keep the accepted EPS unless the `dev_test`
check trips the ±2% cluster-count drift trigger and blind marginal-merge judging on `eps_cal` / `dev_test`
authorizes moving it. Never use `final_test` to move EPS. Use `REVIEWED_EPS`, `REVIEWED_FULL`, and
`REVIEWED_INIT` for the approved values.
[EPS sweep](eps_calibration.md) · [Cutoff review](v15_training_design.md#judge-and-set-the-gate-cutoffs)

~~~bash
REVIEWED="$RUN/reviewed/production_model_v1.5"
uv run --offline --no-sync python -m scripts.eps.apply_reviewed_eps \
  --source-model "$RUN/finalized/production_model_v1.5" --output-model "$REVIEWED" \
  --eps "$REVIEWED_EPS" --gate-cutoffs "$REVIEWED_FULL" "$REVIEWED_INIT"
~~~

### Acceptance card

Before opening `final_test`, have the release owner confirm the release path and the large-join
definitions below. Reload and verify the reviewed settings. Freeze the model. Replay it once on every
`final_test` block with
`sweep_eps_on_linking_gold.py --route production --role final_test --eps-values "$REVIEWED_EPS"
--write-assignments` and the [full-run flags](eps_calibration.md#run-the-sweep). Score the
full-block assignments against archived `1.0.0b14` assignments of the same requests. Because per-dataset
sweeps share the `assignments_eps_*.parquet` filename, pass `CANDIDATE` and `INCUMBENT` as
`{"blocks": {block: file}}` manifests mapping every frozen `final_test` block to its Parquet file (a
directory works when files are named `<block>.parquet` or `<block>.json`).

~~~bash
uv run --offline --no-sync python -m scripts.eps.compare_assignments \
  --candidate "$CANDIDATE" --incumbent "$INCUMBENT" --identity-evidence "$EVIDENCE" \
  --block-role-assignments "$ROLES" --role final_test --arrow-root "$ARROW_ROOT" \
  --output-json "$RUN/acceptance.json"
~~~

The comparator requires the exact frozen block set for `--role` and identical signature IDs in both
assignments and the full request. Blocks without gold still count toward clusters and joins. It reports
each row pooled and per freeze size band (`<=1000`, `1001-15000`, `>15000` signatures), in points
(+0.30 pts = +0.003).

| Row | Bar | On `final_test` failure |
| --- | --- | --- |
| Full-block cluster count | Drift within ±2%, pooled and per band | Stop the release; blind-judge the marginal merges before attempting another candidate. |
| Mention-weighted B3 (`repeated`; `with_singletons` alongside) | Pooled F1 ≥ −0.30 pts, pooled precision ≥ −0.10 pts, every band F1 ≥ −1.0 pts | Stop the release. |
| Author unhappiness (`with_singletons`, mixed weight 2) | Pooled ≤ +0.30 pts, every band ≤ +1.0 pts | Stop the release. |
| Large new joins | No flagged fragment joins or snowballs (definitions below) | Stop until every flag is audited. Run `EPS + 0.02` sensitivity on `dev_test` only, never `final_test`. |

These choices are fixed for 1.5:

- **Linker change:** When the ranker or the cutoffs change, also run the blind 4:1 paired-cost check on
  `final_test` decisions where the candidate and 1.4 disagree. [Paired-cost rule](v15_training_design.md#validate-on-fresh-blocks)
- **Large joins:** Split each candidate cluster into pieces by incumbent membership. Flag a fragment
  join when two pieces create **more than 5,000** pairs and the smaller has ≥ 20 signatures. Flag a
  snowball when the cluster creates **more than 5,000** pairs in total, no fragment join was flagged
  and ≥ 20 signatures lie outside the largest piece. Audit every flag, labeled or unlabeled.
  For example, `260 + 10 + 10` is a snowball; `1,000 + 3 + 3` is exempt. [Census options](eps_calibration.md#compare-two-models)
- **Bands:** Use the three freeze size bands. Keep the pooled precision bar next to the ±2% drift trigger.
- **Seed:** Use one pre-chosen seed for a routine refit. Never retry another seed after a failure.

Run the sealed release checks on the reviewed model before publication. After acceptance, continue
to [Stage 3](#stage-3-publish-and-smoke). The promotion gates below are for upgrades only.
[Fresh-block release bars](v15_training_design.md#validate-on-fresh-blocks) · [Release checks](../scripts/release/README.md#acceptance-checks)

### Promotion gates for recipe upgrades

For every upgrade gate, including both blind comparisons, `C` means the [current 1.5 baseline](#stage-2-train-review-and-stamp).
Plain `C` without the large-merge cut is diagnostic only. Keep historical comparisons under their
original definitions. Final acceptance still compares with shipped 1.4.

Before the first fit, agree with the owner on the [experiment](v15_training_design.md#model-upgrade-experiment).
Record the primary metric, three paired seeds, blind and release seed choices, cohorts, count grid,
tolerances, sweep averaging and failure actions. Freeze the separate promotion holdout's comparator,
seed scope and pass criteria now, not after development scores arrive.

- **Central ORCID selection metric (`U_log1p`, `λ = 1.5`) at matched cluster count, three paired seeds:**
  Select and screen recipe upgrades on `log1p_author_unhappiness` (`U_log1p = 100 · Σ_a ln(1 + n_a) · (λ · mixed_a + split_a) / Σ_a ln(1 + n_a)`,
  ORCID-labeled signatures with singletons included, summed across blocks within each cohort, `λ = 1.5` for `~2:1` merge aversion; report `λ = 2.0` and `1.0` as sensitivities) from `s2and.metrics.author_b3_sums` and `author_b3_metrics` (`compare_assignments.py` emits `delta_log1p_unhappiness_pts`, `delta_author_f1_pts`, and `delta_unhappiness_pts`).
  On `dev_test`, match **counts, not EPS**. For each seed match the candidate's all-signature count to
  `C` at EPS 0.38 within `±1%` per cohort. Report the pooled cut and reverse match separately; neither
  replaces this forward test. Report small, bulk and giants separately with paired block bootstraps.
  Require all three seeds to agree on the primary direction, mean `ΔU_log1p < 0`, a 95% upper bound
  below zero on ≥ 2/3 seeds in small or bulk, no significant regression in any cohort (giants are a
  no-harm check), and a mean gain over `0.97–1.08×` the incumbent's count. Report B3 F1, author F1
  and unweighted `author_unhappiness` as diagnostics. On one model, `U_log1p` can nominate EPS only
  within a `+8%` all-signature cluster cap; the blind audit decides.
- **Slice drift, false joins, and swallowed singletons (at the matched cut):**
  Keep per-slice all-signature cluster counts (`East Asian` bulk, `Slavic` bulk, `small ≤1k`, `small 1k–6k`, `giants`) within `±3%` of the incumbent (matched totals can hide opposite per-origin shifts), keep **both** total distinct-ORCID false joins and `same_name_false_joins` (distinct-ORCID false-join pairs whose two signatures share an identical, non-initial canonical first name under one canonical convention) at `≤ +10%` pooled and per slice, and keep the `n = 1` `singleton_swallowed_rate` non-increasing. A rise beyond tolerance on any seed fails.
- **Sentinel merges:** Record the merge height of the namesake pairs in `a ferrari`, `a kruk`, and
  `p wojciechowski` on every seed. Fail if any merges at or below the candidate's matched EPS in that
  sentinel's suite, or if its merge-height margin shrinks. `C` never merges `a kruk` anywhere on the grid, so any `a kruk` merge also fails.
- **Blind cluster-disagreement audit (`2:1` asymmetric paired cost, binding gate):** On a pre-selected seed (never chosen after seeing scores), judge
  signature pairs that the candidate at the deployment EPS clusters differently from `C` at two cuts:
  `C` at EPS 0.38, and `C` at the grid EPS whose cluster count is closest to the candidate's. The second
  comparison separates a recipe gain from a tighter cut. If the comparisons coincide, use only a
  pre-approved finer grid or contingency; otherwise stop. Never count one result twice or substitute
  a previous audit. Judge overlapping pairs once. Sample across every freeze size band (replay giants
  on the production route) and both directions: candidate-only merges and `C`-only merges.
  Give every within-cluster pair a known, equal inclusion probability, or sample merge events in proportion
  to their pair volume. Score disagreements with the **`2:1` asymmetric paired cost** (matching `U_log1p` at
  `λ = 1.5`): per judged pair, a candidate-only merge judged
  `different` charges the candidate 2 and judged `same` charges `C` 1; a `C`-only merge judged `different`
  charges `C` 2 and judged `same` charges the candidate 1; `cannot_tell` charges half of each (net `+0.5` to
  whichever model merged it, with `cannot_tell` excluded and `cannot_tell`-as-wrong-merge reported as
  sensitivities). Inspect the two highest-volume disagreements in each direction by hand. Plant controls,
  state the ORCID eligibility rule, and rejudge a subset with a judge from a different model family—or a
  person—when the candidate trained on judged labels (plus medium-effort retries on `cannot_tell`). Pass
  only if the audit clears the [packet hygiene and judge-check bars](judged_bank.md#web-assisted-judging-and-packet-hygiene)
  (complete medium retries, full rejudging of flagged packets, resolved rotation flags, and passing planted
  controls) and the block-bootstrap 95% upper bound of candidate-minus-`C` `2:1` paired cost is below 0 on the
  per-block pair-volume-weighted aggregate in both comparisons. If only the comparison with `C` at EPS 0.38
  passes, an advantage over tightened `C` remains unproven; test a lower EPS for `C` through
  [Review production EPS](v15_training_design.md#review-production-eps) (including blind judging of splits
  induced on small blocks) before adding training data. Report the event/block-balanced aggregate, the result after dropping the
  highest-disagreement-volume block per comparator, the `4:1` and `3:1` costs, and raw per-direction win rates alongside.
- **Sealed promotion holdout:** Open the stratified sealed promotion holdout from the fresh export once,
  for the pre-selected finalist, after every development gate passes. [Freeze block roles](v15_training_design.md#freeze-block-roles)
  *(Tooling note: `compare_assignments.py` currently emits `delta_log1p_unhappiness_pts`, `delta_author_f1_pts`, and `delta_unhappiness_pts`,
  and its `ALLOWED_ROLES` exclude the separate promotion holdout—preserve that holdout's manifest separately
  rather than relabeling it `dev_test`. `same_name_false_joins`, sentinel merge heights, paired-cost audit
  scoring, and per-block bootstrap sums live in upgrade scripts until ported.)*

## Stage 3 Publish and smoke

Use the candidate wheel from the `main` workflow run you intend to approve. A push to `main` that
changes `VERSION` starts the workflow. A manual run on another branch can rehearse any version.
The workflow runs project CI, builds the distributions, and tests the installed packages.
If a fix supersedes the candidate, cancel its pending approval run and dispatch the workflow
on the corrected `main` commit. Use the replacement wheel for acceptance. [Release workflow](../.github/workflows/release-rust.yml)

Write the bundles from the reviewed model, private task manifest, and full role assignments.

~~~bash
uv run --offline --no-sync python -m scripts.release.write_release_bundles \
  --data-root "$WORK" --output-root "$RUN/bundles" --model "$REVIEWED" \
  --linker-tasks "$TASKS" --block-role-assignments "$ROLES"
~~~

### Accept the local copy

The writer validates the merged layout and scans for plaintext email. Freeze both the inputs and
bundles: the writer may hardlink them. Make an independent copy outside the checkout. Only the
identical `LICENSE.txt` files overlap.

~~~bash
LOCAL_ROOT="$RUN/accepted-root"
LOCAL_MODEL="$LOCAL_ROOT/production_model_v1.5"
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
  : "${RUN:?}" "${LOCAL_ROOT:?}" "${LOCAL_MODEL:?}"
  BUCKET=ai2-s2-research-public
  PREFIX="s3://$BUCKET/s2and/1.5"
  cmp "$RUN/bundles/dataset/manifest.json" "$LOCAL_ROOT/manifest.json"
  cmp "$RUN/bundles/dataset/checksums.json" "$LOCAL_ROOT/checksums.json"
  cmp "$RUN/bundles/inference/production_model_v1.5/manifest.json" "$LOCAL_MODEL/manifest.json"
  for part in inference dataset; do
    count=$(aws s3api list-objects-v2 --bucket "$BUCKET" --prefix "s2and/1.5/$part/" \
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
  test "$MODEL" = "$ROOT/production_model_v1.5"
  cmp "$LOCAL_ROOT/manifest.json" "$ROOT/manifest.json"
  cmp "$LOCAL_ROOT/checksums.json" "$ROOT/checksums.json"
  cmp "$LOCAL_MODEL/manifest.json" "$MODEL/manifest.json"
)
~~~

After all three comparisons pass, keep the prefixes immutable. Approve the protected PyPI environment
only for the accepted `main` run and SHA. Record package, model and data versions, exact Git ref,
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
  mkdir "$RUN/recovery-inventory"
  for part in inference dataset; do
    aws s3api list-objects-v2 --bucket ai2-s2-research-public --prefix "s2and/1.5/$part/" \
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
  : "${RUN:?}" "${part:?}" "${relative:?}"
  case "$part" in inference|dataset) ;; *) exit 1 ;; esac
  source_file="$RUN/bundles/$part/$relative"
  test -f "$source_file"
  test "$(wc -c < "$source_file")" -lt 5000000000
  aws s3api put-object --bucket ai2-s2-research-public --key "s2and/1.5/$part/$relative" \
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
  new package version and repeat acceptance. A workflow rerun or beta upload cannot repair it.
- **Confirmed 404:** Only the owner may resume protected publication of the same tested files.
- **Unknown status or missing evidence:** Stop and preserve evidence.

### Publish a beta before merge

For a manual beta upload, set `RUN_ID` to the successful branch run and check out its commit.
Download that run's distributions into a fresh directory and upload the unpublished beta
with the release owner's PyPI credentials.

~~~bash
BETA=$(tr -d '[:space:]' < VERSION)
DIST="$RUN/beta-$RUN_ID"
[[ $BETA =~ ^[0-9]+\.[0-9]+\.[0-9]+b[0-9]+$ ]] &&
  mkdir "$DIST" &&
  gh run download "$RUN_ID" --pattern 'dist-s2and-*' --dir "$DIST" &&
  test "$(curl -sS -o /dev/null -w '%{http_code}' "https://pypi.org/pypi/s2and/$BETA/json")" = 404 &&
  uv publish "$DIST"/dist-s2and-*/s2and-"$BETA"-*.whl "$DIST"/dist-s2and-source/s2and-"$BETA".tar.gz
~~~
