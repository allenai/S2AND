# S2AND 1.5 release runbook

Use this runbook to prepare the private work root, train and review the complete model, and publish the two bundles.
Use one Git revision and record the runtime version, input digests, and resource allocations with the run.
Start large jobs with a bounded sample and retain the command, logs, and process ID.
The [data guide](data.md) defines the published layout. The [public refit guide](reproduce.md) starts from the two bundles.

The commands use Bash and start at the repository root with the [development environment](install.md#repo-checkout) installed.
Set `N` to the approved thread budget. Use fresh output paths. In the examples, `WORK` starts as a path
that does not exist, and `RUN` is a separate directory for the training and review outputs.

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
Keep the private ledger, gate requests, and full role assignments available through review and publication.
Keep the benchmarks, augmentation, model plan, and common index at the same paths through the fit.

## Stage 2 Train, review, and stamp

A routine release refits the accepted recipe on the corrected data. It runs no hyperparameter search
and no EPS grid search. Refit both pairwise heads with the accepted recipe, `pairwise_incumbent_v14.json`
unless a [model upgrade experiment](v15_training_design.md#model-upgrade-experiment) accepted another.
Pin the shipped linkage: EPS 0.38 with the close-pair bonus 8 below distance 0.05.
For 1.5 the default baseline pending the fresh-export refresh is `C` (`pairwise_incumbent_v14.json` trained on
the 801,682 benchmark plus `augmented` pairs, 0.5/0.5 linear blend, EPS 0.38, close-pair bonus 8 below 0.05,
Large-Merge Cut `LMC_piece` at 0.32 for pieces of size `>= 20`)
with the incumbent `G0` linker (no `c3` negatives) and fresh web-judged cutoffs.
[Default 1.5 baseline](v15_training_design.md#default-15-baseline)

~~~bash
mkdir -p "$RUN/matrix-work"
uv run --offline --no-sync python -m scripts.pairwise.train_pairwise \
  --model-plan "$WORK/pairwise/model_plan.json" --name-counts-index-root "$WORK/name_counts_index" \
  --fixed-parameters scripts/pairwise/pairwise_incumbent_v14.json --matrix-work-dir "$RUN/matrix-work" \
  --random-seed 1111 --train-pairs-size 100000 --validation-pairs-size 10000 \
  --output-dir "$RUN/pending-pairwise" --n-jobs "$N" --run-full
uv run --offline --no-sync python -m scripts.pairwise.release_pairwise calibrate-eps \
  --source-bundle "$RUN/pending-pairwise" --model-plan "$WORK/pairwise/model_plan.json" \
  --output-bundle "$RUN/calibrated/production_model_v1.5" --output-report "$RUN/benchmark-eps.json" \
  --name-counts-index-root "$WORK/name_counts_index" --n-jobs "$N" --pin-eps 0.38 --pin-close-pair 8 0.05 \
  --pin-large-merge 0.32 20
~~~

Without `--model-seed`, the recipe file is used verbatim (with `main` falling back to `DEFAULT_SEARCH_FIT_SEED = 42` when it omits `random_state`). That is the pre-chosen seed of a routine refit. After an upgrade experiment, pass its pre-selected release seed with `--model-seed`. It replaces every seed the file pins on both heads. Never rerun with another seed after a failed check. The bundle records the effective parameters under `fixed_parameters`.

`calibrate-eps` requires `--pin-eps` and `--pin-close-pair` (and accepts `--pin-large-merge LOW_EPS MIN_SIZE`; omit or pass `0 0` to disable). It checks the plan binding, the training population, the unknown-signature sidecars, the validation Arrow name-counts index digest, and the artifact hashes. It records `"selection_mode": "pinned"` in the report.

A new recipe or linkage setting comes from a [model upgrade experiment](v15_training_design.md#model-upgrade-experiment),
not from this stage. Pass an accepted recipe with `--fixed-parameters` and accepted linkage with the pins.

Use the calibrated heads to cluster the fitting seeds. Reuse production seeds for `gate_thresh`.
Freeze the fitting and gate candidate windows, then materialize the fitting features and train the linker.
Set `T_FULL` and `T_INIT` to provisional values for this fit. The complete candidate inherits the calibrated
pairwise directory's basename. A fresh fit carries `PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json`. Release packaging
rejects it until `apply_reviewed_eps --gate-cutoffs` stamps the judged cutoffs.

~~~bash
LINKER="$WORK/linker"
CALIBRATED="$RUN/calibrated/production_model_v1.5"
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
on `dev_test` (`--role dev_test`) before stamping. Keep `REVIEWED_EPS` at 0.38 unless the `dev_test`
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

Freeze the reviewed model. Replay it once on every `final_test` block with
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
| Large new joins | No fragment join > 5,000 new pairs (`min_fragment_size ≥ 20`) and no snowball cluster > 5,000 new pairs | Stop the release until every listed join/snowball is audited; run `EPS + 0.02` sensitivity on `dev_test` only, never `final_test`. |

These choices are fixed for 1.5:

- **Linker change:** When the ranker or the cutoffs change, also run the blind 4:1 paired-cost check on
  `final_test` decisions where the candidate and 1.4 disagree. [Paired-cost rule](v15_training_design.md#validate-on-fresh-blocks)
- **Large joins:** Flag fragment joins above 5,000 new pairs (with smaller fragment ≥ 20) and snowball
  clusters above 5,000 new pairs, labeled or unlabeled. Run the `EPS + 0.02` sensitivity check on `dev_test` during upgrades.
- **Bands:** Use the three freeze size bands. Keep the pooled precision bar next to the ±2% drift trigger.
- **Seed:** Use one pre-chosen seed for a routine refit. Never retry another seed after a failure.

Run the sealed release checks on the reviewed model before publication.
[Fresh-block release bars](v15_training_design.md#validate-on-fresh-blocks) · [Release checks](../scripts/release/README.md#acceptance-checks)

### Promotion gates for recipe upgrades

The acceptance card compares a routine refit with shipped 1.4. A recipe upgrade (new training data, blend,
or linkage) must also pass these gates against `C` in the [model upgrade experiment](v15_training_design.md#model-upgrade-experiment).
Pre-register every tolerance before the first fit.

- **Central ORCID selection metric (`U_log1p`, `λ = 1.5`) at matched cluster count, three paired seeds:**
  Select and screen recipe upgrades on `log1p_author_unhappiness` (`U_log1p = 100 · Σ_a ln(1 + n_a) · (λ · mixed_a + split_a) / Σ_a ln(1 + n_a)`,
  ORCID-labeled signatures with singletons included, summed across blocks within each cohort, `λ = 1.5` for `~2:1` merge aversion; report `λ = 2.0` and `1.0` as sensitivities) from `s2and.metrics.author_b3_sums` and `author_b3_metrics` (`compare_assignments.py` emits `delta_log1p_unhappiness_pts`, `delta_author_f1_pts`, and `delta_unhappiness_pts`).
  **Never compare at fixed EPS** — match the candidate's all-signature cluster count within `±1%` of `C` at its deployed EPS (0.38) per cohort (and report the pooled-match cut and reverse/tighten-`C` diagnostic alongside; direction matters). Score small, bulk, and giants separately across three paired seeds with paired block bootstraps: a win requires 3-seed mean `ΔU_log1p < 0`, 95% CI excluding `0` on `≥ 2/3` seeds for small or bulk, no cohort significantly worse (treat giants as a no-harm check), and the same sign averaged over `0.97–1.08×` the incumbent's cluster count. Keep B3 F1, author F1, and unweighted `author_unhappiness` alongside as diagnostics. For any EPS nomination on one model, `U_log1p` only nominates inside a `+8%` all-signature cluster cap; the blind audit decides.
- **Slice drift, false joins, and swallowed singletons (at the matched cut):**
  Keep per-slice all-signature cluster counts (`East Asian` bulk, `Slavic` bulk, `small ≤1k`, `small 1k–6k`, `giants`) within `±3%` of the incumbent (matched totals can hide opposite per-origin shifts), keep **both** total distinct-ORCID false joins and `same_name_false_joins` (distinct-ORCID false-join pairs whose two signatures share an identical, non-initial canonical first name under one canonical convention) at `≤ +10%` pooled and per slice, and keep the `n = 1` `singleton_swallowed_rate` non-increasing. A rise beyond tolerance on any seed fails.
- **Sentinel merges:** Record the merge height of the namesake pairs in `a ferrari`, `a kruk`, and
  `p wojciechowski` on every seed. Fail if any merges at or below the candidate's matched EPS in that
  sentinel's suite, or if its merge-height margin shrinks. `C` never merges `a kruk` anywhere on the grid, so any `a kruk` merge also fails.
- **Blind cluster-disagreement audit (`2:1` asymmetric paired cost, binding gate):** On a pre-selected seed (never chosen after seeing scores), judge
  signature pairs that the candidate at the deployment EPS clusters differently from two versions of `C`:
  `C` at EPS 0.38, and `C` at the grid EPS whose cluster count is closest to the candidate's. The second
  comparison separates a gain from the recipe from a gain from a tighter cut. Judge a pair once when both
  comparisons include it. Sample disagreements across every freeze size band (with giants replayed on the
  production route) and from both directions: pairs only the candidate merges and pairs only `C` merges.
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

The writer validates the merged layout before returning. Merge `inference/` and `dataset/` into
a fresh directory for the held-out evaluation and the candidate wheel's bulk and incremental
prediction smoke. [Held-out evaluation](reproduce.md#evaluate-held-out-benchmarks) · [Installed release smoke](../scripts/release/README.md#installed-release-smoke)

After acceptance, publish each bundle under its own immutable prefix at
`s3://ai2-s2-research-public/s2and/1.5/`. Follow the [download and verify commands](reproduce.md#download-and-verify)
with a fresh `ROOT` to check the public transfer. Match the verified download to the accepted bundles.

~~~bash
cmp "$RUN/bundles/dataset/manifest.json" "$ROOT/manifest.json" &&
  cmp "$RUN/bundles/dataset/checksums.json" "$ROOT/checksums.json" &&
  cmp "$RUN/bundles/inference/production_model_v1.5/manifest.json" "$MODEL/manifest.json"
~~~

After the comparisons pass, approve the protected PyPI environment for the run whose commit SHA
matches the accepted wheel.

Record the package, model, and data versions, exact Git ref, manifest hashes, and acceptance
decision in the [release notes](release_notes.md). Tag the reviewed source commit.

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
