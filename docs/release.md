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

Fit both pairwise heads from the gated plan and select a benchmark EPS using only its validation population.
Use the shipped 1.4 parameters as incumbents and retain the selected recipes and selection report.

~~~bash
cp scripts/pairwise/pairwise_incumbent_v14.json incumbents.json
mkdir -p "$RUN/matrix-work"
uv run --offline --no-sync python -m scripts.pairwise.train_pairwise \
  --model-plan "$WORK/pairwise/model_plan.json" --name-counts-index-root "$WORK/name_counts_index" \
  --incumbent-parameters incumbents.json --matrix-work-dir "$RUN/matrix-work" \
  --random-seed 1111 --n-iter 50 --train-pairs-size 100000 --validation-pairs-size 10000 \
  --output-dir "$RUN/pending-pairwise" --n-jobs "$N" --run-full
uv run --offline --no-sync python -m scripts.pairwise.release_pairwise calibrate-eps \
  --source-bundle "$RUN/pending-pairwise" --model-plan "$WORK/pairwise/model_plan.json" \
  --output-bundle "$RUN/calibrated/production_model_v1.5" --output-report "$RUN/benchmark-eps.json" \
  --name-counts-index-root "$WORK/name_counts_index" --n-jobs "$N"
~~~

Each head's search fits forests of at most 500 trees and 64 leaves and keeps each trial's best tree count.
The top eight distinct trials and the incumbent are refit at seed 101 and ranked by mean per-dataset validation ROC AUC.
A challenger replaces the incumbent only if it gains at least 0.0001 AUC and passes the native speed checks.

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

To search for a new linker recipe, replace `--gate-cutoffs` with `--tune-ranker`. It writes
`candidate_target.json` and provisional cutoffs, not a bundle. Fit that target with its provisional
`--gate-cutoffs` for cutoff judging, then stamp the judged cutoffs. The target records a `params_digest`,
so it fits only the pairwise heads and fit pool it was tuned on.

Set `GATE_REQUESTS` to a directory containing only selected gate archives. Set `ARRIVALS` to
the arrivals Parquet, `ARRIVAL_CUTOFF` to the inclusive UTC start, and `LINKER_TARGET` to the
reviewed training target JSON. Inspect seed coverage, request shortfalls, and the fit report.
[Linker fit design](v15_training_design.md#freeze-linker-tasks)

Review production EPS with the standalone giant-block sweep and review the two gate cutoffs on
frozen requests. Use `REVIEWED_EPS`, `REVIEWED_FULL`, and `REVIEWED_INIT` for the approved values.
[EPS sweep](eps_calibration.md) · [Cutoff review](v15_training_design.md#judge-and-set-the-gate-cutoffs)

~~~bash
REVIEWED="$RUN/reviewed/production_model_v1.5"
uv run --offline --no-sync python -m scripts.eps.apply_reviewed_eps \
  --source-model "$RUN/finalized/production_model_v1.5" --output-model "$REVIEWED" \
  --eps "$REVIEWED_EPS" --gate-cutoffs "$REVIEWED_FULL" "$REVIEWED_INIT"
~~~

Run the sealed acceptance checks on the reviewed model before publication.
[Fresh-block release bars](v15_training_design.md#validate-on-fresh-blocks) · [Release checks](../scripts/release/README.md#acceptance-checks)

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

Record the package, model, and data versions, exact Git ref, verified download paths, manifest
hashes, and acceptance decision in the [release notes](release_notes.md). Tag the reviewed source commit.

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
