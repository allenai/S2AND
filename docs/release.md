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
pairwise directory's basename. Bind publication to the original `linker_training_report.json`.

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
`candidate_target.json` and provisional cutoffs, not a bundle. Fit that target with
`--allow-provisional-cutoffs` for cutoff judging; release packaging rejects the resulting
`PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json` until `apply_reviewed_eps --gate-cutoffs` stamps reviewed cutoffs.
A `--cutoff-calibration-json` receipt also works. It needs `status: "calibrated"`, the target's
`params_digest`, and `t_full` and `t_init` equal to `--gate-cutoffs`.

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
  --eps "$REVIEWED_EPS" --gate-cutoffs "$REVIEWED_FULL" "$REVIEWED_INIT" \
  --review-note "$REVIEW_NOTE" --output-report "$RUN/eps-review.json"
~~~

Use `REVIEW_NOTE` to identify the judged evidence and decision. Run the sealed acceptance checks
on the reviewed model and record the decision before publication.
[Fresh-block release bars](v15_training_design.md#validate-on-fresh-blocks) · [Release checks](../scripts/release/README.md#acceptance-checks)

## Stage 3 Publish and smoke

Run the project checks from the release commit with `uv run --offline --no-sync python scripts/dev/run_ci_locally.py`.
Build distributions from that commit. Write the release bundles once using the reviewed model and
the private training receipt.

~~~bash
uv run --offline --no-sync python -m scripts.release.write_release_bundles \
  --data-root "$WORK" --output-root "$RUN/bundles" --model "$REVIEWED" \
  --linker-tasks "$TASKS" --block-role-assignments "$ROLES" \
  --linker-training-report "$RUN/finalized/linker_training_report.json"
~~~

Merge `inference/` and `dataset/` into a fresh directory to simulate a download. Validate the
merged root, evaluate the held-out pairs with the complete model, and verify the installed wheel
on bulk and incremental prediction. The public linker refit uses this same merged root.
[Public validation and refit commands](reproduce.md) · [Installed release smoke](../scripts/release/README.md#installed-release-smoke)

After acceptance, publish each bundle under its own immutable prefix at
`s3://ai2-s2-research-public/s2and/1.5/`. Sync both prefixes into a new directory and repeat
validation and installed smoke checks. Publish the reviewed package through
[`release-rust.yml`](../.github/workflows/release-rust.yml). Verify the workflow commit and
approve its protected PyPI environment after model and data acceptance.

Record the package, model, and data versions, exact Git ref, verified download paths, manifest
hashes, and acceptance decision in the [release notes](release_notes.md). Tag the reviewed source commit.
