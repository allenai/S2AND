# Refit the 1.5 model from public data

Use the source revision that accompanies the 1.5 release and install its development environment.
Only the two published bundles are needed. The example uses Bash, a fresh merged root `ROOT`,
and a separate output directory `RUN`. Set `N` to the approved thread allocation.
Use the [release runbook](release.md) for the private preparation and review stages.

## Download and verify

When 1.5 is published, sync both S3 prefixes into the same new directory. The model is the complete
`production_model_v1.5` bundle and the shared index sits beside it.

~~~bash
aws s3 sync --no-sign-request s3://ai2-s2-research-public/s2and/1.5/inference/ "$ROOT/"
aws s3 sync --no-sign-request s3://ai2-s2-research-public/s2and/1.5/dataset/ "$ROOT/"
MODEL="$ROOT/production_model_v1.5"
uv run --offline --no-sync python -m scripts.release.verification.validate_local_arrow_release --release-root "$ROOT"
~~~

## Refit the pairwise heads

Save the `fixed_parameters` object from the published `reproducibility/pairwise_training_config.json`
as `fixed.json`. It holds the effective parameters of both heads (`main` defaults to
`DEFAULT_SEARCH_FIT_SEED = 42` when `random_state` is omitted), so replaying it without `--model-seed`
repeats the release fit. Use the frozen model plan with its post-gate folds and reserved signature
exclusions. The pairwise fit writes a pending model. EPS calibration pins the release linkage and still
checks the plan's validation population and name-counts index digest.

~~~bash
mkdir -p "$RUN/matrix-work"
uv run --offline --no-sync python -m scripts.pairwise.train_pairwise \
  --model-plan "$ROOT/pairwise/model_plan.json" --name-counts-index-root "$ROOT/name_counts_index" \
  --fixed-parameters fixed.json --matrix-work-dir "$RUN/matrix-work" \
  --random-seed 1111 --train-pairs-size 100000 --validation-pairs-size 10000 \
  --output-dir "$RUN/pending-pairwise" --n-jobs "$N" --run-full
uv run --offline --no-sync python -m scripts.pairwise.release_pairwise calibrate-eps \
  --source-bundle "$RUN/pending-pairwise" --model-plan "$ROOT/pairwise/model_plan.json" \
  --output-bundle "$RUN/calibrated-pairwise" --output-report "$RUN/benchmark-eps.json" \
  --name-counts-index-root "$ROOT/name_counts_index" --n-jobs "$N" --pin-eps 0.38 --pin-close-pair 8 0.05
~~~

## Refit the linker against the published model

Use the complete model directly, along with its linker training target, the public frozen task
manifest, and the projected assignments. Set `T_FULL` and `T_INIT` from `t_full` and `t_init` in
`gate_config.training_summary` in the published `incremental_linker/metadata.json`.

~~~bash
uv run --offline --no-sync python -m scripts.linker.train_linker_and_finalize \
  --linker-task-manifest "$ROOT/linker/tasks/manifest.json" \
  --block-role-assignments "$ROOT/linker/freeze/assignments.json" \
  --target-json "$MODEL/reproducibility/incremental_linker_training_target.json" \
  --pairwise-model-path "$MODEL" --name-counts-index-root "$ROOT/name_counts_index" \
  --output-dir "$RUN/refit-linker" --gate-cutoffs "$T_FULL" "$T_INIT" --n-jobs "$N"
~~~

The task manifest binds the candidate windows and seed memberships to the published pairwise heads,
feature contract, and shared index. The trainer recomputes features and writes a fresh complete model
with the published EPS and supplied cutoffs. Rebuilding windows for changed heads requires the private
intake and freeze inputs. [Linker fit design](v15_training_design.md#freeze-linker-tasks)

## Evaluate held-out benchmarks

Score the published complete model against the frozen outer test. The report includes pairwise
metrics, benchmark B-cubed scores, and population counts.

~~~bash
uv run --offline --no-sync python -m scripts.pairwise.release_pairwise evaluate-heldout \
  --model-plan "$ROOT/pairwise/model_plan.json" --model "$MODEL" \
  --name-counts-index-root "$ROOT/name_counts_index" --output-report "$RUN/heldout.json" --n-jobs "$N"
~~~

For 1.3.1, use the reproduction guide from a repository revision that supports the 1.3.1 feature
contract and replay layout. [Historical data releases](data.md#choose-the-required-data)
