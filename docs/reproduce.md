# Refit the model from public data (`1.5.1` / `1.6`)

Use the source revision that accompanies the release (`1.5.1` if feature contract 4 is unchanged;
`1.6` on a contract change) and install its development environment. Note that interim `1.5`
(`s2and==1.0.0b15`) published `inference/` only and has no `s2and/1.5/dataset/` bundle; full
public refitting applies to `1.5.1` / `1.6` once both bundles publish.
Only the two published bundles are needed. In Bash, set `RELEASE_VERSION` (for example `1.5.1`),
set `ROOT` to a new path, and create a separate output directory `RUN` outside `ROOT`. Set `N` to
the approved thread allocation. This reproduces the published fit and held-out metrics. The private
search trials, calibration requests, judgments and release decisions stay with the release owner.
See the [release runbook](release.md) for those stages.

## Download and verify

Once `RELEASE_VERSION` (`1.5.1` or `1.6`) is published, sync both S3 prefixes into the same new
directory. Stop on any failure. Require the complete model and linker tasks: the validator also
accepts a dataset-only release.

~~~bash
RELEASE_VERSION=1.5.1
MODEL="$ROOT/production_model_v${RELEASE_VERSION}"
(
  set -eu
  mkdir "$ROOT"
  aws s3 sync --no-sign-request "s3://ai2-s2-research-public/s2and/${RELEASE_VERSION}/inference/" "$ROOT/"
  aws s3 sync --no-sign-request "s3://ai2-s2-research-public/s2and/${RELEASE_VERSION}/dataset/" "$ROOT/"
  test -d "$MODEL"
  test -f "$ROOT/linker/tasks/manifest.json"
  uv run --offline --no-sync python -m scripts.release.verification.validate_local_arrow_release --release-root "$ROOT"
)
~~~

## Refit the pairwise heads

Replay the [published 1.5 fit](release.md#stage-2-train-review-and-stamp) without repeating the private
parameter search or EPS selection. **Use the published settings** if they differ from the example.

1. From `$MODEL/reproducibility/pairwise_training_config.json` save `fixed_parameters` as
   `$RUN/fixed.json`. These are the effective parameters for both heads; omit `--model-seed`.
   Use `data_random_seed` for `--random-seed` and `train_pairs_size` and `validation_pairs_size`
   for the two pair limits. Keep the plan's post-gate folds and reserved signature exclusions.
2. From `$MODEL/clusterer.json` read `cluster_model`. Pass `eps` to `--pin-eps`,
   `close_pair_bonus close_pair_distance` to `--pin-close-pair` (`0 0` if absent), and
   `large_merge_eps large_merge_min_size` to `--pin-large-merge` (omit if absent).
   A zero lower cut with a valid size is enabled. Stop if the release revision cannot reproduce
   the linkage or other clusterer settings. Set `--total-ram-bytes` on the fit if needed.
3. The 1.5 `main` head also trains on [`B + L` supervision](release.md#main-head-production-supervision-b--l-15-baseline).
   Pass `--extra-main-train-repeat` from `extra_main_train.repeat` in the training configuration.
   The published `pairwise/extra_main_train/` holds only its numeric feature matrix and binary labels
   with aggregate counts. The private pair lists that produced them stay with the release owner,
   so the rows cannot be re-sampled or re-featurized from public data. The validator checks both
   files against the model's recorded digests.

~~~bash
MODEL_EPS=$(uv run --offline --no-sync python -c 'import json,sys; print(json.load(open(sys.argv[1]))["cluster_model"]["eps"])' "$MODEL/clusterer.json")
mkdir -p "$RUN/matrix-work"
uv run --offline --no-sync python -m scripts.pairwise.train_pairwise \
  --model-plan "$ROOT/pairwise/model_plan.json" --name-counts-index-root "$ROOT/name_counts_index" \
  --fixed-parameters "$RUN/fixed.json" --matrix-work-dir "$RUN/matrix-work" \
  --random-seed 1111 --train-pairs-size 100000 --validation-pairs-size 10000 \
  --extra-main-train "$ROOT/pairwise/extra_main_train/extra_main_train.json" --extra-main-train-repeat 6 \
  --output-dir "$RUN/pending-pairwise" --n-jobs "$N" --run-full
uv run --offline --no-sync python -m scripts.pairwise.release_pairwise calibrate-eps \
  --source-bundle "$RUN/pending-pairwise" --model-plan "$ROOT/pairwise/model_plan.json" \
  --output-bundle "$RUN/calibrated-pairwise" --output-report "$RUN/benchmark-eps.json" \
  --name-counts-index-root "$ROOT/name_counts_index" --n-jobs "$N" --pin-eps "$MODEL_EPS" --pin-close-pair 8 0.05 \
  --pin-large-merge 0.32 20
~~~

### Check the pairwise refit

Compare parsed JSON in `$RUN/calibrated-pairwise` and `$MODEL`. The refit is pairwise-only:
use it for this comparison, not for the linker or held-out evaluation.

- In `clusterer.json` match the effective `cluster_model`, including linkage and both optional rules.
- In `reproducibility/pairwise_training_config.json` first match `fixed_parameters` and
  `model_random_seeds_by_head`. Report `n_jobs` and `fixed_parameters_model_seed` separately:
  replaying the saved seeds need not repeat the original override. Match all remaining fields,
  including plan and input digests and the `extra_main_train` digests, rows and repeat.
- In `reproducibility/pairwise_training_summary.json` match `cluster_test_splits` (including block
  digests and test IDs), `main_train_rows`, `main_val_rows`, `nameless_train_rows` and `nameless_val_rows`.
  Report `main_validation_roc_auc` and `nameless_validation_roc_auc` deltas (refit minus published)
  without a pass threshold. Equal counts or scores do not prove identical predictions.

Investigate mismatches. `$ROOT/pairwise/population_corrections.json` records population history when
present. If records changed **after** fitting, report the difference rather than claiming exact replay.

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
with the published EPS and supplied cutoffs. The trainer recognizes a refit from the complete
reviewed bundle when the target, gates and frozen fit-pool content digest all match.
A changed table or seed membership requires a fresh cutoff study.
Rebuilding windows for changed heads requires the private
intake and freeze inputs. [Linker fit design](v15_training_design.md#freeze-linker-tasks)

## Evaluate held-out benchmarks

Score the published complete model against the frozen outer test. The report includes pairwise
metrics, benchmark B-cubed scores, and population counts. Compare them with the
[release notes](release_notes.md) for that version.

~~~bash
uv run --offline --no-sync python -m scripts.pairwise.release_pairwise evaluate-heldout \
  --model-plan "$ROOT/pairwise/model_plan.json" --model "$MODEL" \
  --name-counts-index-root "$ROOT/name_counts_index" --output-report "$RUN/heldout.json" --n-jobs "$N"
~~~

For 1.3.1, use the reproduction guide from a repository revision that supports the 1.3.1 feature
contract and replay layout. [Historical data releases](data.md#choose-the-required-data)
