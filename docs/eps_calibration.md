# Giant-block EPS review

For 1.5, a routine release pins EPS at 0.38. Run the standalone `sweep_eps_on_linking_gold.py` when
an upgrade may move EPS, or to replay full-block assignments for the acceptance card. Then use
`apply_reviewed_eps.py` to stamp the complete model.
[Production EPS review](v15_training_design.md#review-production-eps) · [Release runbook](release.md#stage-2-train-review-and-stamp)

## Freeze the inputs

Use a complete calibrated candidate model, an Arrow collection that directly declares each
calibration dataset, and the frozen block-role assignments. Pass the identity evidence manifest
for ledger-backed assignments. `--role` names the frozen role every dataset must hold: `eps_cal`
(the default) to choose a moved EPS, `dev_test` for upgrade experiments, or `final_test` for the one
sealed look. A `final_test` run takes exactly one `--eps-values` value. The sweep never scores `fit_pool`.
The identity ledger supplies eligible ORCID labels and excludes records assigned to other roles from scoring.

The primary B3 curve uses repeated ORCID identities. The singleton-inclusive curve adds
one-record identities and reveals additional merge errors. Unknown identities still participate
in clustering. ORCIDs stay hidden from pairwise features, constraints, subblocking, and linker attachment.

## Run the sweep

Set `$Dataset` to a dataset key matching `--role` (`eps_cal`, `dev_test`, or `final_test`) from the Arrow root manifest and use fresh output directories. Set `$N` and `$RamBytes` to the approved allocations and `$BatchingThreshold` to the production limit.

~~~powershell
uv run --offline --no-sync python scripts/eps/sweep_eps_on_linking_gold.py `
  --dataset $Dataset --arrow-root $ArrowRoot --model-path $Candidate `
  --block-role-assignments $Roles --identity-evidence $Evidence `
  --output-dir "$EpsRun/smoke/$Dataset" --route bulk `
  --batching-threshold $BatchingThreshold --n-jobs $N --total-ram-bytes $RamBytes `
  --max-subblocks 1 --subblock-selection smallest --compute-missing-dists --eps-values $Grid
~~~

Inspect the smoke log and plan. Use `--dry-run` with the production route to estimate subblock,
signature, and pair counts. For the full sweep, use `--route production --compute-missing-dists
--allow-full-run`, remove the smoke limits, and set a fresh output directory. Use
`--distance-cache-dir` to reuse compatible distances across grids. Plan and score hashes bind
completed curves to their inputs. Keep the logs and process ID for a long run.

The production route reuses native bulk linkage trees across EPS values before running block
corrections and linker attachment. The candidate's close-pair bonus applies throughout the sweep.
Use `plot_b3_eps_sweeps.py` to inspect `eps_b3.tsv` and `eps_b3_with_singletons.tsv`.
`eps_b3_bulk_only.tsv` shows the production run before linker attachment.

Both curves end with `total_clusters` and `total_signatures`, the predicted clusters and signatures of
the full block at each EPS. Use them to match cluster counts between models. A bulk-route run without
`--max-subblocks` clusters subblocks that hold no gold too, so the totals cover the full block. A
`--max-subblocks` smoke run leaves both columns empty.

## Compare two models

Write full-block assignments with `--write-assignments` for both models on the same requests. Because
per-dataset sweeps share the `assignments_eps_*.parquet` filename, build a `{"blocks": {block: file}}`
manifest for each arm (or place `<block>.parquet` files in one directory) and score them with
`compare_assignments.py`, which checks that both sides hold the exact frozen block set and signature IDs
and reports the [acceptance card](release.md#acceptance-card) rows pooled and per freeze size band.

~~~powershell
uv run --offline --no-sync python -m scripts.eps.compare_assignments `
  --candidate $CandidateManifest --incumbent $IncumbentManifest `
  --identity-evidence $Evidence --block-role-assignments $Roles --role dev_test `
  --arrow-root $ArrowRoot --output-json "$EpsRun/compare.json"
~~~

Pass `--external-labels` instead of the ledger to score a parquet of `signature_id` and `orcid`.
Both [large-join checks](release.md#acceptance-card) require **more than** `--large-merge-pairs`
(default 5,000) new pairs. `--min-fragment-size` (default 20) applies to the smaller piece for a
fragment join and to all signatures outside the largest piece for a snowball. Only clusters without
a flagged fragment join can be snowballs. Changing the floor changes both lists. Use a distinct
`--output-json` path per comparison; the command overwrites an existing report.

## Apply the reviewed settings

~~~powershell
uv run --offline --no-sync python scripts/eps/apply_reviewed_eps.py `
  --source-model $Candidate --output-model $ReviewedModel --eps $ReviewedEps `
  --gate-cutoffs $ReviewedFull $ReviewedInit
~~~

Use `--close-pair BONUS DISTANCE` to set reviewed close-pair settings, `--large-merge LOW_EPS MIN_SIZE` to set
or `--no-large-merge` to remove Large-Merge Cut (`LMC_piece`) settings (inherited from the source model when omitted),
`--gate-cutoffs T_FULL T_INIT` to set reviewed linker cutoffs, and `--release-version` to set the
bundle version. The command reloads the staged complete model, verifies the original booster hashes,
and prints a summary of the changed settings. Stamped cutoffs remove the provisional-cutoffs marker. Repeat the affected evaluations
with the reviewed model before release.

## Recorded release decisions

These historical decisions used the 1.3–1.4 models, populations, and review rules.

| Release | Linkage | Reviewed EPS | Key metrics | Review population and caveats |
| --- | --- | --- | --- | --- |
| `1.3` (2026-10-19) | Plain average linkage | `0.53` | Signature-weighted (2 × B3 precision + B3 recall) / 3 peaked at 90.09%, versus 88.99% at `0.57`. Benchmark outer-test B3 F1 rose from 0.963514 to 0.964372. | Nine internal exports outside the public snapshot. New `a_khan`, `a_silva`, and `j_smith` had ORCID references. Claimed blocks were `f_matsen`, `s_feldman`, `s_gupta`, `s_park`, `s_lee`, and `h_wang`. The same references selected and assessed EPS. |
| `1.3.1` | Same boosters and linker as `1.3`. Close-pair bonus `8` below `0.05`. | `0.40` | Pooled ORCID-B3 F1 peaked at 0.9317 over ten EPS values from `0.30` to `0.53`. Signature-weighted benchmark outer-test precision rose from 0.973500 to 0.978019, recall from 0.956478 to 0.959062, and F1 from 0.964702 to 0.968204. | Validation selected EPS with tolerance `0.001`, and the seven giants passed the same tolerance check. Validation F1 varied by less than 0.001 from `0.40` to `0.53`. Outer-test curves were inspected during development. |
| `1.4` (2026-11-23) | Retrained boosters (fixed-parameter refit) and linker. Close-pair bonus `8` below `0.05`. | `0.38` | Production route at the 15,000 limit on six giants: pooled ORCID-B3 F1 0.920700 at `0.38`, 0.000454 below the best (`0.40`). On all 152,819 gold-ORCID signatures of those giants, `0.38` was best (0.932566). Benchmark overlap F1 0.967360. | Rule: the most precise EPS within `0.001` of the best pooled giant F1. The development reference dropped every author with a final-test linker query, which removed 552 of 582 authors with ≥50 records; the all-author check confirmed `0.38`. On 27 fresh held-out production blocks (64,770 reference signatures), `1.4` at `0.38` scored 0.94790 vs `1.3.2` at `0.40` 0.94874 (difference −0.084 pts, 95% CI [−0.413, +0.243]); `0.38` led on Batches 1–3, while the cumulative 27-block curve peaked at `0.46` (0.94909, 0.00119 above `0.38`, exceeding the 0.001 tolerance used on the selection set). |
