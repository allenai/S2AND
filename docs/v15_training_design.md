# S2AND 1.5 training design

See the [release runbook](release.md) for the execution order and [public refit](reproduce.md)
for reproducing an already reviewed model.

## Default 1.5 baseline

Search both pairwise heads from scratch on the new data. Compare the AUC winners with a
[fresh refit of the historical large-block control](eps_calibration.md#compare-frozen-fits)
on two paired seeds. Refit the AUC winners at the preselected release seed with
[`B + L` supervision](release.md#main-head-production-supervision-b--l-15-baseline) added to the
`main` head at `repeat = 6`, with the default 3/50/1500 `B` caps. The `nameless` training rows are
unchanged. This is an owner baseline decision: without `B + L` the searched recipe failed the 1.4
acceptance card, while `B + L` won Gold author unhappiness at deployment and at matched cluster
counts on `eps_cal` and won the blind event review on count-matched non-giants.
Average distances equally, use average linkage with the reviewed close-pair and large-merge
rules, and fit one G0 linker without `c3` negatives. Select a global EPS for the complete model.
Shipped 1.4 supplies the comparison on rebuilt requests. Neither its assignments nor the old
pilot optimum supplies training truth.

## Which labels count

| Source | Use in the baseline release |
| --- | --- |
| Corrected S2AND labels and uncertainty masks | Fit on the pinned training folds of AMiner, ArnetMiner, INSPIRE, KISTI, PubMed, Qian and zbMATH. Average their seven validation AUCs equally. Report the classic outer test after freeze. |
| `B + L` main-head supervision | Training only, `main` head only. `B` samples Gold ORCID pairs from `pairwise_fit` blocks; `L` adds clean direct judged pairs on those blocks. The release publishes only their numeric features and labels. |
| Accepted augmentation, including MEDLINE fixed pairs | Training only. Check provenance and training membership, including MEDLINE labels and splits. The earlier augmented set had 131,258 distinct training pairs including 1,274 MEDLINE pairs. Recount after gating. |
| Gold ORCID v2 | Use eligible scored identities in the role below. An absent label supplies no negative. Confirmed name, paper and slot corrections go into the frozen evidence first. |
| Deposited ORCIDs, reviewed errors and identity audits | Screen conflicts, eligibility and control purity. A deposit alone cannot supply a positive label. The 485 previously reviewed ORCID pairs in Panel 12P implicated 3,700 apparent false joins. Reconcile each confirmed error to its current signature before excluding it. |
| Historical bank and Pilot-100 | Check recurring failures on development after the fresh draw. [Archive rules and counts](judged_bank.md#look-up-old-failures) keep controls, training exposure and group questions out of the direct-pair panel. |
| November manual records, earlier mining and disagreement studies | Use [re-attached manual labels](../scripts/intake/README.md#re-attach-corpus-manual-labels) and prior evidence for case review. The 556-pair comparison, 215-item marginal review, 177-item large-event audit and group judgments have different units and can overlap. |
| Shipped 1.4 and its training inventory | Check overlap before fitting. Recover the historical control's parameters for a fresh development refit. Use the shipped model itself to compare assignments and linker actions on the same masked requests at each model's own settings. |

**Fresh evidence** comes from unresolved eligibility corrections, the two cutoff curves, the
ordinary development sample, count-triggered event review, unresolved large events and the final
linker disagreements. A web-assisted model such as Sol can fill one of two independent judge slots.
No new judgments enter the head searches or individual EPS trials.

## Freeze block roles

Freeze one role per canonical block in `assignments.json`. These are planning targets on the
new snapshot. Verify actual block, label, giant and origin coverage before fitting.

| Role | Target | What Gold can decide |
| --- | --- | --- |
| `pairwise_fit` | Non-giant blocks for the baseline (giant cap 0) | Main-head `B + L` pairwise supervision blocks, kept disjoint from `fit_pool` so linker distances remain out-of-sample. |
| `fit_pool` | About 110 | Linker training labels including constructed whole-author holdouts. Reserve the pairwise validation fold for separate mining experiments. |
| `eps_cal` | About 40, aiming for 10–15 giants where available | EPS selection. Each block must have a repeated scored identity. Check concentration before fitting. |
| `gate_thresh` | 25–30 (with `max_per_block` weighted cap in `draw.py`) | Eligibility and control verification for the cutoff study. Sample unlabeled queries too. |
| `dev_test` | About 40 fresh plus pins, at least 30 giants total | Paired scorecard, diagnostics and historical refit comparison. Pin legacy 1.4 giants and all 27 Batch 1–6 blocks. |
| `final_test` | About 200 fresh, including about 60 giants | One sealed scorecard and independent blind linker comparison. |

Use Gold development blocks for the development roles (`pairwise_fit`, `fit_pool`, `eps_cal`,
`gate_thresh`, `dev_test`) and holdout blocks for `final_test`. Stratify
by size and surname origin. Use `<=1000`, `1001-15000` and `>15000` for the card. Exclude
`f matsen`. Resolve pin and source-split conflicts before freezing. A cross-role identity cannot
supply labels or judged endpoints. Ineligible mentions can remain full-request context.

### Exclude historical exposures

Build a private `history.json` from the original inventories. Each named source lists normalized
block names and any known ORCIDs. This is a structural example only.

~~~json
{
  "sources": {
    "previous_replay": {"blocks": ["a khan"], "orcids": []}
  },
  "promotion_blocks": []
}
~~~

Include 1.4 linker training, prior replays and gate studies, the 28 recreation blocks, both
judgment archives, 287 small blocks, 64 spent pilot holdouts, 162 large-merge confirmation
blocks, joint-search panels and any other examined cases. Deduplicate across sources. Inventory
completeness requires owner review. The allocator also checks current deposited and rejected
identities and excludes overlap with development or reserved promotion blocks. Reserve a separate
promotion sample outside all five roles, stratified at 50–6,000, 6,001–15,000 and >15,000.
Keep promotion and final identities separate. The final role requires the historical inventory digest.

### Intake and allocation

From one snapshot export full Arrow requests for every candidate block and incremental requests
with production `cluster_seeds` for gate, development and final. For natural arrivals export unique
`cluster_block_key`, `corpus_paper_id`, `position` rows with `inserted`, `updated` and `clusterer`
from `content_ext.paper_authors`. Keep the timestamped Parquet and request directories separate
by role. Use the snapshot's paper and abstract allowlists throughout.

~~~bash
LINKER="$WORK/linker"
uv run --offline --no-sync python -m scripts.intake.requests_to_datasets requests/full \
  --output-root "$LINKER/requests" --name-counts-index "$WORK/name_counts_index" \
  --allowed-papers s2ag-papers.json --abstract-allowed-papers shareable-abstracts.json
uv run --offline --no-sync python -m scripts.intake.build_identity_evidence \
  --snapshot "$LINKER/requests" --gold-parquet gold/labels.parquet --output-dir "$LINKER/evidence"
uv run --offline --no-sync python -m scripts.intake.build_freeze_input \
  --identity-evidence "$LINKER/evidence/manifest.json" --gold-blocks gold/blocks.parquet \
  --surname-origin-csv surname_origin.csv --output blocks.parquet
uv run --offline --no-sync python -m scripts.intake.assign_block_roles \
  --blocks blocks.parquet --identity-evidence "$LINKER/evidence/manifest.json" --targets-json targets.json \
  --extra-pins-json reviewed-blocks.json --giant-caps-json giant-caps.json --holdout-exclusions history.json \
  --pairwise-validation-fraction 0.15 --output-dir "$LINKER/freeze"
uv run --offline --no-sync python -m scripts.intake.build_v14_training_inventory \
  --gold-parquet "$V14_GOLD" --linker-source-root "$V14_LINKER_SOURCE" --output "$RUN/training14.parquet"
uv run --offline --no-sync python -m scripts.intake.check_v14_training_overlap \
  --identity-evidence "$LINKER/evidence/manifest.json" --block-role-assignments "$LINKER/freeze/assignments.json" \
  --training-parquet "$RUN/training14.parquet" > "$RUN/overlap.json"
~~~

Repeat `--linker-source-root` and add `--private-labels` for additional 1.4 sources as needed.
Check signature, paper-position and ORCID overlap. Benchmark IDs are dataset-local, so this check
cannot establish benchmark independence.

Supply confirmed block-specific `--reviewed-errors-json` to the evidence builder. Check join
errors, vetoes, collisions and missing exports. Defaults exclude blocks above 2% join errors
or 10% missing export rows. On exclusions, re-ingest the accepted cohort in a clean fit root.
The allocator rejects a paper and author position appearing in two assigned blocks, even
without an ORCID. Check the export dates and both author lists. Re-export inconsistent
requests from one snapshot. For a confirmed source error, mark the affected signatures
in the review file and rebuild the evidence before freezing. Reviewed mentions remain in
full requests but cannot supply fitting labels, evaluation labels or blind questions.
Use the surname file's `surname`, `broad` and `fine` columns. Explicit `fine=slavic` takes
precedence. All other rows retain `broad`. Eastern European rows require a nonempty `fine`
value. A fresh copy of a master must reproduce its strata. Check the actual 6,001–15,000
slices after allocation since the allocator has one 1,001–15,000 band. Supply role-to-count
maps for targets and giant caps. Giants fill the capped roles before other blocks. The
allocator lists any giant left in no role under `unassigned_giants` and warns.
On the first freeze, include `a ferrari`, `a kruk` and `p wojciechowski` as explicit
`dev_test` entries in `reviewed-blocks.json` so a missing sentinel fails allocation. The
allocator reserves them whenever present. A mock or partial snapshot may lack a sentinel:
drop only the absent names from that run's pin file and record them. The release keeps all three.
The role reader also rejects earlier assignments and fit-pool projections that place exposed
names in training. Resolve conflicts with prior
assignments or source splits before fitting. Pin leakage-test blocks with `--fit-pool-blocks`.

For an append, reuse the snapshot policy, index and gold file. Append evidence with `--append`,
rebuild the block input and pass `--pinned-roles-json` with the prior file and the same exposure
inventory. Rebuild artifacts bound to changed assignments. To reproduce an existing master use
`--fresh --pinned-roles-json` on the same evidence. Rebuild from intake for policy changes.
A freeze binds the intake to its `assignments.json`. To reallocate a mock or rehearsal intake
without a re-ingest, pass that file to `--replace-freeze-binding` with a new `--output-dir`.
The new manifest records the replaced digest. A freeze holding `final_test` blocks cannot be replaced.

## Freeze linker tasks

Cluster the eligible fitting seeds with hidden ORCIDs at the declared training cut. Keep at least
half the scored mentions as seeds. Construct native top-25 windows, checking all target members
for conflicting identities. For constructed abstentions, hold out whole authors before retrieval.
G0 trains only on gold-scored candidates. Use the existing 53-feature target. Feature contract 4
treats 1601 and 1800 as missing years, retains NaNs and uses SPECTER for usable English or
undetected titles.

Only `fit_pool` enters task construction. The private task manifest binds pairwise scoring, the
feature contract, index, seeds and windows. Public data projects the ordered fitting rows, seed
memberships, requests and fit roles. `fit_pool_task_content_sha256` binds that projection to the
ranker. A fit with `--max-query-groups-per-table` is diagnostic. All gate questions come from
the separate runtime replay.

## Review production EPS

[Calibrate](eps_calibration.md#select-one-global-eps) every complete fit on `eps_cal`.
Check the [acceptance card](release.md#acceptance-card) on development data with the frozen cut.
The ordinary sample draws 50 eligible pairs per direction and size band or all if fewer. Exclude
flagged profiles, keep fully Gold-labeled changes in a separate census and use a blind sample for
missing labels. For candidate-only joins charge +2 for different and −1 for same. Reverse signs
for splits. Half credit for undecided gives +0.5 or −0.5. Expand by inverse inclusion probability
and bootstrap paired blocks. A supported wholly positive interval requires a documented
[case review](release.md#record-case-reviews). Inconclusive results give no assurance about rare harms.

A cluster count has no cost of its own, so a count change is not a bar. When the count moves by
more than 2% pooled or in a size band, the development draw adds an event review next to the
ordinary sample. It reviews candidate-only joins and candidate-only splits, whichever way the
count moved, because the net count hides the two flows behind it. On the trial's development
blocks a 5.6% rise was 141,860 pieces split off and 124,157 pieces joined.
Pieces of flagged profiles are events too. Only the Gold false-join spikes and the 10 largest
flagged profiles per direction also need a whole-profile [case review](release.md#record-case-reviews).

An event is one piece set against the largest piece of its changed profile. A profile that one
arm holds whole and the other holds in `k` pieces gives `k − 1` events, so the events count
the pieces the candidate removed or added. The draw takes 40 events from each size band, or all
if a band has fewer, with equal probability inside a band. Each question compares one random
eligible record of the piece with up to five eligible records of the largest piece.

An event is decided when at least one judge commits and none commits the other way, as in the
[cutoff study](judged_bank.md#freeze-verdicts-and-check-judges). Each judge's own committed
answers must then be right on at least 90% of either control class. Each event expands by the
inverse of its band's sampling rate.

Both directions are scored together in the pair cost above. A candidate join costs +2 when the
pieces are different people and −1 when they are the same person. A candidate split costs +1 when
they are the same person and −2 when they are different, because the incumbent then made the wrong
join. An undecided event costs half way, +0.5 or −0.5. The review reports the net cost per 100
events, its 95% interval from resampling whole blocks of both directions together, the implied net
cost over all eligible events and the same estimate per band. A decided-only estimate shows how far
undecided events could pull the result. Either interval wholly above zero is worse. A worse or
inconclusive event review holds development. An unresolved interval that straddles zero does not.

Each direction also reports its wrong share with an interval, as a diagnostic. The share does not
bind, because most events move a piece that both arms place somewhere. In the real 195-block
`dev_test` study of 2026-12-17, 62% of the candidate's 124,157 joins were wrong, and the incumbent
was wrong on 68% of the 141,860 joins that the candidate split. Fixed limits of 15% and 30% held
the candidate though the incumbent fails them worse. The net cost was −8.7 per 100 events
(95% interval −37.4 to +6.9), unresolved.

Each direction with events needs [decisive support](judged_bank.md#decisive-support): half its
drawn events decided by number and by weight, in at least two blocks. The combined review also
needs decided events in two blocks and in at least 1,950 of 2,000 resamples. A direction with no
events needs no support, and a review with no events passes. A sealed count change is reported
and does not stop release, because judges see development changes only.

The rule replaced a ±2% count bar on 2026-12-17. In the 1.5 mock trial a B+L candidate raised
the non-giant count by 18.6%. Blind judges found about 15% of its new singletons wrong
(95% interval 6% to 24%, 120 items), while the 33 of them that Gold could grade were 85% wrong.
Those 33 are the 0.4% of new singletons with scored Gold, and the judges agreed with Gold on them.
The first version drew 60 events from all pairs of pieces, so a profile in `k` pieces counted
`k(k − 1)/2` times. It needed both judges to agree, used a Wilson interval and had no floor on
decided events. A rehearsal on 12 blocks left 28 of its 60 events undecided.

## Model upgrade experiment

Use this procedure for recipe or assignment-rule changes after 1.5, such as publication-team
splitting, or changes to the `B + L` repeat, caps or sources. Define `C` as the frozen reference
recipe including `B + L` at `repeat = 6` and the [baseline large-merge rule](release.md#fit-the-linker). Retain historical
pilot definitions in earlier reports.

1. Before fitting, register the primary metric, cohorts, seeds, grid, averaging, tolerances and
   failure actions with the owner. Preselect the blind and release seeds and freeze the separate
   promotion holdout's comparator, seed scope and criteria. Specify extra seeds in advance if a
   sentinel margin falls within one grid step. Three seeds catch a one-in-eight risk only 33% of
   the time.
2. Pair candidate and incumbent at each of three seeds. For new fits use
   `train_pairwise --fixed-parameters ... --model-seed`. Reuse unchanged heads only with verified
   model, task and seed bindings. If `fit_pool` or `cluster_seeds` changes, rebuild affected downstream inputs.
3. Freeze each deployment cut on `eps_cal`. Compare them first on `dev_test`. For the forward
   check, move only the candidate to match `C`'s deployed cluster count. Reverse by moving only
   `C`. Count clusters over all signatures per seed in small (≤6,000), bulk (6,001–15,000)
   and giant (>15,000) blocks, then separately pooled. Bracket the target on the registered grid and
   minimize the absolute count gap. Break ties by proximity to the moving model's deployment
   cut, then lower EPS. Check the fixed close-pair bonus at the shifted scale. Never select a
   cut by development loss.
4. Apply the [clustering rows](#which-cards-to-run) and [upgrade criteria](#upgrade-criteria)
   on all three seeds. A reverse-match gain cannot replace a forward win.
5. On `dev_test` only, compare each deployment and matched cut to itself plus 0.02.
   [Account for every flagged event](#large-events-on-development) before blind judging.
6. Complete the [blind comparisons](#blind-upgrade-comparisons) and any required
   [linker study](#which-cards-to-run) on the preselected blind seed, including small blocks
   and production-route giants. Only after all development gates pass,
   open the separate promotion holdout once for the finalist. Apply the registered criteria.
7. Advance only the passing recipe and preselected release seed to final acceptance against shipped
   1.4. Do not substitute a better-scoring seed.

For a new post-link rule, also agree on peak memory and any stricter latency limits with the
owner before testing. Match installed results to the reference by signature membership,
including routed giants, attachment, corrections and standalone incremental calls.

Build the development grid with `scripts.eps.sweep_eps_on_linking_gold` using
`--role dev_test --route production --write-assignments`, the same extended grid for each
block and `--output-dir "$DEV_GRID/$DATASET"`. Use the complete gated model bound to the last
stable calibration's `selection.json` for that arm. Verify that deployment memberships match
the stamped replay, including giant attachment. Never relabel a sealed dataset.

### Which cards to run

For each fit seed, give `scripts.eps.compare_assignments` two full `dev_test` manifests
with `--role dev_test`, the frozen ledger and the registered bootstrap seed. Each manifest's
`blocks` maps every block key to its saved assignment file at the specified cut. Verify
each digest against the grid summary. Keep the paired inputs and outputs with their seed.
Omit `--draw` here. Use the [dedicated draw](#blind-upgrade-comparisons) for confirmation.

| Comparison with full `C` | Required on each seed |
| --- | --- |
| Both arms at deployment | Record all counts and apply the calibrated +8% cap. Apply the [card](release.md#acceptance-card) limits for repeated-Gold B³ and singleton-inclusive unweighted unhappiness. Review every flagged join, split and snowball. |
| Forward and reverse, using each block's cohort cut | Apply the card's ±2% pooled and band count limits, both numeric quality rows and the same event census. Apply the tighter forward cohort limit and matched slice checks below. |
| Separate pooled forward and reverse matches | Record the same clustering rows and audit events at the single global matched cut. Keep these results separate from cohort matches. Use the pooled reverse partition in the blind study. |

The assignment card reports the baseline bars automatically. Use the count rule for the
comparison in the table. Missing bands, missing required labels or unresolved events hold
promotion. Check [singletons](#singleton-review) and [namesakes](#namesake-checks) separately.

**Linker evidence** comes from the deployed models on the blind seed. Compare paired natural
`dev_test` replays against full `C` whenever the ranker, thresholds, inputs, targets or actions
can change. Run `scripts.judging.draw linker --role dev_test` on those two replays, then
[package and score](judged_bank.md#build-a-package) the separate study under the
[4:1 rule](#validate-on-fresh-blocks), substituting `C` for 1.4. Verified unchanged inputs
and actions need only a parity record. Never request fresh linker judgments at matched or
stress cuts, or on each fit seed. The baseline `linker-check.json` tests coverage only.
The [sealed study](release.md#sealed-comparison) still runs once against shipped 1.4 on the
reviewed release model.

### Upgrade criteria

Use paired whole-block bootstraps. `evaluate_clustering.py` reports deployment-cut uncertainty,
false joins and singleton swallowing. Record the matched counts, sentinel checks and blind
results separately. Missing evidence holds promotion. Preserve the calibrated results and
the [separate holdout manifest](#exclude-historical-exposures).

| Check | Pass criterion |
| --- | --- |
| Counts | Cap the calibrated increase at 8% over `C`. For the forward comparison, match all-signature counts within ±1% per cohort at each seed. Report the reverse and pooled matches too. |
| [Log-weighted unhappiness](eps_calibration.md#select-one-global-eps) | Require the same direction on all three seeds, mean change below zero, and a 95% upper bound below zero on at least two seeds in small or bulk. Require no significant regression in any cohort including giants and a mean gain over the [supported count range](#supported-count-range). |
| Count drift by slice | Stay within ±3% of `C` at matched counts on every seed for East Asian bulk, Slavic bulk, small ≤1,000, small 1,001–6,000 and giants. |
| False joins | At matched counts, limit increases in both distinct-ORCID pairs and the subset sharing an identical canonical non-initial first name to 10% pooled and per slice on every seed. |
| Singletons | [No net increase across the three paired seeds](#singleton-review). A one-person rise on a seed requires review. A larger rise fails. |
| Sentinel pairs | [Protect all three namesakes](#namesake-checks) at deployment, matched cuts and under stress. Verify any apparent margin loss from count matching by membership. |
| [Inference time](#measure-upgrade-inference-time) | At most 10% extra end-to-end prediction time over the frozen upgrade reference on the registered workload. |

Use mixed weight 1.5 for the primary metric. Report 1 and 2 as sensitivities alongside
B³ F1, author F1 and unweighted unhappiness.

Read `paired.scopes` on each card and `scopes.*.by_seed` on the multi-fit report. Cohorts
are `<=6000`, `6001-15000` and `>15000`. The five slices are `<=1000`, `1001-6000`,
`6001-15000/East Asian`, `6001-15000/Slavic` and `>15000`. Use the frozen surname origin.
Hold on any `unmeasured_upgrade_scopes`. Check `over_3pct_drift` in each slice and
`over_10pct_increase` there and pooled. A zero reference permits zero new false joins.
These extra limits apply only to upgrades.

### Supported count range

Register the following rule before fitting. Determine the range from counts alone, before
reading development losses. Use only physical production cuts **above 0.32** for matches
and the sweep. At or below 0.32 the large-merge rule is inactive. Those cuts are diagnostic.

1. In each seed and each of small, bulk, giant and pooled, divide both arms' all-signature
   cluster counts by the count at `C`'s own calibrated cut for that seed and population.
2. Intersect all observed min–max intervals with [0.970, 1.080]. Keep **every** multiple
   of 0.005 in the intersection. Require a target on each side of 1.000 and at least
   0.030 total width (seven targets). Otherwise hold. Only a preregistered count-based
   grid extension may add support. Never extrapolate or trim based on loss.
3. For each arm, seed and population, order cuts by count. At duplicate counts prefer
   the cut nearest that arm's deployment, then lower EPS. Linearly interpolate pooled
   author loss between adjacent observed counts for each target. Average candidate minus
   `C` equally over targets, then seeds. Require a negative pooled mean and show each
   cohort. Use actual cuts for every card, stress test and blind comparison.

The sweep tests robustness. It cannot select EPS, replace the forward match or waive
the +8% calibrated count cap.

### Singleton review

Use the same score-eligible identities across both arms and all seeds. A singleton has one
eligible mention in its block and is swallowed when its profile contains at least two other
eligible mentions. Hold if there are no eligible singletons. Record newly swallowed and
recovered signatures by seed and slice. For deployment, forward and reverse separately, sum
candidate minus reference swallowed counts across seeds. Stop if the sum is positive or any
seed rises by more than one.

A 0.001 EPS step around the historical 0.38 cut moved the net count by at most one of
2,541 singletons on 313 development blocks. For a rise of one, review **every newly swallowed
signature on that seed**, including changes hidden by recoveries. Require independent evidence
for each assignment. Confirmed harm stops the upgrade and uncertainty holds it. Keep the
original scores and label masks.

### Namesake checks

At [role allocation](#intake-and-allocation), pin `a ferrari`, `a kruk` and `p wojciechowski`
to `dev_test`. Freeze two disjoint, nonempty sets of signature IDs per block before fitting.
On each seed use the same extended grid for both recipes, including both deployment and
matched cuts and their exact +0.02 points. Contact means a cluster contains a signature
from each side. Record the first observed contact or report no contact through the highest
tested cut. Missing anchors or incomplete coverage hold the check.

Use **margin = first contact − that arm's operating cut**. Compare deployment with
deployment, candidate forward with deployed `C`, and deployed candidate with reverse
`C`. Register the same relative offsets for both arms, including zero and +0.02, and
include the corresponding actual cuts on the grid. Compare every cluster touching either
anchor set, including unlabeled signatures. Ignore cluster numbering.

- Stop on any candidate `a kruk` contact, any new candidate contact while `C` stays
  separate through the same relative horizon, or candidate contact at or below any
  protected operating cut plus 0.02. A smaller deployment margin always fails.
- When both make contact, a smaller matched margin fails unless the **only** loss comes
  from moving the matching cut. Prove equal deployment margins and identical anchored
  memberships at every aligned deployment offset through first contact. A different path
  invalidates that exception. Keep the observed matched loss in the record.
- An earlier absolute EPS alone triggers a membership check. For example, 0.380/0.430
  becoming 0.360/0.410 preserves 0.050 of separation. With the same aligned path and no
  other failure, record a scale shift. Review unexplained path changes independently.
  Unresolved changes or insufficient relative coverage hold. Never assign a numerical
  margin to a censored contact.

### Large events on development

Review all deployment flags under the [case rules](release.md#record-case-reviews).
For a join flagged only by count matching, record a cutoff effect in place of a new incident
only if both models deploy at the same EPS, `C` already joins every affected pair at the
higher comparison cut and the candidate introduces none of those pairs at deployment.
Check the whole profile, including unlabeled fragments. Keep these pairs in all scores
and blind sampling frames. Any other matched flag needs the usual review.

For stress flags, reuse a resolved review only when a single reviewed event covers every
changed pair in the same direction. Audit new or enlarged events. Equal volumes alone
cannot establish coverage. Unresolved flags block promotion. These attribution rules never
waive a numeric limit or a release review against shipped 1.4.

### Measure upgrade inference time

Before running an upgrade, freeze a representative `dev_test` workload and repetition
count (`TIMING_RUNS`). Include every size band, routable giants and natural arrivals.
Verified quiet blocks contribute full clustering time and zero incremental time.
If all giants are quiet, the timing covers giant clustering but says nothing about
incremental requests on giants.
An entirely quiet workload cannot establish the upgrade budget. Use the same machine,
thread allocation, memory limit, batching threshold and arrival requests for both arms.
Compare the complete candidate and the complete upgrade reference at their own deployment
cuts on the preselected release seed. Use `UPGRADE` and `REFERENCE` for those model paths.
The earlier pairwise control omits the linker and cannot supply this reference.

~~~bash
for arm in candidate reference; do
  model="$UPGRADE"
  if [[ "$arm" == reference ]]; then model="$REFERENCE"; fi
  uv run --offline --no-sync python -m scripts.linker.replay \
    "${LEDGER[@]}" "${RESOURCES[@]}" --role dev_test --model-path "$model" \
    --incremental-requests "$INCREMENTAL_ROOT/dev_test" --arrivals "$ARRIVAL_ROOT/dev_test.parquet" \
    --since "$SINCE" --until "$UNTIL" --requests-per-block "$REQUESTS_PER_BLOCK" \
    --timing-runs "$TIMING_RUNS" --output-dir "$RUN/timing/$arm"
done
uv run --offline --no-sync python -m scripts.eps.compare_assignments \
  "${LEDGER[@]}" --role dev_test --require-timing --seed "$DRAW_SEED" \
  --candidate "$RUN/timing/candidate/replay.json" --incumbent "$RUN/timing/reference/replay.json" \
  --output-json "$RUN/timing/card.json"
~~~

Each block's recorded replay warms the two public Arrow prediction calls. Each extra
repetition times them without capture, including full clustering, corrections, attachment
and standalone incremental linking. Model loading, masking and file writes are outside the
timer. Sum both times across the workload by repetition, then compare the two median totals.
Inspect the separate full and incremental timings too. The card flags a breach. Missing
measurements or size bands cannot clear the check. Include the cost of all extra calls in
the run budget. Never repeat sealed requests for timing.

### Blind upgrade comparisons

On the preselected blind seed keep the candidate at deployment EPS. Compare it with `C` at
deployment and at its pooled reverse match. Freeze both comparisons before drawing pairs.
Use [`draw upgrade`](judged_bank.md#draw-an-upgrade-comparison) with both complete grid
roots. It chooses the pooled reverse cut by count and compares every signature, including
unlabeled ones. Identical reference partitions share one fresh audit. Distinct partitions
require two passing comparisons. Agreement with either reference everywhere stops the
upgrade for lack of a win.

Include eligible missing-label changes from **all profiles**, including flagged fragments,
snowballs and production-route giants. Record empty directions as zero population. Judge
overlaps once and expand each sample using its own probabilities. Require
[decisive support](judged_bank.md#decisive-support) for each distinct comparison and at
least one decisive judgment in each populated direction. Follow the
[packet, retry and control requirements](judged_bank.md#web-assisted-judging-and-packet-hygiene).
When judged labels entered training, recheck a subset with a person or a different judge family.
Inspect the two largest disagreements by volume in each direction by hand.

Apply the [2:1 pair cost](#review-production-eps), including half credit for undecided cases.
For each distinct comparison require the pair-volume-weighted, paired block-bootstrap
95% upper bound of candidate minus `C` below zero both with half credit and with undecided
cases excluded. Report the sensitivity treating them as wrong merges, event- and
block-balanced results, the result without the highest-volume block per comparator,
4:1 and 3:1 costs and raw win rates by direction.
If only the deployment comparison passes, investigate a tighter cut for `C` in a separate
[development review](#review-production-eps), including blind checks of induced small-block
splits, before adding training data.

## Judge and set the gate cutoffs

Use the [cutoff procedure](eps_calibration.md#run-the-sweep) and freeze the [sampling and
judging rules](judged_bank.md) before labels arrive. Each view uses the last runtime decision
after rejections. The production scorer ranks by descending probability, ascending retrieval
rank and ascending component key.

- For `initial_only`, take the latest eligible natural arrivals with `inserted` in the UTC
  window `[since, until)`. Use production seed assignments after removing those queries.
  Without arrival logs the draw takes this view from the simulation below. Those queries
  are recent papers in giant blocks, so the cutoff then describes them and not arrivals.
- For `full`, hold out the newest whole publication years through the frozen snapshot year in
  each block. Omit undated and future-dated signatures from this simulation. Cluster older
  papers at the current selected EPS to obtain simulated seeds.
- Judge the top eligible choice, including ordinary gate abstentions. Keep retrieval misses,
  forced links, vetoes and rejections in the coverage report. A missing identity remains eligible
  unless its evidence is excluded, conflicted or crosses roles.

Label an answer when at least one judge commits and none commits the other way. Leave out
conflicts and answers nobody commits on. Per view, fit `P(same) = sigmoid(a + b × logit(score))`
on the labelled answers without sampling weights and take the score where it reaches 80%.
Require the prespecified labels and blocks within 0.10 of that crossing, inside the judged
scores. Bootstrap whole blocks 2,000 times and report the crossing with every unlabelled
answer counted each way and without the largest block. Hold if either view has no supported
crossing. Never select by matching link rates.

Judges abstain on a third to a half of initial-only questions. Counting an abstention as
half correct pulled the curve below 80% and pushed that cutoff to 0.94 in the December
rehearsal, for 0.2 points of link precision and 15 points of recall on Gold. The fit above
gave 0.835 on the same votes.

Apply the cutoffs privately, select EPS again on the same grid and stamp that selection.
The study is not repeated. New gates move the selected EPS by a grid step or two, which
changes some targets, and a rule that demanded an unchanged question frame never
converged in rehearsal. This remains calibration throughout.

Earlier studies with the 1.4 heads found an initial-only cutoff of 0.792, with flat cost
from 0.74 to 0.89. The full-name 0.80 crossing was 0.868. In an offline two-judge check
over 16 fresh blocks, full-name cost changed by −5.15 per 100, with a 95% interval of
[−6.49, −2.26]. One block supplied 41% of decisions. The earlier bank crossed at 0.738
for initial-only queries. A top-two margin failed confirmation. These are historical findings.
Rejudge both cutoffs for the new ranker.

## Validate on fresh blocks

Run the [sealed comparison](release.md#sealed-comparison) only on the reviewed seed and model.
Compare natural full-name decisions on common production seeds and initial-only attachments on
giant full requests. Both arms must cover the same inputs. Reconcile one-sided captures before
scoring. Linked targets agree on identical complete membership or an intersection of
decision-time seeds. Two abstentions also agree. Agreements cost zero and stay in the denominator.

Sample disagreements by view and direction, with a frozen minimum per nonempty cell and
proportional allocation of remaining capacity. A switch needs two blind questions and **one**
sampling weight. For each target let `p` be 1 for same, 0 for different or 0.5 for undecided.

| Action | Candidate minus 1.4 cost |
| --- | --- |
| Candidate alone links | `1 − 1.25 p_candidate` |
| 1.4 alone links | `1.25 p_incumbent − 1` |
| Switch | `p_incumbent − p_candidate` |
| Agreement | 0 |

This prices a false link at 1 and a missed valid link at 0.25. Report cost per 100 decisions
separately for each view. Expand sampled numerator and denominator together by inverse inclusion
probability, add observed agreement counts and resample 2,000 paired whole blocks. Repeat with
undecided counted wrong and excluded. Excluding either target excludes the whole switch.

Require [decisive support](judged_bank.md#decisive-support) per changed view. On supported
views a primary interval wholly above zero stops release. All three upper endpoints below zero
establish a better view. Complete paired coverage with eligible opportunities and zero
disagreements establishes parity. Hold unsupported, unmeasured or unresolved views.
A previous cutoff, fallback or replacement seed cannot rescue a failed attempt.

Check known concentration risks on development. For example, one of five historical refit seeds
added 1,935 distinct-ORCID false joins across `t takeuchi`, `j oliveira` and `m rossi` after an
affiliation stop-list change at EPS 0.38. Keep previously examined blocks out of the final draw.
