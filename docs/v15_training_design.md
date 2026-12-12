# S2AND 1.5 training design

Follow the [release runbook](release.md) for the three stages and fit commands.
Use the [public refit guide](reproduce.md) with the published bundles.

## Default 1.5 baseline

Use the full [Stage 2 baseline](release.md#stage-2-train-review-and-stamp) for both heads, blend,
linkage and linker until a [model upgrade experiment](#model-upgrade-experiment) passes. Do not
carry `c3` negatives into the fresh-data retrain. [Judge both cutoffs](#judge-and-set-the-gate-cutoffs)
on the final 1.5 ranker; this is still outstanding.
[Rejected ideas](negative_results.md) · [Open items](v15_next_steps.md)

## Freeze block roles

Freeze one role per canonical block in `assignments.json` and pass it unchanged to every stage.
Score or sample an identity only when all assigned blocks holding its evidence share a role.
Keep ineligible mentions as clustering context. Only verified, score-eligible Gold ORCID labels supply truth.

Three roles carry the process. `eps_cal` is added only when an upgrade may move EPS.

| Role | Block targets | Use |
| --- | --- | --- |
| `fit_pool` | About 110 | Fit the 53-feature linker ranker. The frozen validation fold is used by pairwise mining experiments. |
| `dev_test` | About 40 fresh blocks plus pins, with at least 30 giants total | Iterate, check regressions, and run upgrade experiments. Pin the legacy 1.4 giants and the 27 Batch 1–6 blocks here as named sentinels. |
| `gate_thresh` | 10–15 plus a non-ORCID blind sample | Review the gate operating point on natural incremental requests exported with production seeds, including retrieval misses. It is a separate frozen role key in code (`block_roles.py`, `assign_block_roles.py`, and the ledger's gate veto), outside `fit_pool` and `dev_test`. |
| `final_test` | About 200 fresh blocks, including about 60 giants | Take one sealed look at the frozen candidate with verified holdout labels, the blind panel, and the classic outer-test regression report. |
| `eps_cal` (when EPS may move) | About 40 | Choose a moved EPS on blocks disjoint from `fit_pool` and `dev_test`, so EPS is not fit jointly with the upgrade on `dev_test` (internal report `ROLE_SIZING.md`). Include it in the initial freeze if an upgrade may move EPS (appending later changes the master assignment digest). Require a repeated scored ORCID per block. |

Keep three guardrails that the November 24–26 sizing and cutoff studies showed are required:

- **Giants:** Keep at least 30 giants in `dev_test` and about 60 in `final_test`.
- **Strata:** `build_freeze_input.py` stratifies every size band (`<=1000`, `1001-15000`, `>15000`) by surname origin (most `<=1000` blocks map to `other`); always keep surname-origin stratification for `>1,000` blocks and cutoff diagnostics.
- **Cutoffs:** Whenever the ranker or the cutoffs change, confirm `(t_full, t_init)` blind on `final_test`, judging only decisions where the candidate and 1.4 disagree. Never set release cutoffs by matching link rates.

Draw development roles from Gold ORCID v2 development blocks across size and surname-origin strata.
Draw `final_test` from the holdout split. Exclude `f matsen`. Pin leakage-test blocks with `--fit-pool-blocks`.
Reserve fresh blocks for final validation. The 28 recreation blocks are spent for tuning.
During the fresh corpus-database (RDS) export, also reserve a separate upgrade promotion holdout (outside
`final_test` and the current `ALLOWED_ROLES` freeze roles) for future recipe upgrades. Stratify it across
the upgrade size bands (`50–6k`, `6k–15k`, `15k+` signatures) and keep it fully disjoint from every
training, tuning, and evaluation block. The 64 small sealed blocks of the December 2026 pilot informed
model selection and are spent.

Export full Arrow requests for all candidate blocks and incremental requests with production `cluster_seeds`
for `gate_thresh`, from one snapshot. Save model and name-counts index digests. Use its Semantic Scholar
Academic Graph (S2AG) and abstract-sharing allowlists. For `gate_thresh`, export unique `cluster_block_key`, `corpus_paper_id`,
`position` rows with `inserted`, `updated`, and `clusterer` from Athena's `content_ext.paper_authors`.
Interpret timestamps in UTC and use the export window start as the inclusive cutoff.

Set `WORK` to the gated work root and place the selected count index at `WORK/name_counts_index`.
Keep permissions, source archives, Gold, and arrivals outside the linker input directories.

~~~sh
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
  --extra-pins-json reviewed-blocks.json --giant-caps-json giant-caps.json \
  --pairwise-validation-fraction 0.15 --output-dir "$LINKER/freeze"
~~~

Intake filters non-S2AG papers, preserves restricted abstracts as `Has Abstract`, hashes structured
email, and scrubs plaintext before sampling. Check the seven JSON benchmarks against the same lists every
release, even when source records are unchanged. Run the [prepared benchmark gate](../scripts/intake/README.md#prepare-the-next-data-update)
before Arrow conversion to preserve the frozen splits.
The release bundle writer always scans for plaintext.
Supply reviewed signature vetoes with `--reviewed-errors-json`. Inspect per-block join and exclusion counts.
Evidence excludes blocks above 2% join errors or 10% missing export rows by default.
If any block is excluded, re-intake the accepted cohort in a clean fit root before freezing. Rejected joins veto affected
mentions. Same-paper ambiguities also veto mentions and are counted separately.
The surname CSV requires `surname` and `broad`. Set role targets in `targets.json` and role caps for blocks
above 15,000 signatures in `giant-caps.json`. Check freeze shortfalls and cross-role counts.

To append, reuse the index and allowlists, append evidence with `--append` and the same gold file, and rebuild
the freeze input. Pass the prior assignment with `--pinned-roles-json` to preserve roles and validation folds.
Rebuild hash-bound artifacts after a change to the master. Use `--fresh --pinned-roles-json` on the same
evidence and blocks to reproduce the master.
Rebuild evidence and freeze after an ORCID exclusion policy change.

Check sealed overlap with the deployed 1.4 linker using the archived training inventory and Gold
ORCID training labels. The overlap audit requires comparable corpus positions and training ORCIDs.
Benchmark IDs are dataset-local. See the [intake scripts](../scripts/README.md#15-training-data).

## Freeze linker tasks

The release fit replays the accepted pairwise recipe with `--fixed-parameters` on benchmark and
augmentation pairs. Mining is a separate experiment. Feature contract 4 treats 1601 and 1800 as missing publication years, keeps
missing features as NaN, and computes the pairwise SPECTER feature for usable English or undetected
titles.

Use the Stage 2 benchmark-calibrated pairwise model to cluster `fit_pool` seeds with ORCID hidden.
Keep at least half the scored mentions as seeds. Cluster oversized blocks inside native subblocks.
For `gate_thresh`, take the latest eligible arrivals and preserve the production seeds for remaining
mentions. Freeze native top-25 candidate windows with real names and native first tokens. Hold out
whole authors before retrieval for constructed fitting abstentions. Check purity across gold-labeled
seed members.

The fit reads private `RUN/linker-tasks/linker_tasks.json` and full assignments. The bundle writer
projects only the ordered fit rows, seed membership, matching requests, and fit roles.
Public refits use `linker/tasks/manifest.json` and the complete model. The model's
`fit_pool_task_content_sha256` binds the projected tasks to the shipped ranker. Rebuild features or
windows when their binding changes. A fit with `--max-query-groups-per-table` produces a diagnostic model.

A new linker target changes the score scale, so its bundle stays provisional until judged cutoffs are
stamped. See [Retune the linker](v15_next_steps.md#2-retune-the-linker).

## Review production EPS

For a routine refit keep the [Stage 2 pins](release.md#stage-2-train-review-and-stamp) if full-block
counts on `dev_test` pass the [drift check](release.md#acceptance-card) against shipped 1.4 (`s2and`
`1.0.0b14`) on the same blocks. Otherwise blind-judge marginal merges on `eps_cal` / `dev_test`,
never `final_test`. Judge the merges added or removed relative to the baseline EPS. Require at most
15% wrong merges and a 95% Wilson upper bound of at most 25%. Keep the full clustering population
with ORCID hidden. Use gold EPS curves as diagnostics. Merge review and pass bar (internal report
`gate_shape_blind/PASS_BAR.md`)

## Model upgrade experiment

Use the [runbook's upgrade path](release.md) for recipe or assignment-rule changes, not record
corrections. Compare with the full [Stage 2 baseline](release.md#stage-2-train-review-and-stamp),
including the large-merge cut. Plain `C` is not the incumbent.

1. Before fitting, pre-register the choices in the [promotion gates](release.md#promotion-gates-for-recipe-upgrades),
   including the release and blind seeds. Pre-register extra seeds if a sentinel margin sits within
   one grid step (three independent draws catch a 1-in-8-seed cliff merge only ~33% of the time).
2. Pair candidate and incumbent at each of three seeds. For new fits use
   `train_pairwise --fixed-parameters ... --model-seed`. Reuse unchanged heads only with verified
   model, task and seed bindings. If `fit_pool` or `cluster_seeds` changes, rebuild affected downstream inputs.
3. Match all-signature counts both ways per seed on `dev_test` over an extended EPS grid (e.g. 0.20–0.58,
   never clamped). Select by matching the candidate to the incumbent's deployed count per cohort.
   Also report the pooled match and the reverse (incumbent at the candidate's count) as diagnostics.
   If matched EPS moves beyond the registered tolerance, choose release EPS on `eps_cal`. Check for
   distortion from the fixed close-pair distance at the shifted scale.
4. Score every [acceptance card](release.md#acceptance-card) row for each seed and direction with
   `compare_assignments.py`. Require every row and promotion gate to pass. All three seeds must agree
   on the primary direction; a reverse-match gain cannot replace a forward win.
5. On `dev_test` only, compare each recipe at its matched EPS + 0.02 with itself at that matched EPS.
   Separate new large joins from existing flags for both recipes. Stop on unresolved flags.
6. Complete both blind comparisons on the preselected seed, including small-block disagreements and
   production-route `G0` giant replay. Only after all development gates pass, open the separate
   promotion holdout once for the preselected finalist. Apply the registered criteria.
7. Advance only the passing recipe and preselected release seed to final acceptance against shipped
   1.4. Do not substitute a better-scoring seed.

For a new post-link rule, agree on latency and peak memory limits with the owner before testing.
Measure both recipes on the same workload. Match installed results to the reference by signature
membership, not cluster ID, including routed giants, attachment and corrections. Check standalone
incremental calls separately. Matching pins or passing a three-signature smoke is not enough.

`sweep_eps_on_linking_gold.py --role dev_test` replays complete bundles on `dev_test` blocks for steps 3–5
(and produces the `dev_test` assignments used by step 6's blind audit; never pass a sealed holdout through
`dev_test`). Build the complete bundle for each seed first, or compare bulk assignments from a pairwise-only script.
With `--route bulk` and no `--max-subblocks`, it clusters every subblock, so `total_clusters` and
`total_signatures` cover the full block.

## Judge and set the gate cutoffs

Offline evaluation and judging use the production Rust ranking. The ranking uses descending
probability, ascending retrieval rank, and ascending component key. Judging records a distinct
alternative component when one is available. Fitted gate evaluation uses the same ordered `f64`
arithmetic and expected-cost comparison as [production inference](production_inference.md).

Set `t_full` for full-name queries and `t_init` for initial-only queries after training. Rejudge these
probability cutoffs for each release ranker. With the 1.4 heads and the refit ranker, `t_init` is 0.792
and judged cost is flat from 0.74 to 0.89 (fresh-block confirmation of `t_init` remains owed). `t_full` is
0.868, the isotonic 0.80 crossing on held-out full-name requests. On 16 fresh blocks (offline two-judge
confirmation with the 1.4 heads), it beat shipped 1.4 by 5.15 [2.26, 6.49] cost per 100 full-name decisions
(`−5.15 [−6.49, −2.26]` candidate minus shipped; `t nguyen` supplied 41% of decisions, excluding it gave
`−4.12`, and planted same-control consensus was 17/20 = 85%). Web-assisted judging of both cutoffs on the
final 1.5 ranker remains owed. Refit probabilities are overconfident on fresh full names. Use probability alone.
Full-name holdout (internal report `fullname_holdout/RESULT.md`) · Confirmation (internal report `fullname_confirm/RESULT.md`)
A top-two score margin failed independent confirmation. Cutoff result (internal report `gate_cutoff_blind/RESULT.md`) · Margin result (internal report `margin_confirm/RESULT.md`)

Use the cutoff pass bar (internal report `gate_cutoff_blind/PASS_BAR.md`) as the method. Freeze the
pass bar before building packages. Sample top candidates from final runtime decisions across probability
bands, including ordinary gate abstentions. Record inclusion probabilities and exclusion counts. After
the judge check passes, fit isotonic P(right) with inverse inclusion weights. Choose the lowest score
where the curve reaches 0.80. Give undecided items half credit and report both sensitivities from the pass bar.

1. Run `sweep_eps_on_linking_gold --capture-dir` with the production route and one explicit `--eps-values` value.
   It records attachments initiated by bulk subblocking. With frozen block roles, the sweep accepts only
   blocks in its `--role` (`eps_cal` by default, or `dev_test` or `final_test`), never `fit_pool`. Replay natural `gate_thresh` requests from the frozen query lists and seed partitions at the
   reviewed EPS with the same [decision recorder](../scripts/judging/decision_capture.py).
2. Run `judged_bank build-package --captured` with the four [packet hygiene checks](judged_bank.md#web-assisted-judging-and-packet-hygiene).
   Reserve 10–15% for planted same-person and different-person controls, including same-name different-person pairs. The bank matches query and block, then requires
   all previously shown signatures to remain and form a [strict majority of the evidence](judged_bank.md#build-a-package).
3. Give two judges from different model families (not same-family judges) the blind package in separate
   folders. Prefer [web-assisted judging](judged_bank.md#web-assisted-judging-and-packet-hygiene) with a
   medium-effort retry on `cannot_tell` and a cutoff-package-specific judge check. Freeze both verdict files
   before unblinding.
4. Run `merge-verdicts` and then `judge-check`. Stop if a judge fails the fixed bar. Freeze the control
   rules up front and keep every planted control in the check.

The bank supports a first cutoff estimate. Its initial-only bias check crossed at 0.738 versus 0.792
for the weighted cutoff sample. Bank bias check (internal report `judged_bank/README.md`) · [Bank commands](judged_bank.md)

Judge `t_full` on simulated incremental requests. In blocks that neither ranker trained on, hold out
each block's newest whole publication years as queries, and cluster the older signatures at the
reviewed EPS as seeds. Include cases where both arms abstain. Then confirm the chosen cutoff against
the incumbent on fresh blocks, judging only the decisions where they disagree. If the cutoff fails,
test a two-parameter gate on `logit(p)` and target cluster size next, not a many-feature fitted gate.
The ranker trains only on gold-scored candidates, so it is overconfident on small unlabeled clusters at runtime.

Stamp reviewed EPS and cutoffs together on the complete model in [Stage 2](release.md#stage-2-train-review-and-stamp).

## Validate on fresh blocks

Reload the reviewed bundle and verify its EPS and cutoffs. Freeze it before comparing it with shipped 1.4
on `final_test` blocks disjoint from the cutoff review. Run the 1.4 side with `s2and` `1.0.0b14`. Score
both full-block assignment sets with `compare_assignments.py` and apply the four-row
[acceptance card](release.md#acceptance-card). Deltas are candidate minus shipped.

Move EPS only by the count-match rule above, the acceptance card, and the large-join census. There is no
fixed EPS ceiling. History on recipe `C`: the 13-word affiliation stop list makes the refit trust small
affiliation overlaps more, so same-name people at one institution merge sooner above 0.38. One of five
refit seeds raised distinct-ORCID false joins on the `t takeuchi`, `j oliveira`, and `m rossi` new blocks
by 1,935 pairs (about 80%) at EPS 0.38 against a legacy-list refit. Check those blocks in the census.

When the ranker or cutoffs change, apply the blind `4:1` paired-cost rule (internal report
`step6_compare/PASS_BAR.md`) to final runtime disagreements in both views. Match linked targets
by shared decision-time seed members. Weight cost by volume and report paired block-bootstrap intervals
and the undecided sensitivities. The 28-block replay and the 20-block gold holdout used the 1.4 heads.
Complete the fresh comparison with the release bundle.
Recreation replay (internal report `step6_compare/RESULT.md`) · Gold holdout (internal report `untouched_holdout/RESULT.md`) · [Release acceptance](release.md#stage-3-publish-and-smoke)
