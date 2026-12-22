# S2AND next steps (`1.5.1` / `1.6`)

Clean operational checklist for shipping the full refreshed S2AND release (`1.5.1` if feature
contract 4 is unchanged; `1.6` if the feature contract changes) following the interim `1.0.0b15` /
`model 1.5` inference-only beta.
See the [release runbook](release.md) for commands, the [training design](v15_training_design.md) for evaluation and judging methods, and [negative results](negative_results.md) for rejected ideas.

## Decision rule

1. Be correct first, then as simple as high quality allows.
2. Simplify only with evidence of no quality loss. Add complexity only to fix a demonstrated error.
3. Do not stack machinery on machinery.

---

## Current status & external gate

- **Candidate quality (Dec 16–17 mock trial + Platt cutoff fix):** On the 195-block `dev_test` rehearsal, the `main`-only `B + L` candidate (`repeat = 6`, `G0` linker, one-pass Platt cutoffs `T_FULL = 0.883 / T_INIT = 0.835`, `EPS = 0.425`) cleared every numeric acceptance bar (`card_failures = []`):
  - Pooled: `Δ u_pts = −1.26 [−1.71, −0.63]` vs shipped 1.4, false joins `−22%`, B³ F1 `−0.11`, cluster drift `+5.6%`.
  - Unexposed blocks (188 blocks 1.4 never trained on): `−0.72 [−1.18, −0.31]`; 28 unexposed giants: `−0.51 [−1.13, −0.01]`.
  - Non-giant new-singleton blind audit: `14.6% [6.0%, 24.2%]` wrong splits (confirming Gold-only singletons were unrepresentative).
- **Recent closed checks:**
  - Stop-word refit (`−4` words `{science, sciences, medical, hospital}`): `eps_cal` regressed (`+0.26 u_pts`: `9.332` vs `9.074`) and `dev_test` tied (`Δ u_pts = −0.05 [−0.26, +0.14]`) with `+1.72%` extra drift and more East Asian/Slavic false joins. **Decision:** keep the current stop-word list.
  - Real 195-block `dev_test` blind event review (`607` items: `300` ordinary pairs + `240` join/split events + `68` difficulty-matched controls, two independent judge families, `98.3%` decisive agreement, controls passed `66/68`): ordinary missing-Gold changed pairs won **`−30.2 / 100 [−52.2, −14.9]`**, and paired `2:1` net event cost passed at **`−8.7 / 100 [−37.4, +6.9]`** (ahead in all three size bands: `≤1k −74.8`, `1k–15k −30.3`, `>15k −5.2`). This exposed that the prior absolute `15%` join-event bar rejected valid upgrades (`80%` of join events are re-attachments and 1.4 itself was `67.7%` wrong on the symmetric splits), leading to the paired `2:1` event-cost gate.
  - `6001–15000/Slavic` `+46.5%` audit: all 4 blocks in the slice improved `U` (`−1.87 [−3.11, −1.35]`) and cut false joins (`2,410 → 1,875`), though one block dropped `−1.37` B³ F1 with rising same-name false joins (`105 → 183`).
  - 3-fold holdout rotation over the 260 trained-only blocks (`1.30M` signatures, `20` giants; full-block Gold clustering only): pooled vs 1.4 **`Δ u_pts = −1.02 [−1.63, −0.50]`**, false joins `−41%` (`85,572 → 50,168`), B³ F1 `−0.21`, `0` failed bars (`≤1k −0.17`, `1k–15k −1.31 [−2.10, −0.59]`, `>15k −0.85 [−1.88, −0.13]`). Per-fold EPS selection (`0.42 / 0.405 / 0.46`) revealed flat-trough argmin noise on Fold 2 (`0.46` caused F1 `−0.46` and a single-block false-join spike).
  - 3-arm `B + L` ablation (`sw6`, `freshB6_dupL6`, `freshB6_swL6` vs `repeat = 6` with `3/50/1500` caps, single seed, 50-block `eps_cal`): all three arms lost to `Control r6` (`9.074`, LOO `9.093`) on both own EPS (`9.345–9.482`, LOO `9.666–9.763`) and matched cluster count (`sw6`: `+0.468 [+0.015, +0.910]`; `freshB6_dupL6`: `+0.466 [+0.131, +0.815]`; `freshB6_swL6`: `+0.307 [-0.152, +0.782]`, where its false-join drop came entirely from two blocks while same-name false joins and author mixing rose). **Decision:** keep exact `repeat = 6` with `3/50/1500` caps (zero extra code complexity).
  - Flat-trough EPS check (`smallest EPS within 0.10 u_pts of the minimum` on the 3 rotation folds, `0.41 / 0.395 / 0.41` vs argmin `0.42 / 0.405 / 0.46`): lost out-of-fold on all three folds (pooled paired `Δ u_pts = +0.109 [-0.007, +0.203]`, `8` blocks helped vs `52` hurt, statistically worse in `≤1k` `+0.136 [+0.032, +0.272]` and `>15k` `+0.130 [+0.036, +0.227]`), broke the pooled B³ F1 bar (`−0.37` pts, status `HOLD`), and did not move Fold 2's single-block false-join spike (`4,846` at every cut `0.41–0.46`). `+0.05` was also slightly worse (`+0.020 [-0.023, +0.061]`). **Decision:** keep exact argmin in `evaluate_clustering calibrate`.
  - Unconfounded Platt-vs-Platt `B + L` (`r6`, `0.883/0.835`) vs no-`B + L` (`base_platt`, `0.871/0.788`, `EPS = 0.36`) check on `eps_cal` + `dev_test` (195 blocks, single seed):
    - `base_platt @ 0.36` vs shipped 1.4 failed the card (`HOLD`: `Δ u_pts = −0.55 [−1.18, +0.45]`, pooled B³ F1 `−0.37 < −0.30`; `47` blocks helped, `62` hurt, `82` tied outside the 4 largest giants, with positive aggregate drift on non-giants `+0.27` and the other 30 giants `+0.45`) — shipping `base` alone is not a live alternative.
    - `r6` beat `base_platt` on `eps_cal` by `0.65–1.3 u_pts` at every matched cluster count (`0.325–0.455`), and at deployment (`r6 @ 0.425` vs `base_platt @ 0.36`, `+2.07%` pooled drift, `−0.08%` on all 34 giants) won Gold across all three size bands (`Δ u_pts = −0.71 [−1.22, −0.43]`, `+0.26` B³ F1, `76` blocks helped vs `31` hurt).
    - Blind study at the `eps_cal`-matched cut (`r6 @ 0.49` vs `base_platt @ 0.36`, `608` items, controls `66/68`, `98.7%` decisive agreement): on the 161 count-matched non-giants (`+3.5%` clusters, zero linker), `r6` won paired blind `event_review` significantly (`−49.9 [−80.8, −16.4]`, split error `18.3%` vs `base`'s `85%` wrong exclusive joins) and leaned better on `missing_gold` (`−19.5 [−42.9, +6.1]`; `≤1k` `−40.2 [−79.0, −3.9]`); pooled blind was unresolved (`event_review +8.2 [−21.2, +27.0]`, `missing_gold +4.7 [−35.4, +24.8]`) because `0.49` over-merged `dev_test` giants (`−11.7%` all giants, `−17.6%` on the 4 largest giants).
    - Blind study on the deployment pair (`r6 @ 0.425` vs `base_platt @ 0.36`, where all 34 giants are `−0.08%` count-matched and `85,049` merges vs `84,867` splits; `608` items, controls `67/68`, `96.8%` decisive agreement): `r6` won both blind metrics significantly — pooled `missing_gold` **`−22.9 [−55.3, −5.9]`** half (`−30.1 [−69.6, −7.7]` decided, `−25.1 [−57.6, −4.3]` worst-case; `>15k` giants **`−20.2 [−59.2, −0.9]`** half / **`−27.2 [−77.0, −2.1]`** decided) and paired `event_review` **`−24.9 [−53.6, −2.8]`** half (`−40.7 [−72.2, −14.5]` decided; ahead in every band and giant subgroup). **Decision:** `B + L` (`repeat = 6`, `3/50/1500` caps) is now the explicit 1.5 baseline in `docs/release.md` and `docs/v15_training_design.md`, with exact public refit via `write_release_bundles.py --extra-main-train` (`pairwise/extra_main_train/extra_main_train.{json,npz}`).
- **Interim `1.0.0b15` / `model 1.5` shipped (Dec 22, 2026) — now the baseline incumbent:**
  - `s2and==1.0.0b15` is live on PyPI (`v1.0.0b15` at `0e56911e`, feature contract 4, includes the 0-row `specter.arrow` empty-offsets fix `#86`) and `s3://ai2-s2-research-public/s2and/1.5/inference/` is live and immutable (`production_model_v1.5/manifest.json` SHA-256 `be6d25f4d4a73c4e5c24ba9a6767619b89172cd81f1e3f58b8a83cc781bfdbb2`, reusing the `1.4` `name_counts_index` `d3ff6450…` and packaged `orcid_prefix_counts_v1_4`; no `1.5/dataset/` bundle).
  - **Baseline switch:** All Track B formal release gates now compare the new candidate against **shipped `1.5` (`s2and==1.0.0b15`)** (`SHIPPED_MANIFEST_SHA256 = be6d25f4…dbb2`, `scripts/release/v15_reference_constraints.txt`).
  - **Successor version rule:** Use **`1.5.1`** when feature contract 4 is unchanged, or **`1.6`** if the feature contract changes. Do **not** reserve `1.0.0b16` exclusively for Track B — any runtime hotfix before Track B takes the next pre-release number.
  - **Findings & exposure from the `b15` prod-gate sprint:**
    - Full-name incremental link rate dropped `76.4% → 64.2%` (`+44%` new/duplicate profiles, Gold recall `97.3% → 92.3%`) because a 1-D cutoff on ranker probability (`t_full = 0.883`) has only `0.70` judged AUC in `[0.5, 0.9]` vs 1.4's `0.78`; lowering `t_full` triples judged false-link mass (`87 → 262`).
    - Bulk audit found `34` new vs `11` repaired severe career breaks (`≥20` mentions losing `≥30 pp` main-cluster share) and confirmed 12 of the top-20 join/split profiles are unlabeled HEP mega-collaborations.
    - **New exposure to record before the Track B `--append` freeze:** The 5 unassigned giants (`j rodrigues`, `r harris`, `r luo`, `s ahmad`, `s chowdhury`) were evaluated out-of-sample (`Δ u_pts = −1.93 [−3.69, −0.68]`, false joins `−48%`), and `dev_test` was read in additional incremental and audit checks. Record both in the exposure inventory so none of those blocks can enter `final_test`.
- **External gate (waiting):** Full-corpus production rerun. Until that finishes, do not pull new production exports. Once it completes, verify which model (`1.4` vs `1.5` or mixed bulk/incremental) produced the exported `cluster_seeds`, pull one dated refresh of our local blocks (including current incremental bundles), and export fresh unexposed blocks for `final_test`, promotion reserve, and fresh dev blocks.

---

## 1. Pre-export hardening on existing data (complete on PR #80)

All pre-export recipe checks and release-process fixes are complete on `canonical-v2-migration` (PR #80 — do **not** merge PR #80 until the full Track B release `1.5.1` / `1.6` is ready to publish from `main`, or keep `release/*` for interim beta/hotfix publications through the protected `pypi` environment):

- **Locked baseline & release-process fixes:** `B + L` (`main`-only, `repeat = 6`, `3/50/1500` caps, `nameless` untouched), `G0` linker, one-pass Platt gate cutoffs, exact argmin global `EPS`, current stop words — documented in `docs/release.md` and `docs/v15_training_design.md`, with public numeric `extra_main_train` bundle staging, unconditional final `CLEAR` enforcement for every complete model version (`write_release_bundles.py`), `1.5` incumbent reference (`v15_reference_constraints.txt`), protected `pypi` publishing on `main` and `release/*` (manual local `uv publish` removed), and PR CI enabled on all target branches (including `release/*` and `canonical-v2-migration`).
- **Pre-Track-B tooling polish (complete on PR #80):**
  - Split-side Gold-harm rule (`GOLD_SPLIT_LIMIT = 1000`) in `scripts/eps/changes.py::mandatory_profiles` and symmetric severe career-break counter (`>=20` mentions, `>=30 pp` drop, with denominator) in `scripts/eps/compare_assignments.py`.
  - Full-name / initial-only incremental link-rate, new-profile, and Gold-recall reporting in `scripts/linker/replay.py` (including `--role eps_cal --recent-years` calibration screen) and `scripts/eps/compare_assignments.py` (with an owner review trigger on `>5 pp` link-rate or `>2 pp` Gold-recall drops).
  - Weighted per-block capping (`max_per_block`, exact inclusion probabilities) in `scripts/judging/draw.py` and `25–30` block target in `docs/v15_training_design.md`.
  - 0-byte-offsets empty-`specter` fixture (Java Arrow writer encoding, PR `#86`) in `scripts/release/verification/smoke_installed_incremental_arrow.py`.
  - *(Optional preregistered challenger for Track B, separate from the locked baseline):* test a single two-input gate arm `logit(p) + log1p(candidate_size)` (with a size cap or per-size precision check, block-held-out validation under the same 4:1 cost).

---

## 2. Execute once the full-corpus rerun lands

1. **Rebuild global name counts and ORCID prefix counts first (before converting datasets or training).**
   - **Target release version:** Set `RELEASE_VERSION=1.5.1` if feature contract 4 is unchanged, or `1.6` if the feature contract changes, and freeze it in `$WORK/pairwise/model_plan.json` before training.
   - **Global `name_counts_index`:** Run `scripts.intake.counts.generate_author_counts_from_athena` (`scripts/intake/counts/README.md#global-name-count-index`: inspect plan first, verify population bounds against the refreshed `content_ext.authors` snapshot, run `--execute`, verify with `NameCountsIndex.open(..., verify=True)`) and place the new index at `$WORK/name_counts_index`. Keep the shipped-`1.5` `name_counts_index` (`d3ff6450…`) untouched beside `V15` for incumbent replay.
   - **ORCID prefix counts:** Export the refreshed sorted ORCID names CSV + guardrails JSON, run `scripts.intake.counts.generate_orcid_name_prefix_counts` (`scripts/intake/counts/README.md#orcid-prefix-evidence`), package into `s2and/data/orcid_prefix_counts_v1_5_1/` (or `v1_6/` if contract changes; **never** reuse `v1_5`), **keep `v1_4`'s SHA-256 explicitly mapped in `_PACKAGED_ORCID_PREFIX_COUNTS_DIRS` inside `s2and/orcid_prefix_counts.py` before changing `DEFAULT_ORCID_PREFIX_COUNTS_DATA_SHA256`** (otherwise shipped `model 1.5` breaks!), add the new paths to `pyproject.toml` and `verify_production_model_distributions.py`, verify with `pytest`, and commit to PR #80 before training.
   - Re-convert / re-freeze the benchmark and augmented Arrow datasets and `$WORK/pairwise/model_plan.json` against the refreshed `$WORK/name_counts_index`.
2. **Refresh existing blocks, verify seed provenance, and draw fresh holdout/dev blocks in one dated export.**
   - Export a single-date refresh of our existing blocks (full + incremental requests from the same run, cluster seeds, insertion dates, S2AG paper/abstract permissions, and receipt), plus fresh unexposed blocks for: `final_test`, the required promotion reserve (`_release_intake.py` refuses final allocation without it), ~40 fresh unexamined `dev_test` blocks, and any thin strata (e.g., `6001–15000/Slavic`), converting all request Arrow datasets against the refreshed `$WORK/name_counts_index`.
   - **Verify seed provenance before freezing:** check live ADS `/version` and run shipped `1.5` (`V15_PYTHON`, paired with `V15`'s `d3ff6450…` index) unmasked on ~5 exported blocks to confirm whether exported `cluster_seeds` match `1.5`, `1.4`, or a mixed state; rerun the Athena arrival query on the 12 rehearsal blocks to confirm `inserted` dates survived the corpus rerun (otherwise natural-arrival views will be empty).
   - Re-link existing labels onto refreshed blocks, check link retention, and run `scripts/intake/check_v14_training_overlap.py`.
3. **Enforce privacy scrubbing on all publishable datasets.**
   - Ensure every converted dataset destined for publication runs through the updated truncated-email scrubber (`c817be3f`) and verify zero residual email leaks with a broad `@`/`＠` scan.
4. **Append and freeze all six roles with pinned existing roles.**
   - Update the exposure inventory to include the 5 unassigned giants (`j rodrigues`, `r harris`, `r luo`, `s ahmad`, `s chowdhury`) and additional `dev_test` reads from the `b15` gate sprint before allocation.
   - Use `--append` with `--pinned-roles-json` (do **not** re-freeze from scratch, which would scatter existing judged `L` pairs out of `pairwise_fit`), freeze the reviewed exposure-history digest, and verify zero cross-role ORCID leakage across all six roles (`pairwise_fit`, `fit_pool`, `eps_cal`, `gate_thresh`, `dev_test`, `final_test`) plus historical exclusions via `IdentityLedger`. Expand `gate_thresh` to **25–30 blocks** with weighted per-block capping.
5. **Train, calibrate, and clear `dev_test` using the locked recipe.**
   - Run the fresh `train_pairwise` Hyperopt search (`--search-dir`, 25 trials per head) against the refreshed `name_counts_index` and ORCID prefix-count feature distributions (`docs/release.md#stage-2-train-review-and-stamp`). Keep `100k` classic + `Current Aug`, `nameless` untouched, Contract 4's `en|un` SPECTER2 gate, `close_pair = (8.0, 0.05)`, and `large_merge = (0.32, 20)`.
   - Run the locked `B + L` baseline (`--extra-main-train-repeat 6`, caps `3/50/1500`; do not re-screen `repeat ∈ {1, 3, 6}` on fresh data). **Do not** commit unconditionally to 25k new `L` labels: if expanding `L`, first test a learning curve on existing `L` (`0% / 50% / 100%`) or a small stratified `pairwise_fit` tranche using a **judge family disjoint from evaluation judges**, and scale only on demonstrated clustering gains.
   - Train the incumbent `G0` linker on the full disjoint `fit_pool` using `$CALIBRATED_BL` (no `c3` negatives; keep default `build_linker_inputs` query budget; log `--oof-folds 5`).
   - Select preliminary `EPS` under provisional gates, then run the one-pass two-judge **web-first** cutoff study on `gate_thresh` (25–30 blocks with weighted per-block cap, real natural `initial_only` + simulated `full` arrivals, finer bands near `[0.7, 1.0]`, mandatory matched controls, judges instructed to ignore Semantic Scholar author pages, medium retry on each judge's own `cannot_tell`, Platt fit) to set `(T_FULL, T_INIT)`. Inspect the `eps_cal` incremental link-rate screen before advancing.
   - Re-select one global `EPS` on `eps_cal` with the reviewed gates (exact argmin) and stamp the candidate.
   - Run full + incremental `dev_test` replay against pinned shipped **`1.5` (`V15_PYTHON`)** (reporting both full `dev_test` and the ~40 fresh unexamined dev blocks separately), complete blind event review and mandatory profile audits (`Gold join & split spikes + top-10`), inspect severe career breaks and incremental link-rate deltas, and resolve any `HOLD` from frozen evidence to reach `CLEAR` (with owner sign-off to open `final_test`).
6. **Run the sealed `final_test` comparison once and publish in exact Stage 3 order.**
   - After development `CLEAR` and owner authorization, open `final_test` once (`release.md#sealed-comparison`), including the paired `4:1` linker study, profile adjudication, and installed-wheel smoke test against shipped **`1.5`**. Resolve any `HOLD` from frozen evidence; `STOP` ends the attempt and keeps `1.5`.
   - If `CLEAR`: cut release bundles (`write_release_bundles --extra-main-train "$EXTRA_MAIN_TRAIN"`), merge/trigger the protected release workflow (`main` for `X.Y.Z` or `release/*` for a beta), accept the exact built wheel against the local bundle copy, publish and independently verify `s3://ai2-s2-research-public/s2and/$RELEASE_VERSION/{inference,dataset}/`, and only then approve the protected `pypi` environment deployment.

---

## 3. Compare models beyond standard B3

- The [acceptance card](release.md#acceptance-card) compares production replays at their deployed settings. It reports paired uncertainty in log-weighted author unhappiness (`u_pts`, `mixed_weight = 1.5`; unweighted unhappiness uses `2`), checks cluster counts, B³ and unweighted unhappiness, runs paired `2:1` blind event review on changed splits/joins, and flags severe profile spikes. Review the linker on changed decisions separately.
- [Select EPS by log-weighted author unhappiness](eps_calibration.md#select-one-global-eps). A prolific author gets more weight than a singleton, with diminishing returns for each additional paper. Sparse ORCID labels can make splitting look good and hide homonym merges.
- For [recipe upgrades](v15_training_design.md#upgrade-criteria), compare each fit at its own EPS and check matched counts separately.
- Use the [paired evaluator](eps_calibration.md#compare-frozen-fits) to separate block variation from model-seed variation.

---

## 4. Modeling findings and next experiments

Deferred until after S2AND 1.5 ships cleanly (or for v1.6). See [negative results](negative_results.md) for the full record of rejected local interventions (`Sol-Hard`, `IPW`, `c3`, `Contract 5`, `Aug_v2`, `B4` bonus withholding, per-band EPS, etc.).

### First upgrade to retest

Retest the **publication-team split** as a separate [upgrade](v15_training_design.md#model-upgrade-experiment) after freezing the 1.5 reference. It separates recurring teams within finished profiles using publication years, workplaces, coauthors, and paper similarity while keeping the 1.5 large-merge rule (`large_merge_eps = 0.32, large_merge_min_size = 20`) in both arms. Calibrate each fit independently, check broken careers in bulk first, and require blind confirmation and an end-to-end timing check on fresh rebuilt blocks.

Keep the [two-institution split](negative_results.md#name-rules-subblocking-and-attachment) in reserve.

### Post-1.5 / v1.6 modeling priorities

1. **Upstream Arrow schema expansion (primary lever):** Production Arrow requests carry `0%` real abstract text, `≥ 99.3%` missing email, and `~96.5%` missing affiliations on unlabeled false merges. Local modeling is near a ceiling under the current Arrow contract; meaningful v1.6 gains require adding real abstract text (or abstract-backed embeddings), citation/reference edges, and upstream normalized institution/ROR enrichment.
2. **Linker improvements:** Keep `G0` for 1.5 (drop `c3`; paper-only unlabeled linker training rows dropped out at `62–69%` `cannot_tell` in the boundary band). For v1.6, if upgrading `G0`'s ranker beyond its `0.957` unlabeled AUC, use **web-assisted judging** specifically in the `p ∈ [0.3, 0.8]` boundary band evaluated by an independent judge family. Only `c2` (reweighting without `query_view`) remains untested in isolation; if `T_FULL` fails on fresh data, test a two-input gate with `logit(probability)` and `log1p(cluster_size)`.
3. **Gold ORCID label repair:** Web auditing of `C@0.38` bulk false joins found `~14.6%` were Gold ORCID errors (duplicate ORCIDs and misassigned signatures); cleaning those improves both supervision and evaluation fidelity.
4. **Optional low-priority checks:** Tree-capped nameless head (`92` trees cut request latency `6–12%` if latency matters), linear blend `w ∈ {0.50, 0.55, 0.60, 0.65}` only if fresh giant gains justify a `clusterer.json`/`s2and_rust` update, and the `0.002%` joined-name constraint cleanup in `s2and_rust/src/constraints.rs`.
