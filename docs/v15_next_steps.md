# S2AND 1.5 next steps

Clean operational checklist for shipping S2AND 1.5.
See the [1.5 release runbook](release.md) for commands, the [training design](v15_training_design.md) for evaluation and judging methods, and [negative results](negative_results.md) for rejected ideas.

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
- **Recent closed check:** Stop-word refit (`−4` words `{science, sciences, medical, hospital}`) finished on both `eps_cal` (`+0.26 u_pts` worse: `9.332` vs `9.074`) and `dev_test` (`Δ u_pts = −0.05 [−0.26, +0.14]` statistical tie vs control, `+1.72%` extra cluster drift, B³ F1 `−0.08`, East Asian false joins `887 → 1,038`, Slavic same-name false joins `398 → 513`). **Decision:** keep the current stop-word list; no further stop-word refits.
- **In flight on existing data:**
  - 3-fold holdout rotation over the 260 trained-only blocks (20 giants; full-block Gold clustering only) to validate recipe generalization without new exports.
- **External gate (waiting):** Full-corpus production rerun of **1.4**. Until that finishes, do not pull new production exports. Once it completes, we can replace our existing local blocks with refreshed 1.4-consistent exports (including current incremental bundles) and export any additional blocks we want—including a clean unexposed `final_test` sealed set.

---

## 1. Finish now on existing data (before fresh exports land)

Complete and merge these hardening items on PR #80 while waiting for the full-corpus 1.4 rerun:

1. **Close out the in-flight 3-fold rotation run.**
   - Read the pooled 3-fold rotation card (260 blocks) as a sanity check on recipe generalization (noting it is not a sealed release test: only 20 giants, fixed `eps_cal`/`gate_thresh`, no incremental arrivals).
   - *(Done: stop-word refit closed — keeping the current stop-word list. If `t takeuchi`-style 1-token affiliation collisions still warrant mitigation later, test a cheap zero-refit linkage replay or 1-token affiliation guard rather than pruning stop words.)*
2. **Validate the rebuilt event review with real two-judge verdicts on the 195-block `dev_test` card.**
   - The event review (`joins + splits`, `k − 1` piece weighting, stratified bands, decisive-count floor, cleaned packets without `"Has Abstract"`, and difficulty-matched controls) has only been smoke-tested with synthetic votes on 12 blocks. Run one real blind study on the full 195-block `dev_test` card to verify pass/fail behavior and audit the `6001–15000/Slavic` `+46.5%` cluster-count spike.
3. **Verify & review the PR #80 hardening commits (implemented locally; awaiting review & merge):**
   - `decision.py` mandatory profile gate narrowed from all 877 flagged profiles to Gold false-join spikes (`≥ 100` distinct-ORCID pairs) + top-10 joins + top-10 splits (`55` mandatory on `dev_test`; `harmful` on any flagged profile still stops).
   - `controls.py` / `study.py` difficulty-matching: planted controls now match the empirical shown-group size distribution and query affiliation presence rate of natural items (and read Arrow via `OSFile`).
   - `assign_block_roles.py` giant-first placement (73/73 giants placed instead of stranding 5, `F3`) + `--replace-freeze-binding` safe re-freeze (`F1`) + documented sentinel handling (`F2`).
   - `train_linker_and_finalize.py` optional `--oof-folds` block-grouped OOF report (`F17`), `archive.py` verified on real retained `bank`/`pilot100` blocks (`1,226 + 2,301` pairs, zero crashes), Windows rename/temp-dir regression tests (`F4/F5/F7/F12`), and `release.md` doc fixes (`F8/F9`).
   - Still open if needed: pinned shipped-1.4 reference venv constraints file (`F10`).
4. **Freeze and merge PR #80** once items 1–3 are reviewed and CI is green.

---

## 2. Execute once the full-corpus 1.4 rerun lands

1. **Refresh existing blocks and draw fresh sealed + thin-stratum blocks.**
   - Replace existing local blocks with a single-date 1.4-refreshed export (full + incremental requests from the same run, cluster seeds, insertion dates, name-count index, and receipt), re-linking existing labels and checking link retention.
   - Export fresh unexposed blocks for `final_test` (stratified across all four size bands, avoiding ORCID overlap with exposed blocks) plus any under-covered strata (e.g., `6001–15000/Slavic`).
2. **Enforce privacy scrubbing on all publishable datasets.**
   - Re-scrub any converted datasets destined for publication through the updated truncated-email scrubber (`c817be3f`) and verify zero residual email leaks with a broad `@`/`＠` scan (not a post-dot-only regex).
3. **Freeze roles and verify zero leakage.**
   - Freeze all five roles (`pairwise_fit`, `fit_pool`, `eps_cal`, `gate_thresh`, `dev_test`, `final_test`) plus historical exclusions on the refreshed snapshot and verify zero cross-role ORCID overlap via `IdentityLedger`.
4. **Train, calibrate, and verify on `dev_test`.**
   - Register budgets and seeds (2 seeds). Run fresh pairwise Hyperopt search (`train_pairwise.py`) keeping `100k` classic + `Current Aug`, `nameless` untouched, Contract 4's `en|un` SPECTER2 gate, `close_pair = (8.0, 0.05)`, and `large_merge = (0.32, 20)`.
   - Build `main`-only `B + L` extra training rows on `pairwise_fit` (`production_supervision.py`) and screen `repeat ∈ {1, 3, 6}` on `eps_cal`.
   - Train the incumbent `G0` linker on the full disjoint `fit_pool` (no `c3` negatives; keep default `build_linker_inputs` query budget).
   - Run the one-pass two-judge cutoff study (`scripts/judging/`) on `gate_thresh` (real natural + simulated arrivals, mandatory matched controls, Platt fit) to set `(T_FULL, T_INIT)` — do **not** tune gates by block size (calibration is already flat within `≤ 0.6 pp` above `0.85`).
   - Re-select one global `EPS` on `eps_cal` with the reviewed gates and stamp the candidate.
   - Run full + incremental `dev_test` replay against shipped 1.4, complete blind event review and any required profile audits, and clear `dev_test`.
5. **Run the sealed `final_test` comparison once and cut release bundles.**
   - After `dev_test` clears, open `final_test` once (`release.md#sealed-comparison`). If `CLEAR`, cut release bundles (`write_release_bundles`); if `HOLD`/`STOP`, keep 1.4.

---

## 3. Compare models beyond standard B3

- The [acceptance card](release.md#acceptance-card) compares production replays at their deployed settings. It reports paired uncertainty in log-weighted author unhappiness (`u_pts`, `mixed_weight = 2`), checks cluster counts, B³ and unweighted unhappiness, runs blind event review on changed splits/joins, and flags severe profile spikes. Review the linker on changed decisions separately.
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
2. **Linker improvements:** Keep `G0` for 1.5 (drop `c3`). Only `c2` (reweighting without `query_view`) remains untested in isolation; if `T_FULL` fails on fresh data, test a two-input gate with `logit(probability)` and `log1p(cluster_size)`.
3. **Gold ORCID label repair:** Web auditing of `C@0.38` bulk false joins found `~14.6%` were Gold ORCID errors (duplicate ORCIDs and misassigned signatures); cleaning those improves both supervision and evaluation fidelity.
4. **Optional low-priority checks:** Tree-capped nameless head (`92` trees cut request latency `6–12%` if latency matters), linear blend `w ∈ {0.50, 0.55, 0.60, 0.65}` only if fresh giant gains justify a `clusterer.json`/`s2and_rust` update, and the `0.002%` joined-name constraint cleanup in `s2and_rust/src/constraints.rs`.
