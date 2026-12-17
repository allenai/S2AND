# S2AND 1.5 next steps

Open items for the 1.5 release run on fresh exports.
See the [1.5 release runbook](release.md) for commands, the [training design](v15_training_design.md) for review methods and [negative results](negative_results.md) for rejected ideas.

## Decision rule

1. Be correct first, then as simple as high quality allows.
2. Simplify only with evidence of no quality loss. Add complexity only to fix a demonstrated error.
3. Do not stack machinery on machinery.

## 1. Validate the release on fresh exports

**December 15 rehearsal — `B + L` on `main` (Contract 4, rehearsed at `EPS = 0.44`).**
On the frozen stratified anchor-mention benchmark (`U = 1.5(1 − P) + (1 − R)`, ORCID-masked), appending
`gold_fit` sparse-view exact-first Gold pairs (`B`, ~9.8k pairs) and clean direct LLM-judged pairs (`L`,
~7.9k pairs) exclusively to the `main` head — while keeping `Clean7`, `Current Aug`, `nameless`, Contract 4's
`en|un` SPECTER2 gate, `close_pair = (8.0, 0.05)`, `large_merge = (0.32, 20)`, and linker gates `(0.868, 0.791718)`
unchanged — beat shipped 1.4 across two independent seeds on both `cal_select` (65 blocks, 11,447 pairs:
`U = 0.2146 → 0.1710`, `−20.3%`, `P +2.51pp`, `R +0.59pp`, `z = −3.16 / −2.92`) and unopened `dev_eval`
(97 blocks, 14,071 pairs: `U = 0.2312 → 0.1918`, `−17.0%`, seed spread `0.00011`, `P +2.28pp`, `R +0.51pp`,
`z = −4.63 / −3.60`, `+3.4%` profiles; independent cross-family blind judge agreement `97.2%`, `κ = 0.944`).
Ungating SPECTER2 on non-English pairs (Contract 5), `(b1)` `Clean7` positive-thinning, and synthetic `Aug_v2`
all lost head-to-head against `Clean7 + Current Aug + B + L` and were rejected. Build the `main`-only extra
training bundle with `scripts/pairwise/production_supervision.py` and pass `--extra-main-train` to
`scripts/pairwise/train_pairwise.py` once fresh 1.4-refreshed exports land.

**December 16 rehearsal — repeatable procedures & hypotheses to re-test on fresh exports (no frozen parameters).**
Follow-up ablations on `historical-gathering-v8` evaluated on the frozen `historical-gathering-v2` anchor draw
(`cal_select`, 65 blocks, `10,846` resolved verdicts; `dev_eval` and `holdout` untouched) established repeatable
procedures and open hypotheses for the next fresh-export retrain. Because `cal_select` has seen 50+ variants, treat
all choices below as hypotheses to re-check on fresh exports rather than frozen constants:
1. **Main-head `B + L` (v5/v6 + `T2_gaps`) upweighting — `1×` vs `6×` tie on 2-seed mean `U`:** Keeping full `100k`
   classic pairs and adding `gold_fit`-only `B + L` (`B` sparse-view exact-first Gold, plus `L` clean direct v5/v6 and
   `v8 T2_gaps` pairs; no `B_init1` or synthetic `init1` Gold, both rejected) via
   `scripts/pairwise/production_supervision.py` and `scripts/pairwise/train_pairwise.py --extra-main-train ... --extra-main-train-repeat R`
   gave a 2-seed statistical tie between `6×` (`W2`, `U = 0.1625`, `z = −3.70` and `35/12/18` W/L/T vs `1.4`;
   `30/18/17` vs v7 `E0`, `ΔU = −0.0081 [−0.0198, +0.0036]`) and `1×` (`E1`, `U = 0.1611`): `W2 − E1 = +0.0014`
   (`95% CI [−0.0158, +0.0218]`, `z = +0.15`, `28/17/20` block W/L/T). Under fixed parameters, `6×` traded an
   `initial_only` gain (`−0.0452 U`) for losses on `>15k` giants (`0.1778 → 0.1980`, dominated by `m wagner`
   `+0.3811`) and `full_name_only` (`+0.0107`). Single-seed classic-shrink (`50k`/`25k`, `S1`/`S2`: `+0.0076` /
   `+0.0065`, CIs crossing zero; `S3` `25k + 3×` matched `W1` `100k + 3×` and Realism AUC tracked production share
   across both) and `10×` (`+0.0068 [−0.0041, +0.0183]`) did not beat full `100k`; keep `100k` classic for simplicity
   and re-test `repeat ∈ {1, 3, 6}` on fresh exports (note: `B`'s sampling seed varies with the model seed, and if
   running Hyperopt search rather than `--fixed-parameters`, replicated rows also change `min_child_samples` scaling).
2. **Keep pairwise supervision (`pairwise_fit`, rehearsed as `gold_fit`) disjoint from `fit_pool` (`linker_fit`) and keep full `fit_pool` scale:** Dropping `100% → 65%`
   of `linker_fit` blocks (`+0.00354` G0 Gold-candidate query log loss, `95% CI [+0.00194, +0.00520]`) or halving
   default per-block query sampling (`50%` of the default `build_linker_inputs` query budget — which already caps at
   half of scored mentions and `300` per block — `+0.00390 [+0.00247, +0.00536]`) degraded G0 Gold log loss; keep the
   full disjoint `fit_pool` and default `build_linker_inputs` query density.
3. **Use the repo's two-judge cutoff procedure (`scripts/judging/`) for linker gates:** Clean pairwise direct
   pairs (`v5+v6+v8`) covered `0/504` near-threshold non-Gold linker winners. A single-judge `720`-item near-gate
   query-to-cluster diagnostic on `linker_fit` (`640` non-Gold + `80` Gold controls) showed non-Gold `full_name`
   precision trailing Gold OOF in `[0.68, 0.90)`, **but** its single-judge controls fell below `scripts/judging/study.py`'s
   `≥ 80%` true-different bar (`16/27 = 59%` overall including `uncertain`; `16/20` decisive; `6/9` on `initial_only`),
   `t_init` had a wide bootstrap interval (`[0.664, 0.869]`, `N = 159`), and the resulting logistic gate `w2_ng_logit_14`
   had exact `0.000` end-to-end delta (`0/0/65`) on `cal_select` (while Track 2's Gold-only OOF `1:4:5` gate had
   opposite signs across the 2 seeds on `E1`'s 13 giants: `s1` `0.1776 → 0.1707`, `s2` `0.1774 → 0.2137`). On fresh
   exports, calibrate `(t_full, t_init)` with the repo's two-judge procedure (`scripts/judging/draw.py`
   → `study.py` → `scoring.py` `cutoff_report`: a two-parameter logistic fit on answers with a committed judge,
   planted control checks, and support near the crossing).
4. **Re-select global `EPS` after calibrating gates** (`W2` `2`-seed `cal_select` `U` was flat across `0.42/0.44/0.46`
   within CIs under provisional gates; re-sweep on fresh blocks after final gates are set) and confirm once on unopened
   sealed / fresh-export blocks.

**December 13 rehearsal — keep 1.4.** On 223 reused development blocks the seed-42
refit of the historical recipe, with its own G0 linker and provisional gates, cleared
the numeric card at EPS 0.38. Weighted author unhappiness fell 0.804 points against 1.4,
but two blocks accounted for 85% of that gain. At a shared EPS of 0.37 on the 29 giants,
the refit lowered that loss by 0.304 points against search while producing five more
profiles out of roughly 263,000. On the 113 smallest blocks it exceeded
the pilot's 10% limit against search for both false joins (+32.5%) and same-name false
joins (+35.5%). A single merge between groups of 199 and 3 labeled mentions added 597
pairs. Removing the linkage bonus at fixed EPS, without recalibration, nearly tripled
false splits across the small blocks.
Keep the two-seed comparison while using Hyperopt. Neither recipe earned promotion.

- Budget for [decisive support](judged_bank.md#decisive-support) in each changed linker view.
- Freeze the [five roles and historical exclusions](v15_training_design.md#freeze-block-roles) on the fresh export. Reserve the sealed incremental requests and any separate upgrade holdout.
- Register budgets and seeds. Run the [fresh pairwise search](release.md#fresh-15-search). Fit G0 without `c3` negatives.
- [Calibrate both cutoffs](v15_training_design.md#judge-and-set-the-gate-cutoffs) with fresh web-assisted judgments. Re-select [global EPS](eps_calibration.md#select-one-global-eps) with the reviewed gates.
- [Rehearse the card](release.md#development-review) against shipped 1.4 on the same rebuilt requests. Freeze the development draw before historical lookup. Check small European, Japanese and Korean blocks and natural full-name arrivals.
- After clearance, run the [sealed comparison](release.md#sealed-comparison) once. A failed release keeps 1.4. A new recipe or assignment rule needs a separate [upgrade experiment](v15_training_design.md#model-upgrade-experiment).

## 2. Retune the linker

- The linker trains only on `candidate_gold_scored` rows, about 22% of candidates. It never sees the unlabeled small clusters it scores at runtime. About 45% of fit-pool top-1 picks lack gold judgments.
- **Experiment A findings (`2026-12-06`, single-judge `judged_bank` Panels 2/4/8/7, 3 seeds):**
  - **ORCID Top-1 and WAH false-link metrics are heavily distorted by unlabeled split profiles** (see [Evaluation traps](negative_results.md#evaluation-traps)). On `G0` seed-42 CV (8,802 queries), 869 of 875 "Top-1 misses" were unlabeled picks (598 judged same vs 6 different; only 6 = 0.07% were gold-wrong), and 134 of 210 `G0` WAH links were judged same vs only 10 decisive wrong.
  - **Unweighted `c3` (`C3_heur`, 167,857 negatives = 2.62× gold weight) is NOT safe to ship as specified:** 20.2% of decisive verdicts on its strict eligible subset (2,489/12,304) and 86.7% at rank 1 (591/682) were actually same-author split profiles; it degraded gold AUC (−0.008) and log loss (+0.078), and on seed 42 doubled decisive-wrong WAH links (10 → 21) while dropping 37 judged-same WAH links. (It did gain +74/+73/+80 known-correct picks on eligible queries counting `gold OR judged-same`, swapping toward larger clusters on ~66% of changes, so its label source and 2.62× weight shift remain confounded.)
  - **Direct single-judge supervision (`J_*`, 21,721 decisive train rows; only 1,995 `initial_only` due to 56% `cannot_tell` dropout) is neutral/unproven on ORCID and giants, not a win yet:** `G0` already hits 0.957 OOF AUC on decisive unlabeled rows and `cannot_tell` reaches 62–69% in the uncertain `p ∈ [0.3, 0.8]` band. On held-out Panel 8 val at matched link rate, `J_all_w0.5` and `J_all_w1.0` gained +16 and +19 known-good links out of 1,358 with 0 extra decisive false links, but same-judge alignment could explain part of that lift.
  - **Giant unlabeled candidate audit caveat:** Panel 7 `giant_lnk_init` rows (rank ≤ 2 candidates, not final link decisions, single-judge) showed 99.5% decisive / 92.8% half-credit precision at `p >= 0.65` (1,033 same / 5 diff / 162 `cannot_tell`) and 65.8% half-credit at `0.30 <= p < 0.65` (553 same / 99 diff / 788 `cannot_tell`), but its `giant_lnk_ctrl_diff` control was misconstructed (only 2/104 had all shown members verified). Panel 10A rebuilt the giant verified-control check (`giant_vctrl_diff` + `giant_vctrl_recheck12`) with 100% verified nearest-to-query members and found offline judges still miss 20–23% of high-confidence giant `different` controls (not yet web-verified for duplicate/mis-assigned ORCIDs; similarly, the `5/5` consensus `same` on `recheck12` were suspected duplicate ORCIDs / same-lab twins and not web-verified).
- **Experiment C findings (`2026-12-06`, 3 seeds, query-mass-matched ablation + Panel 11B — verdict: keep `G0`, drop `c3`):**
  - Per-query normalization (`C3_clean_qnorm_0.50`) fixed `C3_raw`'s calibration damage (restoring gold AUC, log loss, and link count: 9,456 vs `G0` 9,522) and kept +0.74 pp [+0.14, +1.11] giant ORCID Top-1, **but still lost 37–47 judged-same WAH links** (−41 to −52 Sol, −13 to −21 Astra on WAH swaps) and added +6 to +11 `diff`/`cannot_tell` Panel 7 giant links.
  - `Hybrid_C3clean_J11B_0.50` fixed WAH and lifted Panel 7 Astra/consensus AUC (0.9350 → 0.9401 / 0.9443 → 0.9476), but giant ORCID Top-1 (+0.24 pp) was not significant.
  - Adding Panel 11B (+2,830 decisive train `initial_only` rows, only 126 same) gave −0.33 pp giant ORCID Top-1 (ns); `MM_allneg` vs `MM_sol` confirmed all-negative labeling hurt calibration and added +7 decisive-wrong WAH links. Do not spend labeling quota adjudicating giant swap targets (~80% unjudged; scorable swap net failed to discriminate rejected arms).
- **Next linker steps (when fresh data lands):**
  - **Keep incumbent `G0`** (with fresh web-judged two-judge cutoffs) as the 1.5 linker. Do not carry `c3` into the fresh-data retrain. If revisiting training weights on fresh exports, only `c2` (reweighting without `query_view`) remains untested in isolation.
  - A new target needs a [new cutoff study](eps_calibration.md#apply-the-reviewed-settings). If `t_full` fails on fresh data, a subsequent experiment can test the two-input gate with `logit(probability)` and `log1p(cluster_size)`.

## 3. Compare models beyond standard B3

- The [acceptance card](release.md#acceptance-card) compares production replays at their deployed settings. It reports paired uncertainty in log-weighted unhappiness, checks cluster counts, B³ and unweighted unhappiness, and flags large joins and splits. Review the linker on changed decisions separately.
- [Select EPS by log-weighted author unhappiness](eps_calibration.md#select-one-global-eps). A prolific author gets more weight than a singleton, with diminishing returns for each additional paper. Sparse labels can make splitting look good and hide homonym merges.
- For [recipe upgrades](v15_training_design.md#upgrade-criteria), compare each fit at its own EPS and check matched counts separately. On giants, 3.5% more clusters alone raised author F0.5 by 0.20 points at a fixed cut.
- Use the [paired evaluator](eps_calibration.md#compare-frozen-fits) to distinguish block variation from fit variation. At matched counts the December 3 challengers kept about 70% of their giant gain, but every interval crossed zero once model-seed variation was included.

## 4. Modeling findings and next experiments

The studies below used earlier inputs. References to `C@0.38` describe the pilot baseline.
The fresh 1.5 fits and their EPS remain to be selected.

### First upgrade to retest

Retest the **publication-team split** as a separate [upgrade](v15_training_design.md#model-upgrade-experiment).
It separates recurring teams within finished profiles using publication years, workplaces,
coauthors and paper similarity. Keep the 1.5 large-merge rule in both arms. Calibrate each fit
independently and test the frozen rule on fresh rebuilt blocks.

On 313 reused development blocks, the split lowered log-weighted unhappiness by 0.108 points
on average across three seeds. The paired 95% interval was below zero on two seeds in small
blocks and none in bulk or giants. Dropping one influential block lost that two-seed support.
Review broken careers in bulk first. The rule still needs blind confirmation and an
end-to-end timing check.

Keep the [two-institution split](negative_results.md#name-rules-subblocking-and-attachment)
in reserve. The large-merge rule already separates two of its most useful cases. The remaining
historical splits on unchanged small profiles lacked support on all three seeds.

### Earlier modeling studies

Three-seed bulk-block experiments on 12 ORCID-hidden H blocks and 6 clean newblocks (`2026-12-05`; plus 8 native-subblock giants in Exp 1) ruled out log-odds blending at C's operating point, dropping the nameless head, larger main-head capacity (`500/32` and `250/56`), and classic anti-chaining guards on bulk blocks (see [negative results](negative_results.md)). Remaining live candidates:

- **Pairwise training additions (`R05`, `Sol-Hard`, post-hoc recalibration, and IPW on existing `10k+` data — Exps B, D, E–I, `2026-12-06`–`2026-12-08`):**
  - **Current 1.5 baseline:** See [Stage 2](release.md#stage-2-train-review-and-stamp). Historical comparisons below retain their original settings. Training additions must clear the [promotion gates](release.md#promotion-gates-for-recipe-upgrades).
  - **`R05_noleak` (5% random verified-ORCID pairs):** Neutral on bulk B3 (+0.04 F1), shifts matched EPS to `0.44–0.45`, and when quantile-mapped onto `C`'s scale in Exp B its native-subblock giant gain shrank to `+0.04 [−0.16, +0.18]`; as `main` in `M_R05nl__N_SH_hi_clean@0.48` (Exp F) it failed benchmark & small-block gates and merged `a ferrari` on seed 505.
  - **Exps B & D (`Sol-Hard` both-head & Exp 3 guard) — NO-GO:** Both-head `Sol-Hard` pushed matched EPS by +0.15–0.23 and merged Modena/Turin "Anna Maria Ferrari" (13,673 FJ pairs); applying the Exp 3 guard (`m=30, s=0.03, tau=0.45`) lost −0.86 to −1.00 H-block F1 on raw distances and failed to block the merge on `qmap`.
  - **Exps E–G (`M_C__N_SH_hi_clean@0.44` nameless-only + 215-item blind judging) — NO-GO:** Cleared every gold bar across 8 bulk seeds (+0.367 F1, −24.9% FJ, 0/8 Ferrari merges) and 3 giant seeds (+0.349 F1, −5,331 FJ), **but failed Exp G blind marginal-merge judging catastrophically**: 55.6% consensus wrong on `≤1,000`, 72.7% on `1,001–6,099`, 74.4% on East Asian blocks (`t phan` 13/14 = 92.9% wrong), and 71.9% on `0.44→0.45`. Raising `close_pair_distance` to `0.07/0.08` added +31–34% FJ and lost 0.09–0.13 F1.
  - **Exp H (post-hoc 1D recalibration of `N_SH_hi_clean` at `EPS = 0.38` / matched `0.365–0.37`) — NO-GO:** Restored global matched EPS, but worsened East Asian drift (−6.66% at 0.38; Slavic +8.7%), kept 39/83 (47%) consensus-wrong merges while dropping 18/37 consensus-right merges, added +2,994 bulk FJ (+1,910 matched), and merged `a ferrari` at 0.355 on 2/3 seeds.
  - **Exp I (IPW / score-pinned reweighting on existing `10k+`-only data, seed 42) — NO-GO:** Fable's `ρ·ℓ` (`N_IPW_hi`, 24-cell covariate density ratio × per-`C`-bin score pinning, ESS 19,144) flattened base-val shift (`0.064 → 0.008`), raised benchmark macro AUC (+0.0010 vs `C`), preserved within-bin held-out judged AUC (0.684 vs `C`'s 0.518), and kept +0.31 [+0.04, +0.62] bulk F1 / −2,156 bulk FJ at 0.38, **but still added +2,061 distinct FJ (+17.5%, +1.04M new pairs) on the 287 small blocks**, kept 14/60 A+B consensus-wrong joins (`8/15` on `≤1,000`, `1` on `t phan`), and left +18.0% Slavic drift (+11.1% matched; Ferrari margin +0.005 at 0.40). Strict 14-block `P3_IPW` vs `P3_Unif` were indistinguishable (Stage 1 deltas ≤0.002) and added +1,918 bulk / +2,250 small FJ.
  - **Post-refresh / v1.6 stratified sampling blueprint (partially implemented in the Pilot-50 run below, whose sealed eval suite covered small blocks only with 52/64 scored):** Do not try further reweighting on `10k+`-only panels or reuse the 193 small-block pool blocks (which overlap 55/70 Exp G small-block blind items). First run the zero-cost `P(same | d_C bucket)` by size-band diagnostic on existing fills/ORCIDs. If a genuine calibration gap exists, draw fresh training + sealed eval blocks across all size bands (`≤300`, `301–1k`, `1k–6k`, `6k–15k`, `15k+`), apply real S2AG/abstract allowlists *before* sampling, use one uniform two-stage sampler over exhaustive `d_C` buckets across `[0, 1.00]` (including `[0, 0.05]` and `(0.75, 1.00]`, no P3 reuse, no SPECTER top-K retrieval), resolve `cannot_tell` with web search + sensitivity bounds (never `0.5` soft labels), and note that `nameless` has no block-size feature so eliminating small-vs-giant `EPS` tension completely may require a feature-contract or architecture change.
- **Stratified small+large pilot (`Pilot-50`, `2026-12-08`–`2026-12-09`) — held, not promoted:**
  - **Setup:** 50 stratified blocks (10 per size band across 50–50k signatures), 2,924 decisive `at_most_one_orcid` pairs added at 5% training mass via the paper-only + web-assisted cascade (810 decisive labels from paper-only judges + 2,114 from web-assisted low/medium retry; combined cascade scored 98.0% on planted controls and left 2.5% `cannot_tell`), with zero block overlap against any evaluation suite.
  - **ORCID survivorship trap quantified:** In the same blocks above 300 signatures, near the cut (`d_C` 0.32–0.44), free `both_orcid` pairs had a 27–52 pp higher `P(same)` than judged `at_most_one_orcid` pairs (in `50–300` at `(0.32, 0.38]`, the gap was narrower: 90.0% on n=34 ORCID pairs vs 84.2% judged). Across unlabeled pairs with `0.25 < d_C <= 0.55`, `P(same)` was 57% in blocks of at most 6k signatures and 15% above 6k (+42 pp [+26, +54]). ORCID-only calibration overstates same-author rates in large blocks (see [Evaluation traps](negative_results.md#evaluation-traps)).
  - **Keep the `0.5/0.5` blend:** Dropping `nameless` (not monotone recalibration) drove the pair-AUC jump: over `[0, 1]`, raw `C_main` scored `0.931` (`0.928` calibrated) vs `0.722` raw blend; on boundary buckets B3–B6 (`0.25 < d_C <= 0.55`, where selecting on `d_blend` induces `corr = −0.755` and `nameless`-only AUC `0.247`), raw `C_main` scored `0.922` (`0.918` calibrated) vs `0.556` raw blend, while recalibrating `C_main` cut its B3–B6 log loss `1.031 → 0.374` (`0.743` raw blend; `C_w70` clustering-only). Yet in seed-42 clustering at `C@0.38`'s bulk cluster count, every calibrated/recombined arm (`C_main_cal`, `C_recomb`, `T1_newMain_cal`, `T1_bothNew_recomb`) exploded `same_name_false_joins` to `2.13×–4.16×` across bulk and small (with `a ferrari` margins `−0.27` to `−0.57`), and `C_w70` rose `1.79×` bulk / `1.30×` small (`−0.04` margin). (By comparison, the `0.5/0.5` `T1` arms also showed `1.42×–1.99×` `snFJ` and a `−0.06` Ferrari margin when loosened to `C@0.38`'s loose count, while performing strongly at EPS `0.38–0.42`.)
  - **Result:** At EPS `0.40`, `T1_bothNew` (both heads retrained) improved 3-seed F1 and author F1 vs `C` matched to its cluster count with 95% CIs above zero on all four suites—18 bulk, 287 small, 8 giants, and the fresh December 2026 small-block sealed set (`52/64` blocks scored; exact Gold v2 holdout numbers withheld from public docs pending notification).
  - **Why it was held:** At EPS `0.40` it made 10–17% more clusters than `C@0.38` and raised matched-count `same_name_false_joins` by 8.7%–16.4% on the three non-sealed suites. In the reverse direction (loosened to match `C@0.38`'s cluster count), it merged `a ferrari` (margin `−0.06`) and raised total false joins by ~55% on bulk and ~38% on small. Retraining `nameless` at 5% also merged `a kruk` at the grid floor 0.20 on all three seeds; `T1_newMain_C` (new `main`, `C`'s `nameless`) never merged it. The seed-42 bulk deployment-point (`0.40` vs `0.38`) blind cluster-disagreement audit tied: 53.5% [46.3%, 60.9%] direction-balanced and 49.1% [39.9%, 58.7%] per-block volume-weighted.
  - **Pilot-50 follow-up and 100-block result (`2026-12-09`) — `C@0.38` stays:** The 10/25/50-block learning curve, the 3-seed `nameless`-mass sweep (`0% / 1% / 2.5% / 5%` with `main` at `5%`, where `a kruk` crossed on `0/3, 2/3, 3/3, 3/3` seeds at 50 blocks), 100-block labeling (`5,869` decisive of `6,000` natural pairs), 100-block dev clustering (`bulk18`, `small287`, `8` native-subblock giants), and the pre-registered seed-101 bulk blind audit (`556` natural pairs, `39/40` controls right, `57/57` medium-effort agreement, `4` `cannot_tell`) are complete. The pre-locked `0%`-`nameless` finalist (`P100_newMain_C@0.38`; diagnostic `1%` and `2.5%` `nameless` arms still crossed `a kruk` at `0.20` on `2/3` seeds even at 100 blocks) passed its round-specific sentinel screen (`a kruk = None`, `a ferrari = 0.46` on all three seeds; tightened comparator `C@0.28`, `26,052` vs `26,316` bulk clusters on seed 101), **but failed `release.md`'s reverse-matched sentinel/FJ gates (`+68.2%` bulk FJ / `+100.2%` `snFJ` at matched `0.48–0.50`, above `a ferrari`'s `0.46`) and failed both binding blind-audit comparators**: vs `C@0.38`, 4:1 volume-weighted cost `−423k [−1.55M, +521k]` (candidate-only merges `69.0%` right vs `C`-only `69.1%`); vs tightened `C@0.28`, `+200k [−681k, +1.25M]` (candidate-only `73.9%` right vs `C@0.28`-only `77.9%`; top `a ferrari` cluster `17/30` same vs `C@0.28` `29/30`; the single rotation flag was a verified URL regex false alarm from `hoc-phan` in a Vietnamese PDF URL on `l tran`, 5/5 packet items unchanged on 1-item medium retry). The pilot retained `C@0.38` as its comparator. The fresh 1.5 search selects new heads and EPS.
  - **Post-1.5 / v1.6 priorities:**
    1. **Upstream Arrow schema expansion (primary modeling lever):** A four-pool decision-time error audit (`2026-12-09`–`2026-12-10`) found that production Arrow requests carry `0%` real abstract text (`88%–97%` `"Has Abstract"` placeholder), `≥99.3%` missing email, and missing affiliations on `96.5%` of unlabeled Pilot-100 false merges. Seven subsequent zero-schema-change local experiments—asymmetric `d_main`/`d_nameless` head blends, `C_nameless` source-prior equalization (`PE_nl`, `PE_max`, `OS_nl`, `HF_nl`), random feature blanking, unconstrained `year_diff`, out-of-sample 453-word affiliation cleanup, co-temporal cluster splitting (`S_strict` / `S_v2_35`) and hub stray pruning, `1e12` veto quarantine and cross-fragment re-merging, and lowering giant `t_init`—were all rejected or shelved (`≤ +0.03` F1) under single-cut multi-cohort guardrails (see [negative results](negative_results.md)). `C@0.38` + `G0` is at a local optimum for the current Arrow contract and single global EPS; meaningful v1.6 gains require adding real upstream signal to Arrow (citation/reference edges, real abstract text or abstract-backed embeddings, and upstream normalized institution/ROR enrichment). (Fixing the joined-name constraint inconsistency in `s2and_rust/src/constraints.rs` is an optional zero-cost bug cleanup affecting `0.002%` of pairs, not a quality lever.)
    2. Reserve a disjoint size- and origin-stratified judged *evaluation* panel (rather than sending 100% of judged pairs to training), with independent different-family or human checks on non-ORCID calls.
    3. Repair gold ORCID errors (on seed-42 `C@0.38`'s `25,401` bulk false-join pairs: `≥8.8%` = `2,228` in the narrow audit; `14.57%` = `3,700` web-audited in Panel 12P — `2,352` duplicate ORCIDs + `1,348` misassigned signatures, plus `357` mixed/unclear).
    4. Include small-block blind disagreements, East Asian/Slavic single-cut drift checks, and full production-route `G0` giant replay in development evaluation.
- **Re-tune linear blend weight `w` around `0.6` jointly with EPS (low priority; subject to [promotion gates](release.md#promotion-gates-for-recipe-upgrades) after the `C_w70` `snFJ`/Ferrari failure above):**
  - Under the close-pair bonus at matched count on the 18 bulk blocks, linear `w=0.6` was the only blend spec whose combined CI excluded zero on `C` (**+0.143 [+0.016, +0.255]**, EPS ≈ 0.335; H +0.095 and newblocks +0.237 each crossed zero separately, false joins +1,148 [−532, +4,036]). On `R`, `w=0.6` (+0.232 [+0.087, +0.386]) and `w=0.7` (+0.450, −553 false joins) won only at `R`'s higher cluster count (25.8k–26.2k); at `C`'s matched count (22.0k) they were neutral, and in Exp B `w=0.55` on `gt15_all_05` was marginal (+0.09 [+0.00, +0.21]).
  - Do not fit `w` on benchmark pair validation; only re-check `w ∈ {0.50, 0.55, 0.60, 0.65}` on the final pairwise model if fresh-block/giant gains justify updating `clusterer.json` and `s2and_rust`.
- **Global-EPS revisit & `close_pair_bonus` misfire audit (`2026-12-10`):**
  - Five tracks on `C` (`287` small, `18` bulk, `8` native-subblock giants, Pilot-100) + `U_log1p` (`λ = 1.5`) rescores + full 100-block Pilot-100 cluster screening ruled out per-block/per-band scalar EPS, dead-zone bonus `G2`, global `G1`, rare-name loosening, uniform initial-only tightening, `HF_nl`/`CP_*`/`LP_PE`, `P100` arms, all 11 head-swap/blend arms, `B1`/`B2`/`B3`/`B4a`/`B4t` pair-level bonus withholding, and global `C@0.335` under `2:1` (see [negative results](negative_results.md)).
  - **Root cause & remaining local option:** `90%` of `C@0.38`'s ORCID 4:1 false-merge impact comes from `close_pair_bonus = 8 @ 0.05` misfiring on `1–5%` cross-cluster close pairs. Pair-level withholding (`B4a_no_content` / `B4t`) won 3-seed ORCID `U_log1p` across every cohort (`−0.727` small, `−0.668` bulk, `−1.422` giants), **but failed Pilot-100 (`NO-GO`)** because `80%` of withheld unlabeled close pairs were same-author and modifying distances before linkage reshaped the dendrogram, spawning `1.67M` newly joined pairs at `49.2%` precision (`38.6%` for `B4t`). Under `2:1`, global `C@0.335` also hurt Pilot-100 small blocks (`+4.5%` block-equal).
  - **Shipped local rule — Global Large-Merge Cut (`LMC_piece`, `large_merge_eps = 0.32, large_merge_min_size = 20`):**
    - Giants-only `G1` passed out-of-sample on the 20 fresh Pilot-100 giants (`U_log1p −0.229 [−0.483, −0.062]`, 3/3 seeds CI `< 0`, `16 right / 3 wrong` labeled blocked merges), but was superseded by **`LMC_piece`**: cut `C`'s unchanged linkage tree at `0.38` and refine any cluster that holds `>= 2` pieces of size `>= 20` at `0.32` (attaching smaller `< 20` pieces to the largest piece).
    - Exact 3-seed in-tree replay (`0` parity mismatches) beat `C@0.38` and `G1` on every cohort (`U_log1p`: small `−0.236`, bulk `−0.379`, dev giants `−0.658`, fresh giants `−0.389`; cluster drift only `+0.14%–+0.31%`; all 3 sentinels hold at `0.38`) and won Pilot-100 (`2:1 −3.54% [−6.7%, −1.0%]`, `0 same / 9 diff / 1 cannot_tell`, `0` joined).
    - A 177-item blinded `2:1` event audit (`5/5` decided accuracy on 20 stripped ORCID controls; `9/15` `cannot_tell` controls were truly different) passed decisively globally under all three scoring conventions (`m20_c032` full 226 events: `−1.011 [−1.17, −0.82]` event / `−1.209 [−1.47, −0.73]` volume at `ct = 0.5`; `−1.286 / −1.445` decided-only at `76.2%` diff; `−0.487 [−0.68, −0.27] / −0.835 [−1.13, −0.30]` worst-case with all `79` `cannot_tell` scored as `same`; `0.32` delta over `0.34` also passed worst-case at `−0.667 / −1.075`, and `small` passed at `−1.029 / −1.405`), confirming global `large_merge_eps = 0.32, large_merge_min_size = 20` (wired in `s2and_rust`, `FastCluster`, production bundles, `release_pairwise.py calibrate-eps --pin-large-merge`, `build_linker_inputs.py`, and `apply_reviewed_eps.py`).
    - Follow-up 1.5 verification (`2026-12-11`, `1,250` units, exact parity): (1) dendrogram tree-side attachment for `< 20` pieces moved `≤ 0.5%` of mentions in split clusters (`378` across 3 seeds × 4 cohorts), had noise-level `dU_log1p` (`−0.002` to `+0.004`), and changed `0/6,000` Pilot-100 judged pairs — keep shipped `linkage_cut.rs`; (2) `BlockCorrections` re-joined only `1/759` LMC splits (`a tan`, same-ORCID and blind-judged `same`), residual clustering rarely triggers LMC (`2%` at `≤ 300`, `8%` at `301–1k`), and altered-profile pre-split restores original profiles via `recluster_map` (neither path separately replayed). For future split audits, report decided-only and worst-case bounds by default.
    - **1.6 profile-level set-feature probe & fresh-block check (`2026-12-11`) — closed/killed:** On Set A (`147` decided LMC events), cluster-set features reached `0.903 [0.829, 0.955]` CV AUC (`0.840` judge→ORCID), driven by temporal shape (`yr_hist_overlap` `0.85`; affiliation token overlap dropped to `0.509` on ORCID-only; coauthors/venues/SPECTER2/names were flat; Pilot-100 47-event residual merges were `NO-GO`). On pre-registered fresh confirmation across `162` disjoint non-sealed blocks (`60` fresh ORCID-labeled LMC events, `11` same / `49` diff), **`yr_hist_overlap` alone was killed** (`0.761 [0.556, 0.906]` vs `0.770` `close_share`; `2:1` rescue `0` / `−2`), and the frozen 6-feature temporal/affiliation + `C` + missingness LR (`0.839`, `+2` events `4/1`, `+6.6k` volume) lost its lift over `LR [C full + missingness]` (`0.813`, ΔAUC `+0.026 [−0.106, +0.142]`) and tried to rejoin a judged-different Pilot-100 event (`e mathias|0`, `P = 0.88`). See [negative results](negative_results.md).
- **Latency option:** If request latency matters, try a tree-capped nameless recipe. A 92-tree nameless head cut nameless scoring 1.8–2.4× and request time 6–12% against the 254-tree incumbent. Select it on blend AUC or recalibrated log loss, not raw blend log loss.

## 5. Before a future recipe upgrade

The [publication-team split](#first-upgrade-to-retest) is the first candidate to revisit
after freezing the reference. Register the [supported count range](v15_training_design.md#supported-count-range),
[namesake offsets](v15_training_design.md#namesake-checks) and [per-seed cards](v15_training_design.md#which-cards-to-run).
Verify that every required bulk origin has eligible labels on the new export.

Use the [upgrade draw](judged_bank.md#draw-an-upgrade-comparison). On the historical team
experiment, excluding flagged profiles omitted 108,321 of 168,990 missing-label splits even
with every signature eligible. Keep prior experiment decisions intact.
