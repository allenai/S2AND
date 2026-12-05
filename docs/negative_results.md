# Experiments that did not help

Check this list before you propose an experiment.
Each row records an idea that evidence led us to reject, revert, or shelve.

Read the results as dated priors, not as proofs.
Most were measured on the 1.3 model and the seven benchmark datasets, between September and November 2026.
The raw evidence lives in maintainer archives, not in this repository.
Measure again when the model, the data, or the hardware changes materially.

"F1" means B-cubed (B3) F1 unless a row says otherwise.
A "point" is 0.01 of F1.
"Giants" are the seven giant blocks named in the [EPS review](eps_calibration.md).

## Where the benchmark loss comes from

Measured 2026-11-11 on the 1.3 held-out test blocks with plain average linkage.

| Clustering rule | Precision | Recall | F1 |
| --- | --- | --- | --- |
| One global cut at 0.53 | .9733 | .9569 | .9648 |
| Best single cut per block, chosen with labels | .9842 | .9616 | .9727 |
| Best pruning of the same tree, chosen with labels | .9939 | .9644 | .9789 |

- No cut rule can gain more than 1.4 points; the tree order holds the rest.
- The 50 worst blocks hold 64% of the loss.
- AMiner holds 38% of the loss with 17% of the mentions.
- Blind judging of the 40 costliest AMiner over-merges called 58% of the cost real and 28% a label split.

The one change that did help is the [close-pair bonus](eps_calibration.md#recorded-release-decisions).

## Cut selection and score calibration

| Idea | Date | Result | Why it failed |
| --- | --- | --- | --- |
| Learned cut height replacing the global EPS | 2026-10-12 | Plain EPS won 6 of 7 leave-one-dataset-out folds; macro gain +0.012 points | No single tree-only direction improves every dataset |
| Recalibrated pair scores by name commonness and block size, then rebuilt trees | 2026-10-13 | Every variant lost 0.3 to 4.6 points macro | Block size means prolific authors in INSPIRE and homonyms in AMiner |
| Per-block score shift | 2026-11-11 | Oracle shift with all labels: +0.20 validation, +0.23 test; shift from 20% of people revealed: −0.37, −0.26 | Better pair calibration does not improve clusters |
| Name veto and two-model conflict correction for the main and nameless scores | 2026-10-13 | Passed gates on 300-tree scratch models; +0.001 points on the real 1.3 model at fixed EPS | The scratch gains came from the weak models |
| Two cutoffs (AND or OR) on the two models' cluster averages | 2026-11-11 | Validation F1 .96118 (best AND), .96126 (best OR), .96055 (main only) against .96206 for the 50/50 average | No rule beats the average |
| Optimized monotone distance transform with 17 knots | 2026-11-11 | Test F1 .96809, equal to the two-number close-pair bonus; unstable across rounds | The validation surface is flat at the top |
| Raise EPS from 0.38 to 0.40 | 2026-11-26 | Judges found at least 30% of the added merges wrong | The retired `select_eps` picked noise on a flat gold curve. Merge review (internal report `gate_shape_blind/RESULT.md`) |

## Embeddings and features

| Idea | Date | Result | Why it failed |
| --- | --- | --- | --- |
| Replacement embeddings for SPECTER2: an experimental in-house checkpoint, SciNCL, jina v5 small, EmbeddingGemma, Qwen3-Embedding-0.6B | 2026-10-21 | Cosine-only pair AUROC: SPECTER2 ahead by 0.0075 (Qian) and 0.0117 (KISTI) over the best alternative | The SPECTER2 proximity adapter is worth +0.016; it was trained on a same-author task |
| The same experimental checkpoint inside the full model | 2026-10-21 | F1 +0.8 points macro at one global EPS; −0.09 points at each dataset's best EPS | The gain is EPS transfer, not better author separation |
| Citation-weighted name counts | 2026-10-09 | Failed the leave-one-dataset-out gates | See the [archived results](archive/name_count_experiment_20261009_results.md) |
| 202-word affiliation stop list derived from training evidence, heads refit | 2026-12-02 | Five seeds, contract 4: nameless macro AUC .94667 against .94713 for the 138-word list; KISTI nameless .96210 against .96567; single-ORCID split rate on eight giants +1.5 points. Review-profile precision rose 9 points. | Words such as "technology" and "beijing" empty whole institution names. An empty affiliation gives NaN overlap, which scores about +1.1 logit more same-author than zero overlap. The 13-word subset that keeps institution names shipped instead. |
| Corrected labels as training data | 2026-10-04 | AMiner-only pair AUROC +1.0; about ±0.2 in the combined training set | Corrections matter for measurement (AMiner F1 74.1 to 79.3), not for the fit |

## Name rules, subblocking, and attachment

| Idea | Date | Result | Why it failed |
| --- | --- | --- | --- |
| Relaxed name-conflict rules to recover INSPIRE recall | 2026-11-11 | Validation blocks only. No rules: INSPIRE precision −0.014, recall +0.030; ignoring once-seen forms lowered precision in four datasets | The conflicts come from wrong names on single source records, which no general rule separates |
| Attaching one rule-blocked mention to a close cluster | 2026-11-11 | Correct joins 16 of 16 on test at cutoff 0.2; +0.02 to +0.05 points | Too few mentions to justify scoring rule-blocked pairs |
| Holding out the rarest 1% of first names, then attaching them | 2026-11-10 | −0.21 to +0.08 points on the giants | Typo splits are rare in giant blocks |
| Attaching one-letter initials in a separate second pass | 2026-11-11 | +2.38 points on `j_smith` fell to −0.10 on clean inputs | Synthetic `visibleq:` query clones inflated the metric; drop them before scoring giants |
| ORCID repair during subblocking (`use_orcid_subblocking`) | 2026-10-14 | 0 merges on all seven giants | The repair skips any ORCID-linked component over the size cap |
| Stricter linker during the no-middle reunite step | 2026-10-20 | Link costs ×2: F1 +0.05, interval includes 0; ×4: F1 −0.13 | The wrong merges are confident same-name people |
| Size caps on the no-middle reunite step | 2026-10-20 | Best cap recovered 0.3 points of pair precision | Caps trade precision for recall about one to one |
| First-name filter on incremental retrieval | 2026-10-22 | Blind review: about 196 regressions against 147 improvements in 438 changed decisions | Removing competitors makes noisy profiles look like clear winners to the gate |
| Keeping the hard veto when exclusions exceed a share of a profile | 2026-11-10 | The cutoff fired 26 times in simulation; plain eviction was right 26 times | Removed in favor of plain eviction |
| Letting other mentions follow an evicted group | 2026-11-10 | Share of a profile's own papers kept fell from 0.939 to 0.823 | Rejected |
| Split clusters containing multiple ORCIDs | 2026-11 | Audit of 51,757 clusters with all ORCIDs visible and 26,000 mentions per giant. Sixteen held two ORCIDs with at least three mentions each, and four held two with at least five each. | Too few cases to establish precision. Some pairs shared a full name, and others had conflicting middle names. |
| Cluster-pair merge model | 2026-11 | Held-out area under the curve (AUC) was 0.96 versus 0.73 for average distance | Shelved to avoid a third production model |
| Korean name-key subblocking rule | 2026-11-23 | +0.5 to +0.6 ORCID-B3 F1 on `s_park`, but blind judging found roughly 16,700 wrong merges on unlabeled mentions with conflicting first names | ORCID gold cannot see unlabeled records; the rule over-merged unlabeled Korean homonyms |
| Initial-only retrieval depth 50 and looser gate `false_abstain` weight (0.32–0.38 vs 0.25) | 2026-11-23 | Failed the pre-registered blind-judging bar (`s_gupta` added-link consensus wrong rate 22.0% vs 20% cap; `a_silva` 7.5%, `a_khan` 3.8%) | Loosening the miscalibrated 1.4 gate admitted mixed-seed homonyms (BARC `S. K. Gupta`) and one-sided middle-initial errors (`query_has_middle` into zero-middle clusters: 50% consensus wrong) |

The guarded cross-subblock join shipped in `1.0.0b14`. See [ORCID joins](production_inference.md#orcid-joins).

## Pairwise training recipe and linker gate

Measured 2026-11-20 on the `1.3` training data with fixed `1.3.2` hyperparameters. Linker-gate rows compare with the plain refit's linker on the same pairwise model. Other rows compare with `1.3.2`.
Best-EPS F1 uses each held-out dataset's best EPS with the bonus. SPECTER2 giant F1 uses four full giants and 25% of `h_wang`, `s_lee`, and `s_park`. Replay covers 18,162 masked-ORCID queries.
A plain refit moves F1 by up to 0.4 points per dataset and 0.07 pooled across giants, replay accuracy by 0.14 points, and 17 of 10,837 linker test decisions.

| Idea | Date | Result | Why it failed |
| --- | --- | --- | --- |
| Drop name-vetoed pairs from training, main head only | 2026-11-20 | Best-EPS F1 .97345 against .97380 for the plain refit | Vetoed pairs still teach the main head about compatible but different names |
| Drop name-vetoed pairs from both heads | 2026-11-20 | Best-EPS F1 .97257 | The nameless head needs them as "same topic, different person" negatives |
| Sample fewer pairs from big blocks (block weight n or n^1.5 instead of n²) | 2026-11-20 | Best-EPS F1 .97379 and .97319; calibrated EPS fell to 0.27; KISTI and PubMed −0.72 at that EPS | Big blocks hold the hard negatives |
| Year difference capped at 100 instead of 50 | 2026-11-20 | Bit-identical boosters | 0.3% of training pairs span more than 50 years, below the main head's minimum leaf size; old labeled pairs are needed |
| SPECTER2 for non-English papers (language gate removed) | 2026-11-20 | With 25% SPECTER2 omission in augmented data: `a_silva` precision −7.7, pooled giants F1 −0.74, replay accuracy −0.74 | SPECTER2 similarity between Portuguese papers pulls different people together |
| SPECTER2 language gate removed without missing vectors in training | 2026-11-20 | `j_smith` split into 22,876 clusters instead of 7,122. Giant blocks lack vectors for 20–31% of papers, while benchmark blocks have full coverage. | LightGBM learned no missing-value branch and scored missing vectors as cosine −1. The gate supplies missing values for 2.7% of training rows, over half from non-English ZbMATH pairs. |
| Undetected title language (`un`) treated as "no SPECTER2" (feature contract 3) | 2026-11-30 | Same 801,682 training and 64,724 validation pairs, shipped `1.4` parameters: 18,565 and 1,774 pairs lost a computed cosine. Nameless validation AUC fell from .973446 to .972956 at seed 42. The five-seed experiment measured declines of .00042 to .00060. Restoring the one column recovers the AUC. Main head −.0001, inside seed noise. | `un` means the language is unknown, not that the vector is missing. Contract 4 computes the cosine for `en` and `un` again. Keep a missing input from blanking a feature built from other, present inputs. |
| SPECTER2 for all languages, with heads and linker refit | 2026-11-30 | Against the `en` or `un` rule on the 20-block holdout: F1 +.07 points pooled [−.19, +.35], −.11 on giants, +.18 on the 12 blocks with many non-English papers [−.32, +.58]; precision fell and recall rose. On the 12 bulk-route blocks with a fixed recipe the five-seed F1 difference was −.07 to +.01. Nameless validation AUC +.0003 to +.0005. With vectors removed from 5% of papers F1 fell 1.9 to 3.6 points (20%: 11 to 15), where the `en` or `un` rule lost under 0.7 (20%: under 2.5); the older `a_silva` holdout with 23% missing vectors lost 4.4. | No training pair has a missing cosine, so the fitted trees send a truly missing vector down the same branch as cosine −1. The `en` or `un` rule leaves 1.6% of training cosines missing and the heads learn a neutral branch from them. The pairwise gain on non-English pairs (nameless AUC .84 to .92 on `a_silva`) does not reach clustering. |
| Name-count minima over the counts that are present (the 1.4 rule), heads refit | 2026-11-30 | On the 12 bulk-route holdout blocks at five seeds: F1 −.035 points [−.127, +.058]; one seed of five improved (−.11 to +.18, against a seed range of .17 for the current rule); lower at every EPS from 0.36 to 0.42. | 123,771 training pairs gain a value, all with a first initial on one side, and half are same-author. Restoring the 1.4 values under heads that were not refit gained .26 on three blocks; with refit heads the same blocks lose or tie. The giant blocks and the linker were not rerun. |
| Smallest forest within 0.0002 pooled AUC of the best trial, as the search tie-break | 2026-11-30 | On feature contract 4, chose trial 28 (1,106 trees). Across three fit seeds it had the lowest seven-dataset mean AUC of four recipes (0.98692 to 0.98719 against 0.98794 or more). Mean F1 on 12 bulk-route holdout blocks was 95.52 against 95.62 to 95.66. Block-bootstrap intervals for the 0.10 to 0.14 point gaps included zero. Giants and the linker were not rerun. | One recipe's pooled AUC moved by 0.00065 across seeds. Trial 28 repeatedly lost on arnetminer and zbmath and took 1.8× as long to score as the shipped 1.4 recipe. |
| Raw 50/50 blend log loss as the pairwise search objective and promotion guard | 2026-12-02 | Four 50-trial searches on the 64,724-pair validation set: every challenger pair beat the control's blend log loss, but speed-eligible main heads fell from 7 of 16 to 1 of 16 and 500-tree ceiling hits doubled. All four bulk and holdout F1 intervals spanned zero. Every arm gained recall and lost precision; on giants the guard winner lost 0.23 points of precision [−0.44, −0.04] with 2.0% fewer clusters. | Each head is calibrated alone (slope 0.985 main, 1.019 nameless), but their 50/50 average is underconfident (slope 1.534). Raw blend log loss rewards sharper, merge-leaning heads, not better ranking. After recalibration the guard winner's blend log loss was worse than control. The trainer now selects each head on mean per-dataset AUC with no blend guard. |
| Author-weighted B3 F0.5 at a fixed EPS as the pairwise promotion gate | 2026-12-03 | At EPS 0.38 it ranked bulk blocks and giants alike (ρ +0.96), but it also tracked cluster count (ρ +1.00). At matched cluster count on giants with three seeds, the best challenger gained +0.31 [−0.12, +0.78]; every interval except one crossed zero, and that one was a loss. The 12 holdout blocks put every challenger at or below zero. | F0.5 rewards splitting, which raises precision in every cohort. A fixed-EPS score confuses better ranking with a shifted score scale. Keep the author-weighted metrics as a diagnostic, compare at matched cluster count, and use at least three model seeds. |
| Retune or compact the 675-tree linker booster on the 51-block fit pool | 2026-12-01 | Grouped 5-fold out-of-fold results on 15,231 queries: top-1 +0.15 to +0.33 points, weighted log loss 0.148 to 0.132–0.135, matched-link-rate cost unchanged within paired surname-family bootstrap intervals. The booster takes 0.03–0.05% of single-query and 0.26–0.52% of 300-query request time. | About 45% of top-1 picks lack gold judgments. Whole-author-holdout false links rose from 3.9% to 16–17% under the archived cutoffs, and rose for every challenger at a matched −2 point link rate. Keep the archived booster and cutoffs. Retune only with `--tune-ranker` and fresh cutoff judging. |
| Picking the search finalist by clustering F1 on the benchmark validation blocks | 2026-11-30 | Rank agreement with holdout F1 was +0.01 across 12 fits at EPS 0.38. Single-seed picks changed with the seed. Scoring took about 45 s per finalist per seed at 12 threads. Giants and the linker were not rerun. | At the same EPS, mean per-dataset AUC agreed better with the holdout ranking (+0.51), as did pooled AUC (+0.31). |
| SPECTER2 omission in augmented data (25% of variants), language gate kept | 2026-11-20 | Held-out −0.05; sampled pooled giants F1 −0.19 (precision +0.66, recall −1.0); replay accuracy −0.44 (false abstains 641 to 751) | It moves the operating point toward splitting and abstaining |
| Coauthor counts, containment, window and IDF features; affiliation IDF | 2026-11-20 | Pairwise AUC on non-vetoed pairs +0.0001 to +0.0003 over three seeds, below seed noise; KISTI fell in every subset | The existing coauthor features already carry the signal (Python approximation, AUC only) |
| Clip the veto distance (10,000) in the linker's logistic gate | 2026-11-20 | Replay accuracy −0.41; linker test weighted error +2% | The linear gate already discounts those features; clipping shifts it toward abstaining |
| Keep missing pair values out of the linker's pw_* aggregates | 2026-11-20 | Replay accuracy −0.17 (false abstains +75), weighted error −2%; linker test weighted error +1% | Same shift toward abstaining; with clipping too, replay accuracy −0.36 |
| 10.9k mined same-full-name pairs added to pairwise training (1.4 data, contract 4) | 2026-12-02 | Five seeds: same-spelling distinct-ORCID false joins on the review targets +4.1% at EPS 0.38 and +10.1% at the benchmark-chosen cut; main macro AUC below the control seed range. F1 on the 12 bulk-route blocks rose 0.24 points [+0.07, +0.38] at EPS 0.38. | The main head is overconfident where many people share a full name (86% predicted against 83% ORCID-true for names with 20–99 holders; 34% against 16% for 300–999). The mined rows were 64% positive and only 22% came from the 300–999 band. Negatives aimed at high-homonym names, sampled at or below the true same-author rate, are untested. |
| Hard-pair 2.5× weighting in pairwise training (239k rows, 4.6k label flips) | 2026-11-22 | Giant-block pooled F1 −0.41 points (0.9197 vs 0.9238); benchmark overlap +0.25 [−0.17, +0.72] | Over-weighted noisy benchmark boundary pairs and degraded giant clustering |
| Adding 141k giant-block ORCID pairs (`h_wang`/`s_lee`) to pairwise training | 2026-11-22 | Giant-block pooled F1 +0.16 points (short of +0.50 bar), benchmark overlap −0.21 [−0.45, +0.04] | Unstratified giant pairs shifted the decision boundary without clearing refit noise |
| Training the giant linker on fragmented historical production clusters (Stage 4d) | 2026-11-21 | Regressed `h_wang` production-route B3 until rebuilt on 1.4 batch-clustered profiles; rebuilding invalidated 2,185 of 2,187 prior LLM review overrides | Production runs batch clustering before incremental linking, so historical fragmented profiles were out-of-distribution |
| Treating unreviewed once-seen-ORCID queries as all-negative (`negative_singleton_orcid`, Rule A) | 2026-11-22 | Poisoned gate calibration and `h_wang` recall across Stages 4d–4f; removing them closed the `h_wang` gap | 51–70% of once-seen-ORCID queries match an existing un-ORCIDed profile; keep them `unlabeled_singleton_orcid` until reviewed |
| Exposing symmetric `pw_mean_middle_one_missing` to the linker gate on `visibleq:` clones | 2026-11-23 | Offline `v3s` `initial_only` weighted error improved (0.00981 → 0.00846) via a **positive link weight (+0.114)** | 100% of `v3s` `initial_only` queries were synthetic `visibleq:` clones with `author_middle` wiped to `""`, flipping the sign on real production queries with middle initials |
| Adding 15 asymmetric-middle, career-year, and author-count gate features on top of real giant `initial_only` gate recalibration | 2026-11-23 | Leave-one-giant-out (`a_silva`, `s_gupta`, `a_khan`): +0.013 Gold gate AUC (0.8393 → 0.8521) and −67% `q_mid → no_mid` links, but matched-link B3 F1 dipped −0.066 at base links and −0.031 at match links | Almost all the real lift (+0.077 AUC, +3.2 pp precision, +0.170 F1) came from fixing the gate's training/calibration data (real `initial_only` queries + whole-cluster holdouts); new features traded away true large-cluster links on `a_silva` |
| Retraining the 53-feature linker ranker with those 15 new features | 2026-11-23 | Leave-one-giant-out matched-link AUC 0.8345 (vs 0.8393 for gate-only recalibration) and F1 0.93048 (vs 0.93211) | The candidate ranker already orders top-1 well (99.67% forced-choice); the bottleneck is the accept/abstain gate |
| Match the incumbent's initial-only link rate with an offset | 2026-11-26 | Across random giant splits, only about 45% landed within ±2 points | No rate-matching rule transferred. Split analysis (internal report `recreate_14/diff/offset_rules.json`) |
| Explain the offset gap by in-sample gate exposure | 2026-11-26 | Withdrew the explanation after comparing per-giant link ratios | Name-origin composition and `j garcia` drove the pooled gap. Corrected analysis (internal report `recreate_14/diff/DIFF_ANALYSIS.md`) |
| Generate semi-synthetic gate labels by degrading full names | 2026-11-26 | Rejected before building | Removing labeled author mentions can mislabel positives. Degraded names differ from real initial-only mentions and repeat the `visibleq:` failures. Proposal review (internal report `REVIEW_SEMISYNTH_SYNTHESIS.md`) |
| Add features to small fitted gates beyond ranker probability and query view | 2026-11-26 | N5 and F15 added nothing over A2, which reduces to two cutoffs | The gates behaved alike in replay. F15's view coefficient flipped sign across training splits. Small-gate replay (internal report `recreate_14/diff/gate_small/RESULT.md`) |
| Add a top-two score margin to the initial-only cutoff | 2026-11-26 | Failed independent confirmation | The gain on pool giants did not replicate on evaluation giants. Margin result (internal report `margin_confirm/RESULT.md`) |
| Lower the full-name cutoff below 0.868 (0.702 or less) | 2026-11-26 | At 0.702, +2.39 cost per 100 full-name decisions vs shipped [+0.59, +4.55]; at 0.30, +10.9 | Low-probability full-name links to small clusters were judged mostly wrong. Shipped's fitted gate made them too. Holdout (internal report `fullname_holdout/RESULT.md`) |
| Restore dropped whole-author holdouts as gate negatives | 2026-11-26 | Initial-only link rates fell from 32.5% to 9.6% and from 41.9% to 7.9% in the two fits | Restoring negatives made the gate too strict. Unlabeled candidate members can include the held-out author. Filter test (internal report `GATE_FILTER_TEST.md`) |

## Evaluation traps

| Trap | Date | What happened |
| --- | --- | --- |
| Benchmark comparison of model versions 1.2 and 1.3 | 2026-10-16 | +0.06 to +0.23 points on corrected metadata, −0.24 on original metadata; treat as a tie |
| Per-dataset gain and loss calls on small datasets | 2026-10-16 | 25 gains and 23 losses; the Qian interval is about 2.7 points wide |
| Giant-block proxy labels built from 1.2-model clusters | 2026-10-16 | They favor 1.2; an ORCID-hidden sweep cut the apparent 3 to 8 point regression to under 0.7 |
| Safe-action pair labels for EPS selection | 2026-11 | Abstentions can reflect insufficient evidence to link a pair. Use [ORCID B3](eps_calibration.md#freeze-the-inputs) for identity scoring. |
| EPS sweeps that score bulk clustering only | 2026-10-23 | Production output scored 0.5 to 1.0 points higher at most EPS values; the best EPS barely moved |
| Refit with unchanged hyperparameters | 2026-11-20 | Up to ±0.4 points per small dataset (ArnetMiner, KISTI, PubMed); the calibrated EPS moves within the flat top of the validation curve |
| Benchmark held-out blocks for SPECTER2 changes | 2026-11-20 | Held-out blocks have full SPECTER2 coverage and missed a giant-block collapse; check giant blocks |
| Per-dataset metrics rounded to three decimals before weighting | 2026-11-11 | INSPIRE moved the weighted F1 in steps of 0.0007, the size of the selection tolerance; the report now sums at full precision |
| Stripping final-test ORCID groups from the same-block giant EPS reference | 2026-11-23 | Removed 103,391 of 152,819 ORCID signatures (67.7%) and 552 of 582 authors with ≥50 records (94.8%), shifting dev EPS (0.40) away from all-author (0.38) and prolific-author (0.48) optima |
| Query-level linker splits inside giant blocks with zero giant `no_safe` negatives | 2026-11-23 | 86–97% of giant test queries targeted clusters also positive in training, and 0 of 8,471 giant test queries were `no_safe`, hiding both unseen-author overfitting and the giant false-link rate |
| Including predicted-cluster summaries in blind pair judging packets | 2026-11-23 | Leaked whether the model merged or split every pair in Batch 1 (invalidating 100 error judgments); paper-only packets restored 20/20 ORCID control accuracy |
| Dropping an entire reviewed query on a single `abstain` verdict | 2026-11-23 | Lost 683 of 717 reviewed Stage 4h queries (95.3%) when any candidate in a multi-candidate query received `abstain` (~33% of candidate verdicts were `abstain`); judge only targeted candidates or resolve abstains without discarding the query |
| Under-sizing raw paper-only model-disagreement judging packets | 2026-11-23 | 103 of 200 blind disagreement pairs in Batches 2–4 (51.5%) were "can't tell"; sample roughly 2× the desired decisive count |
| Using Astra 6.2 as a judge | 2026-11-26 | Astra called only 21/40 planted different-person pairs correctly, usually hedging on misses. Judges also share a blind spot for same-name people in the same lab. Judge check (internal report `gate_cutoff_blind/RESULT.md`) |

## Speed

Dates in this table are accurate to within two days.

| Idea | Date | Result | Why it failed |
| --- | --- | --- | --- |
| Cached linkage across EPS trials | 2026-09-23 | About 1% of release EPS calibration time | Linkage is a small share of the run |
| Early stopping in the pairwise hyperparameter search | 2026-09-24 | 1.06× at a safe patience; 1.24× lost AUC on 3 of 20 configurations | The earlier 1.9× estimate was extrapolated, not measured |
| Background-thread release of planner and featurizer state | 2026-10-21 | The next phase slowed from 2.3 s to 8.9 s; peak memory rose 0.9 GiB | The cost moved instead of disappearing |
| Fat link-time optimization with one codegen unit | 2026-10-22 | One-query `s_lee` slowed from 31.8 s to 36.3 s | n/a |
| Generic 64-bit and 128-bit QuickScorer | 2026-10-21 | 2× to 3× slower per row than the lockstep scorer | n/a |
| Exact top-k pruning in retrieval | 2026-10-22 | Retrieval ran 3× slower | n/a |
| Name-sorted scoring tiles | 2026-10-23 | CPU time fell, wall time rose | Heavy tiles serialized on one thread |
| Lock removal alone in the vendored language detector | 2026-10-22 | No incremental gain; slower on full blocks and on Windows | Two global flags bounced between cores; the shipped version uses thread-local state |
| Integer dot products for embeddings | 2026-10-25 | No gain on the test machine | n/a |
| Deferred block featurizer | 2026-10-25 | Slower, and peak memory rose 1.6 GB | n/a |
| Small `batching_threshold` on incremental requests | 2026-10-20 | A threshold of 100 ran 3.5× slower than the default | The default (`None`) is fastest |
| Block state cached across requests | 2026-10-21 | Not built | It needs a caller protocol change, shared storage, and invalidation |
