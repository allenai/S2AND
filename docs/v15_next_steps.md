# S2AND 1.5 next steps

Open items for the 1.5 release run on fresh exports.
See the [1.5 runbook](v15_training_design.md) for commands and [negative results](negative_results.md) for rejected ideas.

## Decision rule

1. Be correct first, then as simple as high quality allows.
2. Simplify only with evidence of no quality loss. Add complexity only to fix a demonstrated error.
3. Do not stack machinery on machinery.

## 1. Validate the release on fresh exports

- Re-judge both gate cutoffs `(t_full, t_init)` on the final release ranker with the [cutoff method](v15_training_design.md#judge-and-set-the-gate-cutoffs). Never reuse cutoffs from an earlier ranker.
- Freeze the cutoffs, then compare against 1.4 on fresh blocks in both query views. Pre-register the pass bars: precision ≥ −0.10 points, cluster count within ±2%, planted same-person control accuracy ≥ 85%, and a rule for non-consensus items.
- Watch small European, Japanese, and Korean blocks, which leaned slightly worse on 4–8 sampled decisions, and `t_full` on natural full-name incremental requests.
- Keep EPS at 0.38 if the new heads keep cluster counts within ±2% of 1.4. Otherwise judge the marginal merges.
- Only if `t_full` fails on fresh data, test the pre-registered two-input gate (`logit(probability)` and `log1p(cluster_size)`). Do not restore the 120-feature gate.

## 2. Retune the linker

- The linker trains only on `candidate_gold_scored` rows, about 22% of candidates. It never sees the unlabeled small clusters it scores at runtime. About 45% of fit-pool top-1 picks lack gold judgments.
- Add two opt-in training variants when fresh data lands. Judge each on paired cost with a fixed pass bar.
  - `c2`: reweighting only. Add no `query_view` feature, so the feature contract and Rust stay unchanged.
  - `c3`: `c2` plus unlabeled top-25 candidates as negatives, only for queries whose gold identity has a verified-pure seed among the candidates. Never use them for new-author or whole-author holdout queries. Watch for the same author split into an unlabeled cluster at EPS 0.38.
- Search recipes with `train_linker_and_finalize.py --tune-ranker`. It runs surname-family grouped cross-validation, a whole-author-holdout false-link guard, and a confirmation gate against the incumbent. It writes a candidate target and provisional cutoffs, never a bundle.
- A tuned target needs new cutoffs. Fit it with provisional `--gate-cutoffs`, judge them on that bundle, then stamp them with `apply_reviewed_eps.py --gate-cutoffs`.
- When `c2` or `c3` lands, recheck the tuner's confirmation guards against the new labels and weights. Also give the tuner any row filter or cap that `fit_linker` starts applying; today both train on the same rows.

## 3. Compare models beyond standard B3

- Standard B3 weights authors by mention count. `s2and.metrics.author_b3_sums` and `author_b3_metrics` give each author one vote, and report clean and swallowed author rates next to standard B3 and the cluster count.
- `author_unhappiness` scores each author's main profile, the cluster that holds most of the author's signatures. It is `mixed_weight × author_mixed + author_split`: the share of that profile that belongs to other authors, and the share of the author's signatures outside it.
  - A false join mixes two authors and a missed join splits one. The default `mixed_weight` of 2 therefore charges a false join about four times a missed join, the ratio the linker cutoffs use.
  - On eight holdout giants with the mock 1.5 heads, EPS 0.38 gave 6.2 mixed and 8.4 split per 100 authors. The score fell at every cut down to 0.30, the lowest tested, for weights 1 to 4. Gold covered 15% of mentions, so judge marginal merges blind before moving EPS.
  - Like any score that prefers precision, it rewards more clusters at a fixed EPS. Compare models at matched `author_split` or matched cluster count.
- Compare two models at matched cluster count. On giants, 3.5% more clusters alone raised author F0.5 (precision-weighted F) by 0.20 points at a fixed cut, so splitting looks like a gain. The helper reports precision, recall, and F1; compute F0.5 from them if needed.
- At matched cluster count, the pairwise challengers kept about 70% of their giant gain, but every interval crossed zero once model-seed variation was counted. None beat the 1.4 recipes reliably.
- Use at least three model seeds. Seed variation dominated the intervals, so more seeds help more than more blocks.
- The holdout and giant gold misses merges between homonyms without ORCIDs. Pair these metrics with cluster-count drift and blind judging.

## 4. Untested modeling ideas

- Sweep the main and nameless blend weight `w` and log-odds blending jointly with EPS on `eps_cal` blocks and giants, under the close-pair bonus.
  - [Negative results](negative_results.md) tested only `AND`, `OR`, and main-only against 50/50, on v1.3 benchmark validation blocks without the close-pair bonus.
  - Each 1.4 head is calibrated alone (logistic slope 0.985 main, 1.019 nameless), but their 50/50 probability average is underconfident (slope 1.534, intercept +0.905). That motivates log-odds blending.
  - Do not fit `w` on benchmark pair validation, where it would push toward main and weaken the anti-homonym prior. Keep nameless trained independently of main.
  - Shipping `w ≠ 0.5` or log-odds blending needs changes to `clusterer.json` and `s2and_rust`.
- If request latency matters, try a tree-capped nameless search. A 92-tree nameless head cut nameless scoring 1.8–2.4× and request time 6–12% against the 254-tree incumbent. Select it on blend AUC or recalibrated log loss, not raw blend log loss.

## 5. Clean up before merging PR #80

- Promote one clean copy of the Step 9 judging and replay scripts into `scripts/judging/` when Step 9 starts.
- Replace judge model names and internal report references in the 1.5 docs. Resolve the "Update at v1.3 release" items in `release.md`.
- Optionally prune the legacy JSONL `gate_thresh` path. Keep the helpers that `judged_bank.py` imports.
