# Judge author pairs with the bank

Run `python -m scripts.judging.judged_bank` from the repository root through the project environment.

## Capture production decisions

Use an existing EPS replay with one explicit EPS. For example, reuse available distance caches:

```text
uv run --offline --no-sync python -m scripts.eps.sweep_eps_on_linking_gold --dataset DATASET --arrow-root ARROW_ROOT --model-path MODEL --batching-threshold 15000 --distance-cache-dir DISTANCES --output-dir SWEEP_DIR --eps-values 0.38 --capture-dir CAPTURE_DIR --block-role-assignments freeze/assignments.json --identity-evidence evidence/manifest.json
```

The replay writes one Parquet file per block. Each row is the last linker decision for one
`query_signature_id`. Bulk-only blocks have no linker decisions and get an empty table.
Each row includes `query_view`, `eps`, `pass_index`, `final_action`, and `exclusion_reason`.
`candidate_component`, `candidate_signature_ids`, and `chosen_probability` describe the scored
choice, including ordinary gate abstentions. `runner_up_component` and `runner_up_score`
describe the highest-scoring allowed row from another component. Forced links retain their
scores and targets and are excluded from judging.

`target_component` and `target_signature_ids` describe the accepted link, when present.
`target_seed_signature_ids` omits members that attached in earlier passes. Residual clusters
can supply new seeds. Compare linked targets across arms with `targets_match` in
`scripts.judging.decision_capture`. The targets match when their seed lists intersect.

## Build a package

```sh
uv run --offline --no-sync python -m scripts.judging.judged_bank build-package \
  --bank BANK --captured decisions.parquet --strata strata.json --snapshot ARROW_ROOT \
  --block-role-assignments freeze/assignments.json --identity-evidence evidence/manifest.json \
  --orcid-cache PRIVATE/orcid-cache --output-dir BLIND_DIR --key PRIVATE/key.json
```

Pass a replay capture file or its directory to `--captured` directly. Set quotas for the
`full` or `initial_only` views you want judged. The bank samples scored choices for links
and ordinary gate abstentions. It skips rows with an exclusion reason and views without a
quota. Supply the identity ledger for frozen gate captures. The bank uses it to skip candidates
with a vetoed member before sampling or reuse and to get scored labels for reuse checks.

For experiment-defined comparisons and strata, provide one row per comparison with these
Parquet columns:

| Column | Value |
|---|---|
| `block` | Name block in the frozen Arrow snapshot |
| `query_signature_id` | Signature shown as Record A |
| `target_signature_ids` | All candidate members at decision time |
| `labeled_signature_ids` | Labeled members of that candidate, or an empty list |
| `shown_group_signature_ids` | Optional Group B display. The tool samples this list when absent. |
| `stratum` | A key in the quotas map |
| `target_component`, `model`, `arm` | Optional private strings |
| `score`, `cutoff` | Optional probabilities in [0, 1] |

Keep one row per distinct query and shown Group B. Assign strata in the experiment's capture code.
An example strata file is:

```json
{
  "package": "2026-11-26-example",
  "seed": 42,
  "max_shown": 8,
  "quotas": {"lower": 30, "upper": 50},
  "controls": {"same": 6, "different": 6}
}
```

The tool reuses an earlier pair when its query and block match, every previously shown
signature is in the candidate, and those signatures make up more than half of the union of
the candidate's labeled members and its previously or currently shown members. The private
key records every matching bank pair and the bank version. It also records the number drawn
divided by the eligible unjudged count for each stratum.

Pass `--sample-before-reuse` when the quota counts both new and reused judgments. Each
stratum's eligible count then includes bank matches. The tool draws the quota from that
full stratum before replacing matching draws with reused verdicts. Both kinds of draws
carry the same inclusion probability. The private key reports fresh and reused counts.
Pass `--max-authors N` to show the first N author-list entries per paper and an ellipsis
for omitted entries. The focal author remains visible in its own field.

Supply `--block-role-assignments` and `--identity-evidence` to plant controls. The ledger
identifies pure pairs among the unjudged candidates left after sampling. Set aside a capture
stratum with quota zero if the experiment supplies a distinct control pool. Use an empty `controls`
map to build without controls. Set `--orcid-cache` outside the blind directory for public ORCID lookups.

Set a positive `different_same_name` control quota to plant distinct ledger identities
whose public ORCID person records show the same normalized given name or leading initial.
The ordinary `different` control requires two nonempty, distinct normalized given names. The tool
assigns each pair to one slot when a pair qualifies for both.
Both control types have gold verdict `different` and contribute to the combined judge check.

Give each judge `BLIND_DIR/package.md` in a separate folder. Keep the answer key and bank private. If the draw
produced zero items, use the key's reuse records directly.

## Freeze verdicts and check judges

Freeze both verdict files before merging. Set the thresholds before building the package.

```text
uv run --offline --no-sync python -m scripts.judging.judged_bank merge-verdicts --bank BANK --key PRIVATE/key.json --judge fable judgments_fable.jsonl --judge neon judgments_neon.jsonl
uv run --offline --no-sync python -m scripts.judging.judged_bank judge-check --bank BANK --package 2026-11-26-example --judge-different 0.8 --consensus-different 0.7 --consensus-same 0.85
```

Each judge file needs one JSON object per item with its integer `item`, a `verdict` of `same`,
`different`, or `cannot_tell`, and a `confidence` of `low`, `medium`, or `high`.
Reimporting the same bytes returns the existing version. Import later judges with the same key.
Use `--judge` to choose judges for threshold checks and `--exclude-disputed` to exclude flagged controls.
An unmet threshold exits with status 1. A consensus verdict requires both judges to agree on
`same` or `different`.

Read the highest numbered directory under `BANK/versions`. Its `judgments.parquet` contains one
row per package item and judge. Its `pairs.parquet` indexes occurrences and per-item judge-pair
consensus by a stable hash of the query and sorted shown signature IDs. Find the original
JSONL by its SHA-256 file name under the version where it was first added.

Use this command for package assembly, verdict storage, and judge checks in place of the
per-package implementations. Keep population definitions, threshold fits, and paired costs in
the experiment. `review_packets.py` supplies the blind validation and Markdown renderer. `gate_exemplars.py` supplies frozen paper metadata.

## Large panels and metadata refreshes

- **Shard packages above ~1,000 items.** `review_packets.py` compiles a single alternation regex over all `private_ids` in a package, so multi-thousand-item packages stall in Python `re`. Split large labeling panels into 500–1,000 item shards (each with its own `key.json`) and merge each completed shard incrementally with `merge-verdicts`.
- **Reuse rules across metadata refreshes.** `judged_bank.py` builds `pair_id` by hashing `[query_signature_id, sorted(shown_group_signature_ids)]` (excluding `block`, metadata, and the full `target_signature_ids`). Reuse is direct for an embedding-only refresh after verifying that `corpus_paper_id-position` endpoints still refer to the same author slots. However, `cannot_tell` verdicts depend on the text originally shown, materially revised affiliations/author slots require checking what the original judgment covered, and linker component judgments remain bound to the bank's strict-majority shown-member coverage rule against the new component.
- **Sampling and control hygiene.** For hard non-ORCID slices (initial-only, same-name topical collisions), top-K SPECTER2 cosine neighbors yield far more decisive positives than random in-block pairs (though `cannot_tell` still runs 50–67% on initial-only pairs). Always store stratum pool sizes for population reweighting, show the nearest/highest-evidence members rather than a different random subset than the one scored, and plant controls through the *same* confusability sampler using only fully verified shown members screened for duplicate and mis-assigned ORCIDs (random controls underestimate judge error on hard collisions, partially verified cluster controls confound impurity with judge error, and unscreened hard distinct-ORCID controls enrich heavily for duplicate ORCIDs and mis-assigned single signatures). Register planted controls through `judged_bank`'s own control mechanism—not only external metadata—so downstream consumers do not accidentally train or evaluate on them.

## Web-assisted judging and packet hygiene

Prefer web-assisted judging (low effort with web search, retrying `cannot_tell` items at medium effort)
over paper-only judging when evaluating uncertain non-ORCID pairs.
On the December 2026 stratified pilot (3,000 natural boundary pair packets and 300 planted controls), a
combined cascade—two paper-only judges first (resolving 810 decisive natural pairs), followed by a single
web-assisted judge at low effort with a medium-effort retry on `cannot_tell` (resolving 2,114 decisive
natural pairs)—cut residual `cannot_tell` from 36.1% to 2.5%. That cascade scored 98.0% (294/300) on the
planted controls, with 98/100 in each class (`same`, `different`, `different_same_name`), whereas paper-only
judges alone abstained on 39–54% of the planted `different` and `different_same_name` controls and decided correctly on only 43–54% of them (and missed 20–23% of high-confidence giant `different`
controls in the linker review; see [Retune the linker](v15_next_steps.md#2-retune-the-linker)). On the second
stratified batch (3,000 natural pairs and 200 planted controls, web-first at low effort with medium-effort
retry), residual `cannot_tell` was 1.8% (55/3,000; 131/6,000 = 2.18% combined across both batches) and planted
controls scored 200/200. Note three caveats: planted controls carry ORCIDs on both sides (making 98–100% an
optimistic upper bound for unlabeled pairs), web-first judging on cutoff packages needs its own judge-check
rather than reusing pair-cascade rates, and because the web-assisted judge resolved 987 of 1,082 natural-pair
offline abstentions to `different` versus 45 to `same` (50 unresolved), audit a random sample of web-resolved
natural `different` calls with a judge from a different model family or source-backed human review—especially
when training labels and blind audits come from the same judge family. Keep the pre-registered judge-check
bars and report paper-only and web-assisted control scores separately.

Apply these four hygiene checks across the packet lifecycle:

1. **Before sampling — filter by S2AG paper eligibility and redact restricted abstracts.** Keep only
   papers on the release's Semantic Scholar Academic Graph (S2AG) allowlist before drawing strata, and
   redact abstracts absent from the abstract-sharing allowlist rather than dropping those eligible papers,
   so quotas and inclusion probabilities reflect the full shareable paper pool.
2. **When rendering packets — scrub ORCID identifiers from all text.** Remove `orcid.org` URLs and bare
   `0000-0000-0000-000X` IDs from `author_affiliations` and every free-text field. The pilot found 38
   rendered items (28 natural, 10 controls) with leaked IDs even when built with `use_orcid_id=False`.
3. **When reading/writing JSONL — read line by line and strip Unicode line separators.** Strip `U+2028`,
   `U+2029`, `U+0085`, `U+000B` (`\x0b`), and `U+000C` (`\x0c`) from every field. Never split packet or
   verdict files with `str.splitlines()`: in repo code (`judged_bank.py` `read_verdicts`) a split record
   fails loudly on malformed or missing `item` keys, whereas scratch scripts relying on positional lines can
   silently shift item numbers.
4. **After verdicts arrive — audit packet rotation automatically on every batch.** Strip URLs from `reason`
   text before matching (otherwise URL slugs like `hoc-phan` falsely trip surname regexes), flag any item
   whose prose `reason` names a different batch surname and omits its own item's surname, and rejudge every
   item of a flagged packet. (Because `reason` may be empty and same-surname swaps evade surname matching,
   treat this as a necessary catch rather than a complete proof of alignment.)
