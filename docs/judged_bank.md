# Blind judgments and historical evidence

Use [the release runbook](release.md) to produce the draw. Each independent study starts empty.
A historical answer never replaces a fresh question. No command below contacts a judge or fetches
a person record. Arrange authorized judging separately and retain the exact input files.

| Study | Population | Result |
| --- | --- | --- |
| Cutoff | `gate_thresh`, top choices from natural initial-only and simulated full-name requests | Two [supported correctness crossings](v15_training_design.md#judge-and-set-the-gate-cutoffs) |
| Clustering | `dev_test`, ordinary missing-label changes on viable candidates, plus join and split events after a count change past 2% | Diagnostic 2:1 cost and the [event check](v15_training_design.md#review-production-eps) |
| Upgrade | `dev_test`, missing-label changes including flagged profiles against each distinct full 1.5 reference | [Binding 2:1 cost](v15_training_design.md#blind-upgrade-comparisons) per comparison |
| Linker | Changed natural full-name decisions and giant initial-only attachments on `final_test` against 1.4 or in a [separate upgrade study](v15_training_design.md#which-cards-to-run) on `dev_test` against full 1.5 | [Paired 4:1 cost](v15_training_design.md#validate-on-fresh-blocks) for each view |

## Capture production decisions

`scripts.linker.replay` records the last action after rejections. Each `replay.json` identifies
requests, settings, query lists, seeds and per-block outputs. Cutoff replays also record the best
eligible component and its probability, even on ordinary abstentions. Evaluation replays also
write `assignments.parquet` and an `attachments/` capture per block. The reference uses the
[isolated 1.4 wheel](release.md#replay-both-arms).

Freeze priors, design files and spending limits before observing outcomes. These numbers illustrate
the file shapes. Choose quotas and minimum support on development and get approval for the budget.

~~~json
{"seed":42,"score_edges":[0.4,0.6,0.7,0.8,0.9],"per_band":40,"max_shown":5,"min_near":40,"min_blocks":5}
~~~

Use this format for `CUTOFF_DESIGN`. Each view gets an independent stratum per band. An exact edge
enters the higher band. A cutoff needs `min_near` labelled answers from `min_blocks` blocks
within 0.10 of its crossing. For `LINKER_DESIGN`
specify a decision budget per view and a minimum per nonempty disagreement direction.

~~~json
{"seed":42,"per_view":200,"floor":20,"max_shown":5}
~~~

Run `draw linker` first with `--role dev_test` on the rehearsal replays to check overlap, coverage
and attainable quotas. If eligibility excludes disagreements, compare the logged counts by
direction with the eligible counts. Even an apparent tie on all eligible actions says nothing
about omitted decisions. Inspect which target sizes and blocks lost coverage. Record separate
losses from any additional sharing restrictions. Do not use rehearsal answers to confirm the linker.
A switch consumes two items for one decision. The development clustering draw is already produced by
`compare_assignments --draw`. After a count change past 2%, it also contains the event reviews of the candidate's joins and splits.

Read the private linker draw log before dispatch. The draw warns when a view is empty
or would fall short of [decisive support](#decisive-support) even with every sampled change
resolved. More judge calls on those changes cannot supply missing blocks. Check dated
query coverage and concentration during rehearsal. Keep the registered seed and draw fixed.

Linked targets agree if their complete member sets match or they share a decision-time seed.
The recorder excludes earlier successful attachments throughout a bulk call, including the
[reunite-only step](subblocking.md#reunite-only-step). Residual clusters can supply new seeds.
Inspect the eligible counts for identical targets with disjoint seeds and for partial overlap
among agreements and switches separately. Complete-target eligibility applies in every case.

Distinct targets with disjoint seed histories remain a switch. If the two sampled displays
match, the draw stops before sampling decisions. Find the query by its one-based position
in the sorted union of query IDs for the block and view. Compare both captures and escalate
the sampling ambiguity before judging. Never discard a switch or redraw just that question.

## Draw an upgrade comparison

On the registered blind fit seed, supply each arm's final `eps_cal` selection and its
[development grid](v15_training_design.md#model-upgrade-experiment). The grid root contains
one directory per dataset with a completed production summary and assignment files. Use
full 1.5 as the incumbent. Freeze `UPGRADE_DESIGN` before fitting. For example

~~~json
{"model_seed":42,"seed":17,"per_cell":50}
~~~

~~~bash
D="$RUN/upgrade-blind"
mkdir -p "$D"
uv run --offline --no-sync python -m scripts.judging.draw upgrade \
  "${LEDGER[@]}" --design "$UPGRADE_DESIGN" \
  --candidate "$CANDIDATE_SELECTION" "$CANDIDATE_GRID" \
  --incumbent "$REFERENCE_SELECTION" "$REFERENCE_GRID" --output-json "$D/draw.json"
~~~

The draw binds both calibrations, all three assignment sets and the frozen ledger. It
uses `dev_test` only. Sample uniformly without replacement within direction × card band
up to `per_cell`, using `seed` for deployment and `seed + 1` for a distinct reverse match.
Both endpoints must pass ledger eligibility. A missing Gold identity on at least one
endpoint puts the pair in the blind population. Count fully labeled changes separately.
The `flagged` volume overlaps these counts here. The ordinary draw excludes it.

Package only a `draw` result. A missing size band or a comparison with no eligible
missing-label changes holds. Identical candidate and reference memberships stop the
attempt. The private key has one question per distinct unordered pair. Each comparison
uses only the questions it sampled and their own inverse probabilities. For sensitivity
divide these weights by the eligible missing-label pair count in the block or fragment
pair to balance blocks or events. Drop the highest-volume block separately per comparison.
Do not combine the audit with the ordinary draw, the linker study or archived labels.

## Build a package

Set `D` to the directory containing this study's `draw.json`. Use separate directories and
protocols for calibration, development and final. `PROTOCOL` is a private JSON file, for example

~~~json
{"study_id":"cutoff-v15","families":["family-a","family-b"],"max_items":1200}
~~~

Replace the family names with two independent judge families. The item cap includes controls.
It counts questions, not judge calls. Budget separately for
two initial votes per new item, one medium retry per judge abstention and any full-packet rejudging.
Do not spend past the approved cap.

Build both control inputs from the study's own role. The command writes `controls.parquet` and
`orcid-cache/` into a fresh private directory outside `$D/blind`.

~~~bash
uv run --offline --no-sync python -m scripts.judging.controls \
  "${LEDGER[@]}" --role gate_thresh --output-dir "$D/controls"
CONTROLS="$D/controls/controls.parquet"
ORCID_CACHE="$D/controls/orcid-cache"
~~~

- `CONTROLS` is an unlabeled Parquet pool from this role. The builder pairs scored Gold queries
  with the rest of their own Gold group and with one other Gold group from the same block.
  A hand-built pool needs `block`, `query_signature_id`, `target_signature_ids` (all members)
  and optionally `shown_group_signature_ids`. Use the same difficulty and display rules as
  the natural items. Screen namesakes for duplicate ORCIDs and misattributed papers. Leave
  control flags and gold answers to the assembler, which verifies every candidate against the
  ledger again. Never pass historical verdicts as controls. For a development event review,
  include both single-paper and multi-paper controls. When the displayed members are
  unspecified, the assembler offers each display size the new items show, capped by the
  target. Within same-person and within different-person controls, it prefers candidates
  whose shown paper count and query affiliation presence follow the new items, and falls
  back to any verified candidate when a kind runs short.
- `ORCID_CACHE` is a private directory of `<orcid>.json` files with `status` and `person`.
  The builder fills in each identity's most common spelled-out given name from the frozen
  bylines. Records from the ORCID person endpoint also work. The names only sort
  different-author candidates. Hard negatives require distinct identities and a shared
  normalized given name or initial. Ordinary negatives require nonempty different given names.
  A missing record for a checked identity stops assembly. Raise `--per-block` when assembly
  reports a shortfall.

~~~bash
uv run --offline --no-sync python -m scripts.judging.study package \
  "${LEDGER[@]}" --draw "$D/draw.json" --protocol "$PROTOCOL" \
  --controls "$CONTROLS" --orcid-cache "$ORCID_CACHE" \
  --output-dir "$D/blind" --key "$D/key.json"
~~~

Reconcile decisions, switched targets, controls and new items with the key.
If any new question shows three or more Group B papers, at least one planted control must
also do so. If any query lacks an affiliation, at least one control query must lack one too.
Assembly picks such controls first when the verified pool has them. On a gap, assembly
stops before writing the key or packet. Improve coverage in the verified pool and keep the sample and seed fixed. Check the negative controls
separately since the coverage check combines both classes. Finer gaps in exact display
size and affiliation availability produce a private warning. Compare frequencies, initials
and shared coauthors as well.
Never replace controls in response to their verdicts.
Between 1 and 11 new items cannot fit both control classes at 10–15%. Hold and record the
shortfall. With no new items skip sending the packet and score with no vote arguments.

## Web-assisted judging and packet hygiene

1. Gate papers before sampling. Mask restricted abstracts while keeping eligible papers.
   Remove emails, ORCID URLs and bare ORCIDs from all text. Inspect a sample of the rendered
   packet for identifiers and unintended model, score or role hints. Check the longest item
   before dispatch. For bylines over 40 names, the packet shows the first and last eight
   names and up to four neighbors on either side of the focal author when the position
   matches. Gaps are marked. A name absent from an excerpt is not evidence of absence.
   The same rule applies to controls and natural questions.
2. Give each family only `blind/package.md` in isolation. Keep the private key, controls,
   design, verdicts and input metadata outside its directory. Use low-effort web-assisted
   review with one medium-effort retry of each judge's own `cannot_tell` items. Instruct web
   judges never to consult Semantic Scholar author profile pages, which reflect the incumbent
   model's own clusters rather than independent ground truth.
3. Return one JSON object per original integer item ID on its own UTF-8 line. Allowed
   verdicts are `same`, `different` and `cannot_tell`. Confidence is `low`, `medium` or `high`.
   Preserve the ID even in a retry. Use `reason` for the query surname and a short public evidence reference.
4. Read physical JSONL lines and normalize Unicode separators. Reject missing, repeated or
   unexpected IDs. If a reason names a different batch surname while omitting its own after
   URL removal, rejudge the whole flagged packet. This check cannot detect every same-name
   swap or an empty reason. Retain failed files and use a new scoring destination.

The earlier 6,000-pair pilot left 131 items unresolved across its two batches. The first cascade
got 294/300 controls correct and the second web-first batch got 200/200. Both controls and
difficulty vary by study. Check the new judges on the actual study and inspect a random sample
of web-resolved negatives independently.

## Freeze verdicts and check judges

Set `VOTES` using the exact declared family identifiers. Add `--medium FAMILY FILE` only for
families that returned `cannot_tell`, covering exactly their abstentions. The example shows one
such family. If there were no fresh items set `VOTES=()`.

~~~bash
VOTES=(--judge family-a "$D/a.jsonl" --judge family-b "$D/b.jsonl" --medium family-a "$D/a-retry.jsonl")
uv run --offline --no-sync python -m scripts.judging.study score \
  --draw "$D/draw.json" --packet "$D/blind/package.md" --key "$D/key.json" \
  "${VOTES[@]}" --output-dir "$D/scored"
~~~

The scorer archives exact vote bytes and writes `frozen.json` before unblinding. Require
≥80% correct different-person controls per judge, ≥70% consensus on those controls and ≥85%
consensus on same-person controls. Retain every planted control in its check. Controls never
enter estimates. Failed controls produce a hold without an estimate. Return to the relevant
[calibration](eps_calibration.md#apply-the-reviewed-settings) or [decision](release.md#development-review)
step with `scored/result.json`. In paired studies, opposing decisive votes or unresolved
retries are undecided.

A cutoff answer is labelled when at least one judge commits and none commits the other way.
Opposing committed votes are a conflict. Conflicts and answers nobody commits on stay out of
the fit. Because one judge can label an answer alone, a cutoff study also fails when either
judge's own committed answers are wrong on more than 10% of either control class.
The development [event review](v15_training_design.md#review-production-eps) decides its
events the same way, so a draw that contains one applies the same control limit.

Each view fits `P(same) = sigmoid(a + b × logit(score))` on its labelled answers without
sampling weights. The cutoff is the score where the fit reaches 80%, the break-even for a 4:1
false-link cost. The crossing must rise with the score, lie inside the judged scores and have
`min_near` labels from `min_blocks` blocks within 0.10. Otherwise the view reports `hold` with
the reason and no cutoff. A supported view also reports a whole-block bootstrap interval, the
crossing with every unlabelled answer counted as same and as different, the largest block's
share of labels and the crossing without that block. These describe how far the estimate could
move. None of them selects the cutoff. Bring a wide interval, wide bounds or a dominant block
to the release owner before applying the result.

### Decisive support

For each changed linker view and each distinct upgrade comparison, require all three
conditions before interpreting the paired intervals.

- At least half the sampled disagreements are decisive, both by number and by inverse
  probability weight. A target switch needs two decisive answers to count once.
- At least two different blocks contain decisive disagreements.
- At least 1,950 of the 2,000 paired whole-block resamples retain a decisive disagreement.

Agreements stay in the linker cost denominator and contribute no support. A complete,
nonempty paired view with zero disagreements establishes parity. An empty view holds.
Report how many blocks contributed opportunities even on a tie. The draw and final
decision warn about excluded disagreements and ties based on a single block.
Such a tie describes that block alone. Quiet blocks add no evidence.
Insufficient support holds even with passing controls. Record the decisive count, volume
share, block count and usable draws. For upgrades also require a decisive answer in each
nonempty direction. In the event review each direction with events must meet the same three
floors, and the paired net cost of both directions must meet the last two. The cutoff rules are
separate.

## Look up old failures

Use `scripts.judging.archive` only after [freezing the development sample](release.md#development-review).
Supply the original version directory, the parent of `panel*/private/item_meta.json` indexes,
the combined Pilot-100 file and a JSON map from canonical block name to the original
`signatures.arrow` file relative to that map. The label store's `source-signatures.json` also works.
Where it lists a block's files by study, the lookup reads the `v483` and `pilot100` entries.
Keep both sources separate.

- Version 483 has 328,401 votes on 251,196 distinct questions in 115 blocks. Reconcile
  the original sampling indexes and retries to remove all 8,100 controls, including 7,794 without
  the bank flag. Start from 16,009 unopposed direct evaluation pairs in 26 blocks, including
  10,240 with agreement between the two original judge families. Exclude fitting, validation,
  disputed and group evidence. Group answers describe the displayed group only.
- Pilot-100 contains 6,000 natural pairs with at most one ORCID. Use up to 5,869 decisive
  pairs, counting the original Pilot-50 once. Earlier training experiments saw these labels.

Require a unique paper, author slot and compatible name in the same block. Check current
permissions and eligibility at both endpoints, reject collapsed or conflicting matches and
deduplicate unordered pairs. Read the retained and changed counts by source, size, Gold coverage
and judgment method. Zero retained means unmeasured. Investigate introduced joins and splits
alongside fixes. Selected historical cases cannot estimate a population rate or establish a gain.

Keep the original versioned Parquet files read-only. Each new release study writes its own
private evidence and leaves the archive unchanged.
