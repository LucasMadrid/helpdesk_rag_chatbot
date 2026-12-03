# 0014. Keep the strict abstain rule: no near-miss citations

- **Status:** Accepted
- **Date:** 2026-12-03

## Context

Prompt rule 3 says: if no source answers the question, say the documents don't cover it and cite nothing. Some questions miss by a variant only, for example SecureLink on Linux when a source lists SecureLink's supported operating systems. Rule 3 then throws away a source that would help, so we tried a near-miss rule: state what the related source covers, cite it, and say the user's exact case isn't covered.

The answer eval (W6-03, README "Answer metrics") counts an answer as abstained when it cites nothing, and an unanswerable question should abstain. The tune split has 5 unanswerable questions, so each leak costs 0.2 of `abstain_rate`. All runs use `run_answers` on the 25 tune questions (`recursive` namespace, `RETRIEVAL_K=4`, `RETRIEVAL_MIN_SCORE=0.65`). The production prompt (`helpdesk-system` v1) ran 3 times with `PROMPT_LABEL=production`. Each candidate was pushed to Langfuse with the `candidate` label and run with `PROMPT_LABEL=candidate`: 3 times for the loose rule, 6 times for the tight one. The tight rule exists as Langfuse versions 3 and 4 with identical text (v4 is a re-push), so its runs show `prompt_version` 3 (runs 1 and 2) or 4 (runs 3 to 6) in their metadata.

## Options considered

1. **Near-miss rule, loose (v2).** Rule 4: "one covers a closely related case (for example another device, operating system or employee group)".
2. **Near-miss rule, tight (v3).** Rule 9: an exception to rule 3 only for the same tool, policy or benefit with a different variant, with two examples, "a source that only shares a word or topic with the question does not count", and "if unsure, follow rule 3".
3. **Count "says not covered" as abstaining.** Change the metric instead of the prompt. Needs a judge call per answer, and changes the definition right before the W6-04 baseline.
4. **Keep rule 3 as it is (v1).**

## Decision

We choose option 4. The near-miss rule is dropped, and `SYSTEM_PROMPT` stays as in v1. `production` stays on v1; v2 to v4 remain in Langfuse as a record.

| Prompt | Runs | `citation_precision` | `citation_coverage` | `false_abstain_rate` | `abstain_rate` |
|---|---|---|---|---|---|
| v1 production | 1 / 2 / 3 | 0.865 / 0.813 / 0.917 | 0.850 / 0.850 / 0.800 | 0 / 0 / 0.05 | 1.0 / 1.0 / 1.0 |
| v2 near-miss (rule 4) | 1 / 2 / 3 | 0.963 / 0.882 / 0.978 | 0.850 / 0.850 / 0.850 | 0 / 0 / 0 | 0.8 / 0.6 / 0.6 |
| v3 tightened (rule 9) | 1 to 6 | 0.873 / 0.884 / 0.850 / 0.857 / 0.840 / 0.923 | 0.875 / 0.850 / 0.850 / 0.875 / 0.850 / 0.850 | all 0 | 0.8 / 1.0 / 1.0 / 1.0 / 1.0 / 1.0 |

Leaks: v2 cited on Q15 (mobile phone) in all 3 runs and Q12 (guest Wi-Fi) in runs 2 and 3; v3 cited on Q11 (Dublin parking) in run 1. `current_version_rate` was 1.0 in every run.

Neither rule helped answerable questions: `citation_coverage` stays within 0.80 to 0.875 for all three prompts, the same spread as v1's own run-to-run noise. v2's higher precision comes from the near-miss citations themselves: "the guide covers X" is easy for the judge to call supported.

Option 3 was rejected: "unanswerable means no citation" is simple, needs no judge, and matches rule 3.

## Consequences

**Benefits**

- `abstain_rate` stays at 1.0, so W6-04 starts from a stable baseline.
- An abstain never cites, so a cited source always means the answer uses it.

**Costs**

- A true near miss (same tool, other variant) gets a plain "not covered" and a contact, not the related fact.

**When to revisit**

- If users ask for near-miss help: enforce it in code, not the prompt, for example by checking the cited chunk's `doc_id` against the question's topic, or with a judge in the eval (option 3) after the W6-04 baseline.

## Lessons learned

- Q12, "What is the guest Wi-Fi password?", with v2 (trace `a1a03856be6dab70b99498a9a3fe3532`): *"The VPN guide notes that guest Wi-Fi may block VPN traffic, but it doesn't provide the guest Wi-Fi password [1]. The documents don't cover the password; contact the Service Desk…"* The bot declines and invents nothing, but cites a chunk that only shares the words "guest Wi-Fi". It is not a related case and doesn't help the user, yet it counts as a leak.
- Q15, the mobile-phone question, leaked in all 3 v2 runs: it cited the laptop-request chunk ("monitors, docking stations and other peripherals are ordered through the accessories form").
- Tightening the wording fixed both, but the model found a new one: Q11, "Where can I park my car at the Dublin office?", cited the EUR 60 public-transport commuting allowance (v3 run 1, trace `2123c6542e6e92f4d876bce705a904cf`). The rule says shared topic doesn't count; the model still read "commuting to Dublin" as the same benefit.
- Q11 is a fair borderline case, and our labels don't draw the line cleanly. Its expected answer says "The commuting allowance covers public transport only; ask Facilities or your manager", so the reference itself uses the allowance, yet the label wants no citation (`sources: []`). Q15 is the same: "the laptop process covers laptops only". The line between near miss and unanswerable is blurry in the dataset, and a prompt rule can't follow a line the labels don't draw. Any future near-miss rule needs the labels fixed first: decide per question whether the related source should be cited, and record it in `sources`.
- 5 of 6 runs at 1.0 is not a pass. Runs 2 to 6 alone would have accepted v3; only run 1 showed the leak. A rare leak needs several runs to show up, so a prompt change that touches abstaining needs at least 3 runs, judged on the worst one. A prompt exception to an abstain rule gives the model a reason to cite, and wording alone doesn't hold that line run after run.
