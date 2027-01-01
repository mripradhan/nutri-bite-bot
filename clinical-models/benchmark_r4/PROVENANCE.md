# How `cases.jsonl` and the draft annotations were made

Recorded 30 December 2026, from G's account.

- G wrote 10 sample cases and gave them to GPT. GPT generated the rest.
- GPT was not given access to this repository, so it did not see the verifier, the synonym
  file or the development cases.
- `"author": "GPT+G"` marks every record. Which records are G's own samples is not recorded.
- The labels have not been independently checked by a person.
- Update, 1 January 2027: G reports that G and the co-author have since checked the labels.
  Both are authors of the paper, so this is not an independent check.
- The files were pasted into a Claude session (Claude helped build the verifier). Claude did
  not check or edit any recipe or label; it changed only the `author` field.

**What can be claimed:** an AI-generated benchmark, seeded with author-written examples, from a
generator with no access to the verifier. It is **not** an independently human-authored or
human-annotated benchmark.

Do not change the verifier in response to these cases before they are frozen and scored.
