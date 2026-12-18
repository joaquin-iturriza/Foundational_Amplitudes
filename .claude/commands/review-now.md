---
description: Run the reviewers on a study's unreviewed work (its commits since the section's last code reviewed)
allowed-tools: Bash, Agent
---

`$ARGUMENTS` names the studies (their `STUDIES.md` section names). For each, read its section's `checks` line
and run, **in parallel** (one message, several Agent calls):

- `repo-reviewer` on its code commits since its last `code reviewed <commit>` (the range and the study named in
  the brief);
- `notes-editor` on its `docs/results.tex` change, when its finding changed the notes;
- `claudemd-keeper` on any change to the rules files since its last review.

Each reviewer ends with `PASS at <sha>` or `FIX at <sha>`; on a pass the study's worker writes
`code reviewed <sha>` into the section.

Then report back: one line per reviewer with its verdict, followed by only the items that need my decision.
