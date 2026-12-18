#!/bin/bash
# CLAUDE.md, Talking to Joaquin: "Never AskUserQuestion" (the user, 2026-10-25: "if you have something that needs my decision, you usually just say it in the
# message, and when I come back I answer, not prompt a choice for me to make that stops the turn until I answer"):
# the interactive question prompt ends the turn until the user replies, so it is refused here. A question goes into
# the study's STUDIES.md section (design C6) and reaches him in the message; only what needs the answer waits.
echo "no_blocking_question: AskUserQuestion is refused in this project (CLAUDE.md, Talking to Joaquin: never AskUserQuestion). Put the question into the study's STUDIES.md section under \"questions to Joaquin\" (plain words, the date, why it is his), mark only the step that needs it \"waits on Joaquin\", and continue with everything else." >&2
exit 2
