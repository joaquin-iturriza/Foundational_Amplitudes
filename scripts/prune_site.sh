#!/bin/bash
# The supervisor's storage upkeep for one site (projects.toml `maintain`): sweep/prune.py there, at most every 6 h,
# its per-sweep manifests appended on the laptop (~/.local/share/ccorch/artifacts/FA/prune/<site>.jsonl).
# What open studies hold reaches the site as CCORCH_HOLDS, which `site run` reads from the run registry here at each
# call, with the laptop's STUDIES.md blob and the words the site's checkout lacks (design H11, holds_words_cmd); each
# tool raises without it, and deletes nothing.
set -o pipefail
site=$1
out=~/.local/share/ccorch/artifacts/FA/prune; mkdir -p "$out"
tmp=$(mktemp)
prune="python sweep/prune.py --apply --submit-logs --caches --every 6 --exclude tp3_wadd_ tp3_waddm_"
# sweeps copied from another site have no result files here, so prune.py keeps all their models: the same rule from the
# trials' logs (tools/prune_copies.py; the user, 2026-10-23, "aren't we supposed to be pruning ... the models that
# don't win in a sweep?")
copies='python tools/prune_copies.py runs_from_lxplus --apply | grep -E "^PRUNED_COPIES|^manifest" | sed "s/^/SUMMARY copies: /"'
# per-event zero-shot prediction dirs nothing reads any more (tools/delete_debris.py preds: no file newer than 7 days, no
# open study or live job naming them; skipped when the site's STUDIES.md is not the laptop's; D605, 2026-11-28: "Then of course delete them, why would they even be there
# in the first place?")
preds='mkdir -p $SCRATCH/zz_cc_disk && python tools/delete_debris.py --classes preds --manifest $SCRATCH/zz_cc_disk/preds_$(date +%Y%m%d_%H%M).tsv | grep -E "^deleted|^SKIPPED" | sed "s/^/SUMMARY preds: /"'
if [ "$site" = ccin2p3 ]; then
    # CC's login nodes are not for scripts (its support, 2026-11-24, D544): both as one CPU job, each supervisor pass
    # reading the job the previous pass started (exit 75 = not ended yet, passed on: the supervisor skips it)
    timeout 300 site --timeout 4780 run --recurring --item '*' "$site" FA -- "$prune; rc=\$?; [ \$rc -eq 0 ] && { $copies; $preds; }; exit \$rc" > "$tmp" 2>&1
    rc=$?
    if [ $rc -eq 75 ] && grep -q CCJ_NO_RESULT "$tmp"; then cat "$tmp"; rm -f "$tmp"; exit 75; fi
else
    timeout 3000 site --timeout 2990 run --item '*' "$site" FA -- $prune > "$tmp" 2>&1
    rc=$?
fi
grep '^PRUNE ' "$tmp" | sed 's/^PRUNE //' >> "$out/$site.jsonl"
grep '^SUMMARY' "$tmp"
# a word class skipped (the site's STUDIES.md is neither the laptop's nor the site commit's the laptop read the words
# beyond, or those words did not fit): exit 1, so the supervisor opens one MAINTAIN event (seen in the index and take)
# instead of a line in its output only (repo-reviewer finding 7 on cff4a5fa5); `site sync` of the site clears it
if [ $rc -eq 0 ] && grep -q '^SUMMARY preds: SKIPPED' "$tmp"; then
    echo "prune_site: the preds class was skipped on $site (its word holds could not be read as the laptop's); site sync $site FA clears it"
    rc=1
fi
# a study held every run (an item --match like `*` with no `- runs:` line in its section): nothing was pruned; exit 1
# so it is one MAINTAIN event, not a silent stop of D19's prune (sweep/prune.py open_holds)
if [ $rc -eq 0 ] && grep -q '^SUMMARY holds: .* holds every run' "$tmp"; then
    echo "prune_site: nothing was pruned on $site: a study holds every run; give its section a '- runs:' line naming its runs"
    rc=1
fi
[ $rc -eq 0 ] || tail -5 "$tmp"
rm -f "$tmp"
exit $rc
