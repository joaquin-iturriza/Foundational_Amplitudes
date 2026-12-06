# sourced by the loop_r submitters: sync_once <site>... syncs each site checkout once per batch, serialised across submitters
# by flock (two concurrent syncs failed with 'a branch named trunk already exists'), then adds --no-sync to EXTRA.
# SYNC_LOCK overrides the lock file (tests). A failed sync stops the batch.
sync_once() {
  case " $EXTRA " in *" --no-sync "*) return 0;; esac
  local s
  for s in "$@"; do
    flock "${SYNC_LOCK:-/tmp/loop_r_site_sync.lock}" site sync "$s" FA || { echo "sync_once: site sync $s FA failed" >&2; exit 1; }
  done
  EXTRA="$EXTRA --no-sync"
}
