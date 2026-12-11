#!/usr/bin/env bash
# Clone or fast-forward the read-only HRC reference checkout at reference/household-report-card.
# It is gitignored on purpose (private repo): never vendor it, never commit it, never edit it from here.
set -euo pipefail

REPO_URL="${HRC_REFERENCE_URL:-git@github.com:lgarceau768/household-report-card.git}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/reference/household-report-card"

if [ -d "$DEST/.git" ]; then
  if [ -n "$(git -C "$DEST" status --porcelain)" ]; then
    echo "error: $DEST has local changes; it is read-only. Discard them (git -C $DEST checkout -- .) and rerun." >&2
    exit 1
  fi
  git -C "$DEST" fetch --depth 1 origin
  git -C "$DEST" merge --ff-only FETCH_HEAD
else
  mkdir -p "$(dirname "$DEST")"
  git clone --depth 1 "$REPO_URL" "$DEST"
fi
echo "reference at $(git -C "$DEST" rev-parse --short HEAD) ($DEST)"
