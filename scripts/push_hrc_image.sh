#!/usr/bin/env bash
# Build the HRC app image at a git ref and push it to the Terraform-managed ECR repo.
#
#   scripts/push_hrc_image.sh [GIT_REF]      # default: feature/llm-provider-sagemaker
#   PUSH=0 scripts/push_hrc_image.sh         # local build only (--load), no AWS calls, no ECR
#
# The build runs from a throwaway "git worktree add" in a temp dir, never from the operator's HRC checkout, and the
# worktree is removed on exit. The image is linux/arm64 (Fargate Graviton) and tagged with the HRC commit sha and latest.
# docs/plans/hrc-dockerfile-seed.patch (one COPY line so the demo fixture is in the image) is applied to the throwaway
# worktree only when the Dockerfile does not already copy seed/demo.
set -euo pipefail

REF="${1:-feature/llm-provider-sagemaker}"
HRC_REPO="${HRC_REPO:-/Users/lgarceau/Code/personal/household-report-card}"
export AWS_PROFILE="${AWS_PROFILE:-llm_class}"
PUSH="${PUSH:-1}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ "$PUSH" = 1 ]; then
  REPO_URL="$(terraform -chdir="$HERE/infra" output -raw app_ecr_repository_url 2>/dev/null || true)"
  if [ -z "$REPO_URL" ] || [ "$REPO_URL" = null ]; then
    echo "No ECR repo in Terraform state: run 'terraform apply -var create_app=true ...' in infra/ first." >&2
    exit 1
  fi
else
  REPO_URL=hrc-local
fi

SHA="$(git -C "$HRC_REPO" rev-parse --verify --short=12 "$REF^{commit}")"
TMP="$(mktemp -d)"
cleanup() {
  git -C "$HRC_REPO" worktree remove --force "$TMP/hrc" >/dev/null 2>&1 || true
  git -C "$HRC_REPO" worktree prune >/dev/null 2>&1 || true
  rm -rf "$TMP"
}
trap cleanup EXIT

git -C "$HRC_REPO" worktree add --detach "$TMP/hrc" "$SHA" >/dev/null
if ! grep -q 'seed/demo' "$TMP/hrc/Dockerfile"; then
  git -C "$TMP/hrc" apply "$HERE/docs/plans/hrc-dockerfile-seed.patch"
fi

if [ "$PUSH" = 1 ]; then
  REGISTRY="${REPO_URL%%/*}"
  REGION="$(echo "$REGISTRY" | cut -d. -f4)"
  aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$REGISTRY" >/dev/null
  OUT=--push
else
  OUT=--load
fi

docker buildx build --platform linux/arm64 --provenance=false "$OUT" \
  -t "$REPO_URL:$SHA" -t "$REPO_URL:latest" "$TMP/hrc"

echo "built $REPO_URL:$SHA (HRC $REF)"
if [ "$PUSH" = 1 ]; then
  echo "next: terraform -chdir=infra apply -var create_app=true -var app_image_tag=$SHA ... (see infra/README.md)"
fi
