#!/usr/bin/env bash
# No arguments = private rehearsal. Only use the explicit publish flag after team approval.
set -euo pipefail
cd "$(dirname "$0")/.."
repo=YichengDraw/ai305-a3-rule-policy-group3
mode=${1:---check}
case "$mode" in
  --check|--publish) ;;
  *) echo 'Use --check or --publish' >&2; exit 2 ;;
esac
test "$(gh repo view --json nameWithOwner --jq .nameWithOwner)" = "$repo"
test "$(git branch --show-current)" = main
if [ -n "$(git status --porcelain)" ]; then echo 'Commit or separate the outstanding changes before release.' >&2; exit 1; fi
head=$(git rev-parse HEAD)
test "$(gh api "repos/$repo/commits/main" --jq .sha)" = "$head"
visibility=$(gh api "repos/$repo" --jq .visibility)
echo "$repo · $visibility · $head"
deploy=false
if [ "$mode" = --publish ]; then
    if [ "$visibility" = private ]; then
        gh repo edit "$repo" --visibility public --accept-visibility-change-consequences
    fi
    test "$(gh api "repos/$repo" --jq .visibility)" = public
    if [ "$(gh api "repos/$repo" --jq .has_pages)" = false ]; then
        gh api --method POST "repos/$repo/pages" -f build_type=workflow --silent
    elif [ "$(gh api "repos/$repo/pages" --jq .build_type)" != workflow ]; then
        echo "An existing Pages deployment uses another source." >&2
        exit 1
    fi
    deploy=true
fi
result=$(gh workflow run pages.yml --repo "$repo" --ref main -f "deploy=$deploy")
echo "$result"
run=${result##*/}
case "$run" in
    ''|*[!0-9]*) echo "Check the workflow URL above for completion." >&2; exit 1 ;;
esac
gh run watch "$run" --repo "$repo" --exit-status --interval 15
test "$(gh api "repos/$repo/actions/runs/$run" --jq .head_sha)" = "$head"
if [ "$deploy" = true ]; then
    url=$(gh api "repos/$repo/pages" --jq .html_url)
    python3 website/verify_public.py "$url"
else
    echo 'Build verified. Visibility and Pages settings unchanged.'
fi
