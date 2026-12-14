#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
repo=$(gh repo view --json nameWithOwner --jq .nameWithOwner)
visibility=$(gh api "repos/$repo" --jq .visibility)
if [ "$visibility" != public ]; then
    echo "仓库仍为 ${visibility}，已跳过 Pages。此脚本不会更改仓库可见性。" >&2
    exit 1
fi
if [ "$(gh api "repos/$repo" --jq .has_pages)" = false ]; then
    gh api --method POST "repos/$repo/pages" -f build_type=workflow --silent
elif [ "$(gh api "repos/$repo/pages" --jq .build_type)" != workflow ]; then
    echo "现有 Pages 使用其他发布方式。请先在 Settings → Pages 确认切换为 GitHub Actions。" >&2
    exit 1
fi
gh workflow run pages.yml --repo "$repo" --ref main
echo "在 https://github.com/$repo/actions/workflows/pages.yml 查看部署状态和网址。"
