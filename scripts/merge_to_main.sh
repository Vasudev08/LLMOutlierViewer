#!/usr/bin/env bash
# Open a pull request that merges the current personal branch into main,
# without this branch's README.md.
set -euo pipefail

branch=$(git rev-parse --abbrev-ref HEAD)
if [[ "$branch" == "main" || "$branch" == pr/* ]]; then
  echo "Run this from your personal branch." >&2
  exit 1
fi

here=$(dirname "$0")
"$here/sync_main.sh"

echo "Running checks..."
uv run ruff check .
uv run ruff format --check .
uv run pytest -q

pr_branch="pr/${branch//\//-}-$(date +%Y%m%d-%H%M)"
git switch -c "$pr_branch"
git checkout origin/main -- README.md
if ! git diff --cached --quiet; then
  git commit -m "Keep main README for merge of $branch"
fi
git push -u origin "$pr_branch"

title="Merge $branch into main ($(date +%Y-%m-%d))"
if command -v gh >/dev/null 2>&1; then
  gh pr create --base main --head "$pr_branch" --title "$title" --fill-verbose || true
else
  remote=$(git remote get-url origin | sed -E 's#^git@[^:]+:#https://github.com/#; s#\.git$##')
  echo "Open the PR at: $remote/compare/main...$pr_branch?expand=1"
fi

git switch "$branch"
echo "Back on $branch. After the PR is merged: git push origin --delete $pr_branch"
