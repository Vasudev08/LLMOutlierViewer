#!/usr/bin/env bash
# Merge the latest origin/main into the current personal branch, keeping this branch's README.md.
set -euo pipefail

branch=$(git rev-parse --abbrev-ref HEAD)
if [[ "$branch" == "main" ]]; then
  echo "You are on main. Switch to your personal branch first." >&2
  exit 1
fi
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "You have uncommitted changes. Commit or stash them first." >&2
  exit 1
fi

git fetch origin
if git merge-base --is-ancestor origin/main HEAD; then
  echo "Already up to date with origin/main."
  exit 0
fi

# Merge without committing so README.md can be pinned to this branch's version.
git merge --no-ff --no-commit origin/main >/dev/null 2>&1 || true
git checkout HEAD -- README.md 2>/dev/null || true

conflicts=$(git diff --name-only --diff-filter=U)
if [[ -n "$conflicts" ]]; then
  echo "Merge conflicts to resolve by hand:" >&2
  echo "$conflicts" | sed 's/^/  /' >&2
  echo "Fix them, then: git add <files> && git commit --no-edit" >&2
  exit 1
fi

git commit --no-edit
echo "Merged origin/main into $branch (README.md kept)."
