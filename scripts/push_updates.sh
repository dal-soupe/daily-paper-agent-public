#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "Error: $repo_root is not a git repository." >&2
  exit 1
fi

if ! git remote get-url origin >/dev/null 2>&1; then
  echo "Error: git remote 'origin' is not configured." >&2
  exit 1
fi

branch="$(git rev-parse --abbrev-ref HEAD)"
if [[ -z "$branch" || "$branch" == "HEAD" ]]; then
  echo "Error: could not determine the current branch." >&2
  exit 1
fi

commit_message="${*:-chore: update daily paper digest}"

git add \
  .github/workflows/daily_digest.yml \
  README.md \
  requirements.txt \
  paper_agent \
  research_updates

if git diff --cached --quiet; then
  echo "No changes to commit."
  exit 0
fi

git commit -m "$commit_message"
git push origin "$branch"

echo "Pushed updates to origin/$branch"

