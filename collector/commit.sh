#!/usr/bin/env bash
# Commit whatever the collector wrote in DIR and push it to the data branch, rebasing on top of concurrent pushes
# (the fast and DART jobs both append to the day's index; .gitattributes makes those files merge=union).
# Only new/modified paths are added (never deletions), so the sparse checkout is safe.
#
# usage: commit.sh DIR MESSAGE
set -uo pipefail
dir=${1:?usage: commit.sh DIR MESSAGE}
msg=${2:-collect}
branch=${COLLECT_BRANCH:-collect}
cd "$dir" || exit 1

# list new + modified files (porcelain v1, NUL separated); skip deletions and the collector's temp files
paths=()
while IFS= read -r -d '' e; do
  st=${e:0:2}
  p=${e:3}
  [[ $st == *D* || -z $p || $p == *.tmp ]] && continue
  paths+=("$p")
done < <(git status --porcelain=v1 -z --untracked-files=all)
if [ ${#paths[@]} -eq 0 ]; then
  echo "commit.sh: nothing to commit"
  exit 0
fi
git add --sparse -- "${paths[@]}" || exit 1
git commit --quiet -m "$msg" -m "files: ${#paths[@]}" || { echo "commit.sh: commit failed"; exit 1; }

err=$(mktemp)
for attempt in 1 2 3 4 5 6; do
  if git push --quiet origin "HEAD:refs/heads/$branch" 2>"$err"; then
    echo "commit.sh: pushed (${#paths[@]} files, attempt $attempt)"
    exit 0
  fi
  echo "commit.sh: push rejected (attempt $attempt): $(tail -c 300 "$err")"
  sleep $(( attempt * 3 + RANDOM % 5 ))
  if ! git pull --quiet --rebase origin "$branch"; then
    echo "commit.sh: rebase failed; aborting this push (data stays in the runner, state not advanced remotely)"
    git rebase --abort 2>/dev/null
    exit 1
  fi
done
echo "commit.sh: giving up after 6 attempts"
exit 1
