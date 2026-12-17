#!/usr/bin/env bash
# Check out the data branch (default "collect") into DIR as a shallow, blob-less, sparse clone that contains only
# .gitattributes, collect/state/ and today's/yesterday's index and run logs. New data files are written next to it
# and committed by commit.sh; nothing old is ever downloaded. Creates the orphan branch locally if it does not exist
# yet (commit.sh then pushes it).
#
# usage: checkout_store.sh DIR
# env:   COLLECT_REMOTE (default https://x-access-token:$GITHUB_TOKEN@github.com/$GITHUB_REPOSITORY.git)
#        COLLECT_BRANCH (default collect)
#        COLLECT_GIT_NAME / COLLECT_GIT_EMAIL (committer; default github-actions[bot])
set -euo pipefail
gname=${COLLECT_GIT_NAME:-"github-actions[bot]"}
gmail=${COLLECT_GIT_EMAIL:-"41898282+github-actions[bot]@users.noreply.github.com"}
dir=${1:?usage: checkout_store.sh DIR}
branch=${COLLECT_BRANCH:-collect}
remote=${COLLECT_REMOTE:-"https://x-access-token:${GITHUB_TOKEN:?}@github.com/${GITHUB_REPOSITORY:?}.git"}
today=$(date -u +%Y-%m-%d)
yday=$(date -u -d yesterday +%Y-%m-%d 2>/dev/null || date -u -v-1d +%Y-%m-%d)

if git ls-remote --exit-code --heads "$remote" "$branch" >/dev/null 2>&1; then
  git clone --quiet --depth 1 --filter=blob:none --no-checkout --single-branch --branch "$branch" "$remote" "$dir"
  cd "$dir"
  git sparse-checkout set --no-cone '/.gitattributes' '/README.md' '/collect/state/' \
    "/collect/index/${today}.jsonl" "/collect/index/${yday}.jsonl" \
    "/collect/runs/${today}.jsonl" "/collect/runs/${yday}.jsonl"
  git checkout --quiet "$branch"
else
  echo "branch $branch not found on remote: starting it as an orphan branch" >&2
  mkdir -p "$dir"
  cd "$dir"
  git init --quiet -b "$branch"
  git remote add origin "$remote"
  printf 'collect/index/*.jsonl merge=union\ncollect/runs/*.jsonl merge=union\n' > .gitattributes
  cat > README.md <<'EOF'
# collect: forward-collected tsunami warning products and sensor feeds

Written by `.github/workflows/collect.yml` on the default branch. Layout, sources and licences:
see `docs/collector.md` on the default branch. Do not commit here by hand.
EOF
  git add .gitattributes README.md
  git -c user.name="$gname" -c user.email="$gmail" \
    commit --quiet -m "collect: start the data branch"
fi
git config user.name "$gname"
git config user.email "$gmail"
git config pull.rebase true
