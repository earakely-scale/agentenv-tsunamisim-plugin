#!/usr/bin/env bash
# One fast collection cycle on the collector VM (tsunamisim-fast.timer, every 10 min): update the code, check out the
# collect branch fresh (shallow, sparse), collect, commit and push. The same steps as the fast job in
# .github/workflows/collect.yml.
set -uo pipefail
source /opt/tsunamisim/code/collector/vm/env.sh
tsu_update_code
work=$(mktemp -d /var/tmp/collect-fast.XXXXXX)
trap 'rm -rf "$work"' EXIT
bash "$TSU_CODE/collector/checkout_store.sh" "$work/store" || exit 1
cd "$TSU_CODE" || exit 1
python3 -m collector fast --out "$work/store"
rc=$?
bash "$TSU_CODE/collector/commit.sh" "$work/store" "collect: fast $(date -u +%Y-%m-%dT%H:%MZ) (vm)" || rc=1
exit $rc
