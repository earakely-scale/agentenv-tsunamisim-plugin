#!/usr/bin/env bash
# One DART polling chunk on the collector VM (tsunamisim-dart.service, restarted by systemd after each chunk): polls
# every NDBC realtime2 DART file every 2 min until 1 min before the next 6-hour UTC boundary, committing every 15 min,
# then exits. Each chunk starts from a fresh sparse checkout, so the VM's disk never fills.
set -uo pipefail
source /opt/tsunamisim/code/collector/vm/env.sh
tsu_update_code
work=$(mktemp -d /var/tmp/collect-dart.XXXXXX)
trap 'rm -rf "$work"' EXIT
bash "$TSU_CODE/collector/checkout_store.sh" "$work/store" || exit 1
cd "$TSU_CODE" || exit 1
export GITHUB_RUN_ID="vm-$(date -u +%Y%m%dT%H%MZ)"
python3 -m collector dart --out "$work/store" --duration 6h --interval 2m --commit-every 15m \
  --stop-before-boundary 6h --boundary-margin 1m \
  --commit-cmd "bash $TSU_CODE/collector/commit.sh '$work/store' 'collect: dart (vm)'"
rc=$?
bash "$TSU_CODE/collector/commit.sh" "$work/store" "collect: dart final (vm)" || rc=1
exit $rc
