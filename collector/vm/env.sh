# Sourced by the collector VM's scripts (collector/vm/*.sh). No secrets here: the deploy key lives only on the VM.
export COLLECT_REMOTE="git@github.com:earakely-scale/agentenv-tsunamisim-plugin.git"
export COLLECT_BRANCH="collect"
export COLLECT_GIT_NAME="TsunamiSimEnv collector (VM)"
export COLLECT_GIT_EMAIL="collector@tsunamisim.invalid"
export GIT_SSH_COMMAND="ssh -i /opt/tsunamisim/deploy_key -o IdentitiesOnly=yes -o UserKnownHostsFile=/opt/tsunamisim/known_hosts -o StrictHostKeyChecking=yes"
TSU_CODE=/opt/tsunamisim/code

# Bring the collector code up to date with main (sparse: collector/ only). A failed fetch keeps the old code.
tsu_update_code() {
  git -C "$TSU_CODE" fetch --quiet --depth 1 origin main && git -C "$TSU_CODE" reset --quiet --hard FETCH_HEAD || true
}
