#!/bin/bash
# EC2 user data for the collector VM (Ubuntu 24.04, arm64). No secrets: the deploy key is generated here and only its
# public half leaves the machine (printed to the console and read over SSM, then added to the repository as a deploy
# key with write access). Collection starts once GitHub accepts the key.
set -euxo pipefail
REPO=earakely-scale/agentenv-tsunamisim-plugin
H=/opt/tsunamisim

fallocate -l 1G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
echo '/swapfile none swap sw 0 0' >> /etc/fstab
apt-get update -y
apt-get install -y git python3 ca-certificates curl

useradd --system --create-home --home-dir "$H" --shell /usr/sbin/nologin collector || true
chmod 700 "$H"
sudo -u collector ssh-keygen -q -t ed25519 -N "" -C "tsunamisim-collector-vm" -f "$H/deploy_key"
# GitHub's SSH host keys, fetched over HTTPS so they are authenticated
curl -fsS https://api.github.com/meta | python3 -c 'import json,sys; [print("github.com", k) for k in json.load(sys.stdin)["ssh_keys"]]' > "$H/known_hosts"
chown collector:collector "$H/known_hosts"

sudo -u collector git clone --quiet --depth 1 --filter=blob:none --sparse "https://github.com/$REPO.git" "$H/code"
sudo -u collector git -C "$H/code" sparse-checkout set collector
sudo -u collector git -C "$H/code" remote set-url origin "https://github.com/$REPO.git"
cp "$H/code/collector/vm/systemd/"* /etc/systemd/system/
systemctl daemon-reload

echo "TSUNAMISIM_DEPLOY_KEY $(cat "$H/deploy_key.pub")" > /dev/console

# Wait (up to 2 days) for the deploy key to be added, then start collecting.
for i in $(seq 1 2880); do
  if sudo -u collector env GIT_SSH_COMMAND="ssh -i $H/deploy_key -o IdentitiesOnly=yes -o UserKnownHostsFile=$H/known_hosts -o StrictHostKeyChecking=yes" \
       git ls-remote "git@github.com:$REPO.git" HEAD >/dev/null 2>&1; then
    systemctl enable --now tsunamisim-fast.timer tsunamisim-dart.service
    echo "TSUNAMISIM_COLLECTOR_STARTED" > /dev/console
    exit 0
  fi
  sleep 60
done
echo "TSUNAMISIM_DEPLOY_KEY_NOT_ADDED" > /dev/console
