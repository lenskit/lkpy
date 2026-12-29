#!/bin/zsh

. "$(dirname "$0")/../lib/init.sh" || exit 2

msg -step "cleaning up CI environment"

if [[ -z $CI ]]; then
    msg "not in CI, skipping environment cleanup"
fi

run-cmd uv cache prune --ci --force
