#!/usr/bin/env bash
# Fetch the unmodified upstream files used by the bundled adapters.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repository=manyuan97/spar
target="$here/SPAR"
revision=16005301b03ff91a1565e8fd01fda32e3dff1c126a66ac4e77406c1cf0719801
files=(
    LICENSE NOTICE
    spar/__init__.py
    spar/inference/{__init__,edge_engine,suffix_spec}.py
    spar/edge_5090d/{__init__,compaction,fast_action_engine}.py
    spar/rl_engine/{__init__,envs/__init__}.py
    spar/rl_engine/envs/libero/{__init__.py,controller.py,env.py,environment_prompt.md}
    spar/rl_engine/sim/{__init__,env,process,schemas}.py
    spar/rl_engine/utils/{__init__,system_utils}.py
)

if [[ -d "$target" ]]; then
    if [[ $(cat "$target/.revision" 2>/dev/null) != "$revision" ]]; then
        echo "Expected $repository revision $revision. Move $target aside before installing." >&2
        exit 1
    fi
    for file in "${files[@]}"; do
        if [[ ! -f "$target/$file" ]]; then
            echo "Missing $target/$file. Move $target aside and rerun setup.sh." >&2
            exit 1
        fi
    done
    exit 0
fi

# Only expose a complete source tree, even if the download fails.
stage=$(mktemp -d "$here/.source.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
prefix="${repository##*/}-$revision"
curl -fsSL --retry 3 "https://github.com/$repository/archive/$revision.tar.gz" |
    tar -xz --strip-components=1 -C "$stage" "${files[@]/#/$prefix/}"
printf '%s\n' "$revision" > "$stage/.revision"
mv -T "$stage" "$target"
