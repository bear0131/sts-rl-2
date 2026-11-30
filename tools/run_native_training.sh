#!/usr/bin/env bash
# One process per rank. The sampler exits before the optimizer loads its Python runtime.
set -euo pipefail
if (( $# != 6 && $# != 8 )); then
    echo "usage: bash run_native_training.sh checkpoint-N.pt current.stsbat live.cubin room.cubin rank-output rounds [cluster.json run-id]" >&2
    exit 2
fi
checkpoint=$(realpath -e -- "$1")
boundary=$(realpath -e -- "$2")
live=$(realpath -e -- "$3")
room=$(realpath -e -- "$4")
mkdir -p -- "$5"
output=$(realpath -e -- "$5")
if [[ ! ${checkpoint##*/} =~ ^checkpoint-([0-9]+)\.pt$ ]]; then
    echo "expected a numbered input checkpoint" >&2
    exit 2
fi
number=$((10#${BASH_REMATCH[1]}))
if [[ ! $6 =~ ^[1-9][0-9]*$ ]]; then
    echo "rounds must be a positive integer" >&2
    exit 2
fi
last=$((number + 10#$6))
steps=${STS_ROLLOUT_STEPS:-768}
sampler=${STS_NATIVE_SAMPLER:-sts-branch-packet}
python=${STS_OPTIMIZER_PYTHON:-python}
sampler_flags_raw=${STS_SAMPLER_FLAGS:-}
sampler_flags=()
if [[ -n "$sampler_flags_raw" ]]; then
    read -r -a sampler_flags <<< "$sampler_flags_raw"
fi
exec 9>"$output/.native-rank.lock"
flock -n 9 || { echo "rank output already in use" >&2; exit 1; }
module_digest=$(sha256sum -- "$live" "$room" | cut -d' ' -f1)
cluster=()
if (( $# == 8 )); then cluster=(--cluster "$7" --run-id "$8"); fi
while (( number < last )); do
    next=$((number + 1))
    dest="$output/native-round-$next"
    checkpoint_name="checkpoint-$next.pt"
    report_name="round-$next.json"
    for name in "$report_name" "$checkpoint_name"; do
        if [[ -e "$output/$name" || -L "$output/$name" ]]; then
            [[ -L "$output/$name" && $(readlink -- "$output/$name") == "native-round-$next/$name" ]] ||
                { echo "rank output already contains $name" >&2; exit 1; }
        fi
    done
    stage="$output/.native-pending-$next"
    published=()
    if [[ -d "$dest" ]]; then stage="$dest"; published=(--published); fi
    source_digest=$(sha256sum -- "$checkpoint" "$boundary" | cut -d' ' -f1)
    if [[ -n "$sampler_flags_raw" ]]; then
        receipt=$(printf '%s\n' "$source_digest" "$module_digest" "$steps" "$sampler_flags_raw")
    else
        receipt=$(printf '%s\n' "$source_digest" "$module_digest" "$steps")
    fi
    if [[ ! -d "$stage" ]]; then
        fresh=$(mktemp -d -- "$output/.init-$next.XXXXXXXX")
        printf '%s\n' "$receipt" > "$fresh/source.sha256"
        date +%s%N > "$fresh/start-ns"
        mv -T -- "$fresh" "$stage"
    fi
    [[ $(cat -- "$stage/source.sha256") == "$receipt" ]] ||
        { echo "existing round was produced from different inputs" >&2; exit 1; }
    if [[ ! -d "$stage/rollout" ]]; then
        [[ "$stage" != "$dest" ]] || { echo "published boundary is missing" >&2; exit 1; }
        scratch=$(mktemp -d -- "$stage/.sample.XXXXXXXX")
        "$sampler" "$checkpoint" "$boundary" "$live" "$room" --steps "$steps" "${sampler_flags[@]}" --trajectory "$scratch/rollout"
        mv -T -- "$scratch/rollout" "$stage/rollout"
        rmdir -- "$scratch"
    fi
    "$python" -m sts2.learning.native_update "$stage/rollout" "$checkpoint" "$stage/$checkpoint_name" \
        --resume-round "$next" --iteration-start-ns "$(cat -- "$stage/start-ns")" "${cluster[@]}" "${published[@]}"
    if [[ "$stage" != "$dest" ]]; then
        mv -T -- "$stage" "$dest"
        if [[ ${STS_KEEP_TRAJECTORY:-0} != 1 ]]; then
            rm -- "$dest/rollout/observations.bin" "$dest/rollout/targets.bin" "$dest/rollout/tail-starts.bin"
        fi
    fi
    for name in "$checkpoint_name" "$report_name"; do
        [[ -s "$dest/$name" ]] || { echo "incomplete round $next" >&2; exit 1; }
        if [[ ! -L "$output/$name" ]]; then ln -s -- "native-round-$next/$name" "$output/$name"; fi
    done
    checkpoint="$dest/$checkpoint_name"
    boundary="$dest/rollout/next-state.stsbat"
    number=$next
done
