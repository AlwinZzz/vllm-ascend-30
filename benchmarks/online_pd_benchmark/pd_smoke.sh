#!/usr/bin/env bash
set -e

root=$(cd "$(dirname "$0")" && pwd)
outputs=$(cd "$root/../.." && pwd)/outputs/online_pd_benchmark

# Forward base config vars plus any PD_*/P_*/D_*/STORE_*/DIRECT_*/VLLM_ASCEND_* overrides
# so new model families and experiment flags work without editing this script.
collect_forwarded_env() {
    local -n out=$1
    local key
    out=()
    while IFS= read -r key; do
        case "$key" in
            PD_RPC_DIR) continue ;;
            MODEL_PATH|DRAFT_MODEL_PATH|TOKENIZER_PATH|CANN_ENV|NIC_NAME|XDG_CACHE_HOME|\
            MODEL_FAMILY|SERVED_MODEL_NAME|BLOCK|INTERLEAVE|DCP|MAXLEN|MAXBATCH|\
            MAX_NUM_SEQS|KVMEM_BYTES|UTIL|ENABLE_SSD|CUDAGRAPH_SIZES|\
            PD_*|P_*|D_*|STORE_*|DIRECT_*|VLLM_ASCEND_*)
                out+=("$key=${!key}")
                ;;
        esac
    done < <(compgen -e | sort)
}

create_run_dir() {
    local base=$1
    local work
    while :; do
        work="$base/$(date +%Y-%m-%d_%H-%M-%S)"
        if mkdir "$work" 2>/dev/null; then
            printf '%s\n' "$work"
            return 0
        fi
        [[ -d "$work" ]] || return 1
        sleep 1
    done
}

print_log_paths() {
    local work=$1
    printf 'Run directory: %s\n' "$work"
    printf 'Runner log: %s/runner.log\n' "$work"
    for role in prefill decode proxy; do
        printf '%s log: %s/%s/%s.log\n' "$role" "$work" "$role" "$role"
    done
    printf 'client log: %s/request/client.log\n' "$work"
}

if [[ ${1:-} != --inside ]]; then
    : "${ASCEND_RT_VISIBLE_DEVICES:?Submit through qrun-next run --num-cards 8}"
    : "${PD_CONTAINER:?set PD_CONTAINER to the validation container name}"
    : "${MODEL_PATH:?set MODEL_PATH to the target weights}"
    : "${DRAFT_MODEL_PATH:?set DRAFT_MODEL_PATH to the DSpark draft weights}"

    mode=${1:-direct}
    case "$mode" in
        --store)
            mode=store
            outputs="${outputs}_store"
            ;;
        direct)
            ;;
        *)
            echo "usage: $0 [--store]" >&2
            exit 2
            ;;
    esac

    if [[ -n ${MODEL_FAMILY:-} ]]; then
        model_dir="$root/$MODEL_FAMILY"
        if [[ ! -r "$model_dir/start_prefill.sh" || ! -r "$model_dir/start_decode.sh" ]]; then
            echo "unknown model family: $MODEL_FAMILY" >&2
            exit 2
        fi
    fi

    mkdir -p "$outputs"
    work=$(create_run_dir "$outputs")
    for role in prefill decode proxy; do
        mkdir "$work/$role"
        echo "[$(date -Is)] Waiting for $role startup" > "$work/$role/$role.log"
    done
    print_log_paths "$work"

    set -o pipefail
    collect_forwarded_env options

    docker exec "$PD_CONTAINER" env \
        "${options[@]}" \
        "ASCEND_RT_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES" \
        "PD_MODE=$mode" \
        "$root/pd_smoke.sh" --inside "$work" 2>&1 \
        | tee "$work/runner.log" || {
            rc=$?
            for role in prefill decode proxy; do
                echo "[$(date -Is)] Run failed (exit $rc). See $work/runner.log" \
                    >> "$work/$role/$role.log"
            done
            exit "$rc"
        }
    exit
fi

work=${2:?missing run directory}
cd "$work"

collect_forwarded_env overrides
overrides+=("ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:?missing lease}")
overrides+=("PD_MODE=${PD_MODE:-direct}")

if [[ -z ${CANN_ENV:-} ]]; then
    for candidate in \
        /usr/local/Ascend/cann/set_env.sh \
        /usr/local/Ascend/cann-*/set_env.sh
    do
        if [[ -r $candidate ]]; then
            CANN_ENV=$candidate
            break
        fi
    done
fi
source "${CANN_ENV:?Set CANN_ENV to the installed CANN set_env.sh}"
if [[ -r $ASCEND_HOME_PATH/opp/vendors/customize/bin/set_env.bash ]]; then
    source "$ASCEND_HOME_PATH/opp/vendors/customize/bin/set_env.bash"
fi
if [[ -n ${PD_ENV_FILE:-} ]]; then
    source "$PD_ENV_FILE"
fi

export "${overrides[@]}"
model_family=${MODEL_FAMILY:-kimi_k3}
model_dir="$root/$model_family"
if [[ ! -r "$model_dir/start_prefill.sh" || ! -r "$model_dir/start_decode.sh" ]]; then
    echo "unknown model family or missing launcher in: $model_dir" >&2
    exit 2
fi

export TORCH_DEVICE_BACKEND_AUTOLOAD=0
set -o pipefail
IFS=, read -ra cards <<< "$ASCEND_RT_VISIBLE_DEVICES"
[[ ${#cards[@]} = 8 && $(printf '%s\n' "${cards[@]}" | sort -u | wc -l) = 8 ]]

mkdir -p prefill decode proxy
touch prefill/prefill.log decode/decode.log proxy/proxy.log
for card in "${cards[@]}"; do
    [[ $card =~ ^[0-9]+$ && -c /dev/davinci$card ]] || exit 1
done

join_cards() {
    local IFS=,
    echo "$*"
}

pids=()
rpc_dir=
cleanup() {
    local pid
    local deadline=$((SECONDS + 12))
    for pid in "${pids[@]}"; do
        kill -TERM -- "-$pid" 2>/dev/null || :
    done
    while ((SECONDS < deadline)); do
        local alive=0
        for pid in "${pids[@]}"; do
            if kill -0 -- "-$pid" 2>/dev/null; then
                alive=1
            fi
        done
        ((alive)) || break
        sleep 1
    done
    for pid in "${pids[@]}"; do
        kill -KILL -- "-$pid" 2>/dev/null || :
        wait "$pid" 2>/dev/null || :
    done
    if [[ -n $rpc_dir ]]; then
        rm -rf -- "$rpc_dir"
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM INT

rpc_dir=$(mktemp -d /tmp/kimi-rpc.XXXXXXXX)
export PD_RPC_DIR=$rpc_dir

port_in_use() {
    (echo >/dev/tcp/127.0.0.1/$1) 2>/dev/null
}

wait_port_free() {
    local port=$1
    local deadline=$((SECONDS + ${PD_PORT_WAIT_TIMEOUT:-20}))
    while port_in_use "$port"; do
        if ((SECONDS >= deadline)); then
            echo "busy port $port"
            return 1
        fi
        sleep 1
    done
}

for port in 7100 7101 7180 36000 36100; do
    wait_port_free "$port"
done

repo=$(cd "$root/../.." && pwd)
mkdir -p runtime/source/vllm_ascend
native=$(python3 - <<'NATIVE'
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.find_spec("vllm_ascend")
paths = spec.submodule_search_locations if spec else ()
for directory in paths or ():
    if list(Path(directory).glob("vllm_ascend_C*.so")):
        print(directory)
        break
else:
    sys.exit("Missing compiled vllm_ascend package. Check image dependencies and PD_ENV_FILE.")
NATIVE
)

for entry in "$repo"/vllm_ascend/*; do
    case ${entry##*/} in
        _cann_ops_custom|__pycache__) continue ;;
    esac
    ln -s "$entry" runtime/source/vllm_ascend/
done
for entry in \
    "$native"/*.so \
    "$native"/_build_info.py \
    "$native"/_cann_ops_custom
do
    if [[ -e $entry && ! -e runtime/source/vllm_ascend/${entry##*/} ]]; then
        ln -s "$entry" runtime/source/vllm_ascend/
    fi
done
export PYTHONPATH="$PWD/runtime/source${PYTHONPATH:+:$PYTHONPATH}"

git -c safe.directory="$repo" -C "$repo" rev-parse HEAD > runtime/source.sha
python3 - "$repo" > runtime/import.log <<'PY'
from pathlib import Path
import sys

import vllm_ascend

src = Path(vllm_ascend.__file__).resolve()
print(src)
assert src == Path(sys.argv[1]).resolve() / "vllm_ascend/__init__.py"
PY

if [[ ${PD_MODE:-direct} == store ]]; then
    mkdir -p store
    master=$(python3 -c \
        'import sysconfig; print(sysconfig.get_path("platlib") + "/mooncake/mooncake_master")')
    wait_port_free 50088
    setsid "$master" \
        --port 50088 \
        --eviction_high_watermark_ratio 0.9 \
        --eviction_ratio 0.2 \
        --default_kv_lease_ttl 60000 \
        --client_ttl=120 \
        --enable_offload=true \
        --offload_on_evict=true \
        --allocation_strategy=local_first \
        > store/master.log 2>&1 &
    pids+=($!)
    until port_in_use 50088; do
        kill -0 "${pids[0]}" || exit 1
        sleep 1
    done
fi

ASCEND_RT_VISIBLE_DEVICES=$(join_cards "${cards[@]:0:4}") \
    setsid bash "$model_dir/start_prefill.sh" \
    >> prefill/prefill.log 2>&1 &
pids+=($!)
ASCEND_RT_VISIBLE_DEVICES=$(join_cards "${cards[@]:4:4}") \
    setsid bash "$model_dir/start_decode.sh" \
    >> decode/decode.log 2>&1 &
pids+=($!)

ready() {
    local port=$1
    local endpoint=$2
    local pid
    local deadline=$((SECONDS + ${PD_READY_TIMEOUT:-600}))
    until curl -fsS --max-time 3 \
        "http://127.0.0.1:$port/$endpoint" >/dev/null 2>&1
    do
        for pid in "${pids[@]}"; do
            if ! kill -0 "$pid" 2>/dev/null; then
                echo "Service process $pid exited while waiting for port $port" >&2
                tail -n 6 \
                    prefill/prefill.log \
                    decode/decode.log \
                    proxy/proxy.log >&2
                return 1
            fi
        done
        if ((SECONDS >= deadline)); then
            echo "Timed out waiting for port $port/$endpoint" >&2
            tail -n 10 \
                prefill/prefill.log \
                decode/decode.log \
                proxy/proxy.log >&2
            return 1
        fi
        sleep 2
    done
}

ready 7100 health
ready 7101 health
setsid bash "$root/start_proxy.sh" >> proxy/proxy.log 2>&1 &
pids+=($!)
ready 7180 openapi.json

mkdir -p request
(
    cd request
    bash "${PD_CLIENT_SCRIPT:-$root/send_request.sh}"
) > request/client.log 2>&1
