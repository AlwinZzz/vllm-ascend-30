#!/usr/bin/env bash
set -euo pipefail

model=${SERVED_MODEL_NAME:-kimi-k3}

write_request() {
    local name=$1
    local token=$2
    local length=$3
    python3 - "$name" "$token" "$length" "$model" <<'PY'
import json
import sys

name = sys.argv[1]
token = int(sys.argv[2])
length = int(sys.argv[3])
model = sys.argv[4]
with open(f"{name}-request.json", "w") as file:
    json.dump(
        {
            "model": model,
            "prompt": [token] * length,
            "max_tokens": 8,
            "temperature": 0,
        },
        file,
    )
PY
}

call_request() {
    local name=$1
    local expected=$2
    local start
    local end
    start=$(date +%s)
    curl -sS --fail-with-body --max-time 1200 \
        -H 'Content-Type: application/json' \
        --data-binary @"$name-request.json" \
        http://127.0.0.1:7180/v1/completions \
        > "$name-response.json"
    end=$(date +%s)
    python3 - \
        "$name-response.json" \
        "$name" \
        "$start" \
        "$end" \
        "$expected" <<'PY'
import json
import sys

response = json.load(open(sys.argv[1]))
usage = response["usage"]
assert usage["prompt_tokens"] == int(sys.argv[5]), usage
assert usage["completion_tokens"] > 0, usage
print(
    json.dumps(
        {
            "name": sys.argv[2],
            "id": response["id"],
            "usage": usage,
            "elapsed_seconds": int(sys.argv[4]) - int(sys.argv[3]),
        },
        sort_keys=True,
    )
)
PY
}

external_hits() {
    curl -fsS --max-time 5 http://127.0.0.1:7100/metrics |
        awk -v allow_missing="${1:-0}" '
            /^vllm:external_prefix_cache_hits_total(\{| )/ {
                sum += $NF
                found = 1
            }
            END {
                if (!found && !allow_missing) exit 1
                printf "%.0f\n", sum
            }
        '
}

warm_request() {
    local name=$1
    local token=$2
    local length=$3
    local before
    local after
    before=$(external_hits 1)
    write_request "$name" "$token" "$length"
    call_request "$name" "$length"
    for attempt in {1..15}; do
        after=$(external_hits 1)
        if ((after > before)); then
            echo "$name external prefix hit tokens: $((after - before))"
            return 0
        fi
        sleep 1
    done
    echo "$name: producer external prefix hit counter did not increase" >&2
    return 1
}

reset_local() {
    local output=$1
    for attempt in {1..20}; do
        if curl -fsS --max-time 30 \
            -X POST \
            'http://127.0.0.1:7100/reset_prefix_cache?reset_external=false' \
            > "$output" 2>/dev/null &&
            python3 -c \
                'import json,sys; sys.exit(json.load(open(sys.argv[1])).get("success") is not True)' \
                "$output"
        then
            return 0
        fi
        sleep 2
    done
    return 1
}

if [[ ${PD_TEST_CASE:-} == 128k_1k ]]; then
    if [[ ${PD_MODE:-direct} != store ]]; then
        echo "PD_TEST_CASE=128k_1k requires PD_MODE=store" >&2
        exit 2
    fi
    python3 - "$model" <<'REQ'
import json
import sys

with open("128k-request.json", "w") as file:
    json.dump(
        {
            "model": sys.argv[1],
            "prompt": [42] * 131072,
            "max_tokens": 1024,
            "min_tokens": 1024,
            "ignore_eos": True,
            "temperature": 0,
        },
        file,
    )
REQ
    curl -sS --fail-with-body --max-time 1000 \
        -w '%{http_code} %{time_total}\n' \
        -H 'Content-Type: application/json' \
        --data-binary @128k-request.json \
        http://127.0.0.1:7180/v1/completions \
        -o 128k-response.json \
        > http-result.log
    python3 - <<'PY'
import json

response = json.load(open("128k-response.json"))
print(response["id"], response["usage"])
assert (
    response["usage"]["prompt_tokens"],
    response["usage"]["completion_tokens"],
) == (131072, 1024)
PY
    exit
fi

if [[ ${PD_MODE:-direct} == store ]]; then
    length=${STORE_REQUEST_TOKENS:-65536}

    reset_local reset_preflight.json
    write_request cold_a 42 "$length"
    call_request cold_a "$length"

    reset_local reset_after_cold_a.json
    warm_request warm_a 42 "$length"

    write_request cold_b 43 "$length"
    call_request cold_b "$length"

    write_request cold_c 44 "$length"
    call_request cold_c "$length"

    reset_local reset_before_warm_b.json
    warm_request warm_b 43 "$length"
    exit
fi

length=${DIRECT_REQUEST_TOKENS:-512}
write_request direct 42 "$length"
call_request direct "$length"
