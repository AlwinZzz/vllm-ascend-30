#!/usr/bin/env bash
set -euo pipefail

model=${SERVED_MODEL_NAME:-kimi-k3}

write_request() {
    local name=$1
    local token=$2
    local length=$3
    local max_tokens=${4:-8}
    local exact_output=${5:-0}
    python3 - "$name" "$token" "$length" "$model" "$max_tokens" "$exact_output" <<'PY'
import json
import sys

name, token, length, model, max_tokens, exact = (
    sys.argv[1],
    int(sys.argv[2]),
    int(sys.argv[3]),
    sys.argv[4],
    int(sys.argv[5]),
    int(sys.argv[6]),
)
payload = {
    "model": model,
    "prompt": [token] * length,
    "max_tokens": max_tokens,
    "temperature": 0,
}
if exact:
    payload["min_tokens"] = max_tokens
    payload["ignore_eos"] = True
with open(f"{name}-request.json", "w") as file:
    json.dump(payload, file)
PY
}

call_request() {
    local name=$1
    local expected_prompt=$2
    local expected_completion=${3:-0}
    local start end
    start=$(date +%s)
    curl -sS --fail-with-body --max-time 1200 \
        -H 'Content-Type: application/json' \
        --data-binary @"$name-request.json" \
        http://127.0.0.1:7180/v1/completions \
        > "$name-response.json"
    end=$(date +%s)
    python3 - "$name-response.json" "$name" "$start" "$end" "$expected_prompt" "$expected_completion" <<'PY'
import json
import sys

response = json.load(open(sys.argv[1]))
usage = response["usage"]
expected_prompt = int(sys.argv[5])
expected_completion = int(sys.argv[6])
assert usage["prompt_tokens"] == expected_prompt, usage
if expected_completion > 0:
    assert usage["completion_tokens"] == expected_completion, usage
else:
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
        awk '
            /^vllm:external_prefix_cache_hits_total(\{| )/ { sum += $NF }
            END { printf "%.0f\n", sum }
        '
}

warm_request() {
    local name=$1
    local token=$2
    local length=$3
    local before after
    before=$(external_hits)
    write_request "$name" "$token" "$length"
    call_request "$name" "$length"
    for _ in {1..15}; do
        after=$(external_hits)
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
    for _ in {1..20}; do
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
    write_request 128k 42 131072 1024 1
    call_request 128k 131072 1024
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
