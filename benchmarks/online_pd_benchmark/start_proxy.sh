#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
exec python3 \
    "$root/../../examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py" \
    --host "${PD_PROXY_HOST:-127.0.0.1}" \
    --port 7180 \
    --prefiller-hosts 127.0.0.1 \
    --prefiller-ports 7100 \
    --decoder-hosts 127.0.0.1 \
    --decoder-ports 7101 \
    "$@"
