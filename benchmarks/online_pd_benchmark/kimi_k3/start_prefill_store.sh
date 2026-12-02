#!/usr/bin/env bash
set -e -o pipefail
unset https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ftp_proxy FTP_PROXY

source "$(cd "$(dirname "$0")/.." && pwd)/common_env.sh"

export HCCL_BUFFSIZE="${P_HCCL_BUFFSIZE:-200}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
unset LD_PRELOAD
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_HOST_IP=${local_ip}
export VLLM_RPC_BASE_PATH="${PD_RPC_DIR:?use pd_smoke.sh}/prefill"
mkdir -p "$VLLM_RPC_BASE_PATH"

PORT=7100
KV_PORT=36000
SPECULATIVE_CONFIG=$(printf '{
  "method": "dspark",
  "model": "%s",
  "num_speculative_tokens": 3,
  "draft_tensor_parallel_size": 4,
  "enforce_eager": false,
  "draft_sample_method": "greedy",
  "rejection_sample_method": "synthetic",
  "synthetic_acceptance_length": 3.4
}' "$DRAFT_MODEL_PATH")

export PYTHONHASHSEED=0
export VLLM_USE_FASTOKENS=1
export FASTOKENS_SEGMENT_CACHE=128
export MC_NUM_TCP_IO_THREADS=8
export MC_STORE_RPC_CLIENT_IO_THREADS=8

export MOONCAKE_GLOBAL_SEGMENT_SIZE="${STORE_SEGMENT_SIZE:-70GB}"
export MOONCAKE_CONFIG_PATH="$PWD/store/prefill.json"
mkdir -p "$PWD/store/offload"
cat > "$MOONCAKE_CONFIG_PATH" <<JSON
{
  "local_hostname": "$local_ip",
  "metadata_server": "P2PHANDSHAKE",
  "protocol": "ascend",
  "device_name": "",
  "master_server_address": "$local_ip:50088",
  "global_segment_size": "$MOONCAKE_GLOBAL_SEGMENT_SIZE",
  "preferred_segment": true,
  "prefer_alloc_in_same_node": true,
  "enable_ssd_offload": true,
  "ssd_offload_path": "$PWD/store/offload",
  "tenant_id": "default"
}
JSON

export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=$((24 * 1024 ** 3))
export MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=$MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES
export MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru
export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=$((1024 ** 3))
echo "[P] port=$PORT kv_port=$KV_PORT"

export VLLM_SERVER_DEV_MODE=1
exec vllm serve "$MODEL_PATH" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --block-size "${BLOCK:-1664}" \
    --enable-auto-tool-choice \
    --reasoning-parser kimi_k3 \
    --tool-call-parser kimi_k3 \
    --tokenizer "${TOKENIZER_PATH:-$MODEL_PATH}" \
    --tokenizer-mode kimi_k3 \
    --data-parallel-size 1 \
    --pipeline-parallel-size 1 \
    --tensor-parallel-size 4 \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name "${SERVED_MODEL_NAME:-kimi-k3}" \
    --max-model-len "${MAXLEN:-820256}" \
    --max-num-batched-tokens "${P_MAXBATCH:-${MAXBATCH:-13312}}" \
    --max-num-seqs "${P_MAX_NUM_SEQS:-${MAX_NUM_SEQS:-16}}" \
    --renderer-num-workers 2 \
    --compilation-config '{
      "cudagraph_mode": "NONE"
    }' \
    --trust-remote-code \
    --gpu-memory-utilization "${P_UTIL:-${UTIL:-0.94}}" \
    --kv-cache-memory-bytes "${KVMEM_BYTES:-8589934592}" \
    --mm-encoder-tp-mode data \
    --mm-processor-cache-gb 0 \
    --enable-prefix-caching \
    --enable-log-requests \
    --speculative-config "$SPECULATIVE_CONFIG" \
    --additional-config '{
      "enable_flashcomm1": true,
      "multistream_overlap_shared_expert": true,
      "enable_shared_expert_dp": false,
      "mla_cache_mode": "C8",
      "enable_mega_kda_replayssm": true,
      "enable_fused_mc2": 2,
      "ascend_compilation_config": {
        "enable_npugraph_ex": true
      }
    }' \
    --kv-transfer-config '{
      "kv_connector": "MultiConnector",
      "kv_role": "kv_producer",
      "kv_load_failure_policy": "fail",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "kv_port": "'"$KV_PORT"'",
            "kv_connector_extra_config": {
              "prefill": {"dp_size": 1, "tp_size": 4, "pp_size": 1},
              "decode": {"dp_size": 1, "tp_size": 4, "pp_size": 1}
            }
          },
          {
            "kv_connector": "AscendStoreConnector",
            "kv_role": "kv_producer",
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
              "lookup_rpc_port": "0",
              "backend": "mooncake",
              "cache_salt": "'"${PD_STORE_SALT:-k3-c8-h48-112e-tp4-pdcp2-ddcp4-v1}"'",
              "consumer_is_to_load": false,
              "load_async": true
            }
          }
        ]
      }
    }' \
    --decode-context-parallel-size "${P_DCP:-2}" \
    --cp-kv-cache-interleave-size "${INTERLEAVE:-1664}"
