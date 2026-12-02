#!/usr/bin/env bash
set -e -o pipefail
unset https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ftp_proxy FTP_PROXY

source "$(cd "$(dirname "$0")/.." && pwd)/common_env.sh"

export HCCL_BUFFSIZE=800
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
unset LD_PRELOAD
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_HOST_IP=${local_ip}
export VLLM_RPC_BASE_PATH="${PD_RPC_DIR:?use pd_smoke.sh}/prefill"
mkdir -p "$VLLM_RPC_BASE_PATH"

PORT=7100
KV_PORT=30000
SPECULATIVE_CONFIG=$(printf '{
  "method": "dspark",
  "model": "%s",
  "num_speculative_tokens": 3,
  "draft_tensor_parallel_size": 4,
  "enforce_eager": true,
  "draft_sample_method": "greedy",
  "rejection_sample_method": "synthetic",
  "synthetic_acceptance_length": 3.4
}' "$DRAFT_MODEL_PATH")

echo "[P] port=$PORT kv_port=$KV_PORT"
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
    --cp-kv-cache-interleave-size "${INTERLEAVE:-1664}" \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name "${SERVED_MODEL_NAME:-kimi-k3}" \
    --max-model-len 8192 \
    --max-num-batched-tokens 512 \
    --max-num-seqs 4 \
    --enable-log-requests \
    --enable-logging-iteration-details \
    --trust-remote-code \
    --gpu-memory-utilization 0.91 \
    --enforce-eager \
    --mm-encoder-tp-mode data \
    --mm-processor-cache-gb 0 \
    --limit-mm-per-prompt '{
      "vision_chunk": 2
    }' \
    --enable-prefix-caching \
    --additional-config '{
      "enable_flashcomm1": true,
      "multistream_overlap_shared_expert": false,
      "enable_fused_mc2": 2,
      "enable_shared_expert_dp": false,
      "mla_cache_mode": "C8"
    }' \
    --speculative-config "$SPECULATIVE_CONFIG" \
    --kv-transfer-config '{
      "kv_connector": "MooncakeConnectorV2",
      "kv_role": "kv_producer",
      "kv_port": "'"$KV_PORT"'",
      "kv_connector_extra_config": {
        "prefill": {
          "dp_size": 1,
          "tp_size": 4,
          "pp_size": 1
        },
        "decode": {
          "dp_size": 1,
          "tp_size": 4,
          "pp_size": 1
        }
      }
    }'
