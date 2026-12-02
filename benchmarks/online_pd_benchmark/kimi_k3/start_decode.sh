#!/usr/bin/env bash
set -e -o pipefail
unset https_proxy HTTPS_PROXY http_proxy HTTP_PROXY ftp_proxy FTP_PROXY

source "$(cd "$(dirname "$0")/.." && pwd)/common_env.sh"

export HCCL_BUFFSIZE=800
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
unset LD_PRELOAD
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_HOST_IP=${local_ip}
export VLLM_RPC_BASE_PATH="${PD_RPC_DIR:?use pd_smoke.sh}/decode"
mkdir -p "$VLLM_RPC_BASE_PATH"

PORT=7101
KV_PORT=30100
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

echo "[D] port=$PORT kv_port=$KV_PORT"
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
    --decode-context-parallel-size "${DCP:-4}" \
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
    --mm-encoder-tp-mode data \
    --mm-processor-cache-gb 0 \
    --compilation-config '{
      "cudagraph_mode": "FULL_DECODE_ONLY",
      "cudagraph_capture_sizes": [4, 8, 16]
    }' \
    --limit-mm-per-prompt '{
      "vision_chunk": 2
    }' \
    --enable-prefix-caching \
    --additional-config '{
      "multistream_overlap_shared_expert": true,
      "enable_mlapo": true,
      "scheduler_config": {
        "recompute_scheduler_enable": true
      },
      "mla_cache_mode": "C8",
      "ascend_compilation_config": {
        "enable_npugraph_ex": true,
        "enable_static_kernel": false,
        "enable_super_kernel": false
      }
    }' \
    --speculative-config "$SPECULATIVE_CONFIG" \
    --kv-transfer-config '{
      "kv_connector": "MooncakeConnectorV2",
      "kv_role": "kv_consumer",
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
