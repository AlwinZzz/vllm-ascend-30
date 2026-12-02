#!/usr/bin/env bash
source "$(cd "$(dirname "$0")/.." && pwd)/common_env.sh" decode

mode=${PD_MODE:-direct}
export HCCL_BUFFSIZE="${D_HCCL_BUFFSIZE:-800}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pinned_mem_register:True

PORT=7101
KV_PORT=36100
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

if [[ $mode == store ]]; then
    max_len=${MAXLEN:-820256}
    max_batch=${D_MAXBATCH:-${MAXBATCH:-16384}}
    max_seqs=${D_MAX_NUM_SEQS:-${MAX_NUM_SEQS:-16}}
    cg_sizes=${CUDAGRAPH_SIZES:-[32, 64]}
else
    max_len=${MAXLEN:-8192}
    max_batch=${D_MAXBATCH:-${MAXBATCH:-512}}
    max_seqs=${D_MAX_NUM_SEQS:-${MAX_NUM_SEQS:-8}}
    cg_sizes=${CUDAGRAPH_SIZES:-[32]}
fi

echo "[D] mode=$mode port=$PORT kv_port=$KV_PORT dcp=${DCP:-4} max_len=$max_len max_batch=$max_batch"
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
    --max-model-len "$max_len" \
    --max-num-batched-tokens "$max_batch" \
    --max-num-seqs "$max_seqs" \
    --renderer-num-workers 2 \
    --compilation-config '{
      "cudagraph_mode": "FULL_DECODE_ONLY",
      "cudagraph_capture_sizes": '"$cg_sizes"'
    }' \
    --trust-remote-code \
    --gpu-memory-utilization "${D_UTIL:-${UTIL:-0.90}}" \
    --enable-prefix-caching \
    --enable-log-requests \
    --mm-encoder-tp-mode data \
    --mm-processor-cache-gb 0 \
    --speculative-config "$SPECULATIVE_CONFIG" \
    --decode-context-parallel-size "${DCP:-4}" \
    --cp-kv-cache-interleave-size "${INTERLEAVE:-1664}" \
    --additional-config '{
      "enable_flashcomm1": true,
      "multistream_overlap_shared_expert": true,
      "enable_shared_expert_dp": false,
      "mla_cache_mode": "C8",
      "enable_mega_kda_replayssm": true,
      "enable_fused_mc2": 2,
      "ascend_compilation_config": {
        "enable_npugraph_ex": true,
        "enable_static_kernel": false,
        "enable_super_kernel": false
      }
    }' \
    --kv-transfer-config '{
      "kv_connector": "MooncakeConnectorV2",
      "kv_role": "kv_consumer",
      "kv_load_failure_policy": "fail",
      "kv_port": "'"$KV_PORT"'",
      "kv_connector_extra_config": {
        "prefill": {"dp_size": 1, "tp_size": 4, "pp_size": 1},
        "decode": {"dp_size": 1, "tp_size": 4, "pp_size": 1}
      }
    }'
