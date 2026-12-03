"""Kimi K3 Decode MegaMoE integration.

The Decode kernel combines routed latent-MoE, shared dense-MoE, EP dispatch,
and dense-TP reduction in one CANNBot-DSL operation.  Imports for the DSL are
kept lazy because the feature is optional and ordinary K3 inference must still
work with a standard vLLM-Ascend installation.
"""

from __future__ import annotations

from typing import Any

import torch


EP_PROVIDER_CONTEXT_BYTES = 16_400
DECODE_TOKEN_MIN = 8
DECODE_TOKEN_MAX = 256
SUPPORTED_EP_SIZES = (2, 4, 8, 16, 32, 64, 128)
SUPPORTED_TP_SIZES = (2, 4, 8)


def _provider_from_symm_buffer(sym_buffer: Any, *, ep_world_size: int, required_bytes: int):
    if int(sym_buffer.ep_world_size) != ep_world_size:
        raise ValueError("Original EP buffer does not match the Decode MegaMoE EP group")
    if int(sym_buffer.topo_type) != 0:
        raise RuntimeError(
            "Decode MegaMoE requires directly accessible UBMEM peer windows, "
            f"got topo_type={sym_buffer.topo_type}"
        )
    capacity = int(sym_buffer.ccl_buffer_size)
    if capacity < required_bytes:
        raise ValueError(
            f"Decode MegaMoE EP allocation has {capacity} bytes, "
            f"but the kernel requires {required_bytes}"
        )
    source = sym_buffer.context
    if source.dtype not in (torch.int32, torch.uint8) or not source.is_contiguous():
        raise ValueError("Original MegaMoE EP context must be contiguous int32 or uint8")
    source_bytes = source.view(torch.uint8).reshape(-1)
    if source_bytes.numel() < EP_PROVIDER_CONTEXT_BYTES:
        raise ValueError(
            f"Original EP context has {source_bytes.numel()} bytes, "
            f"need at least {EP_PROVIDER_CONTEXT_BYTES}"
        )
    provider_cpu = source_bytes[:EP_PROVIDER_CONTEXT_BYTES].cpu().clone()
    header = provider_cpu.view(torch.int32)
    if int(header[0]) != int(sym_buffer.rank_id):
        raise ValueError("Original EP descriptor rank does not match its owner")
    header[1] = ep_world_size
    addresses = provider_cpu.view(torch.int64)[2 : 2 + ep_world_size]
    if bool(((addresses <= 0) | (addresses % 512 != 0)).any()):
        raise ValueError("Decode MegaMoE EP peer buffers must be nonzero and 512-byte aligned")
    provider = provider_cpu.to(source.device)
    provider._mega_moe_provider_owner = sym_buffer
    provider._mega_moe_registered_buffer_bytes = capacity
    return provider, capacity


def create_decode_megamoe_context(ep_group, tp_group, model_config, tokens: int):
    """Allocate the unified EP and dense-TP communication carrier."""
    import torch.distributed as dist
    from cann_ops_transformer.ops import get_symm_buffer_for_mega_moe
    from cannbotdsl.ops.distributed import CommContext, CommEngine, get_comm_context
    from ops.mega_moe import (
        EP_PROVIDER_CONTEXT_BYTES as DSL_EP_PROVIDER_CONTEXT_BYTES,
        MegaMoeKimi3DslConfig,
        build_unified_context_carrier,
    )

    del DSL_EP_PROVIDER_CONTEXT_BYTES
    ep_device_group = getattr(ep_group, "device_group", ep_group)
    tp_device_group = getattr(tp_group, "device_group", tp_group)
    ep_world_size = dist.get_world_size(ep_device_group)
    tp_world_size = dist.get_world_size(tp_device_group)
    if ep_world_size not in SUPPORTED_EP_SIZES:
        raise ValueError(f"Decode MegaMoE requires EP size in {SUPPORTED_EP_SIZES}, got {ep_world_size}")
    if tp_world_size not in SUPPORTED_TP_SIZES:
        raise ValueError(f"Decode MegaMoE requires dense TP size in {SUPPORTED_TP_SIZES}, got {tp_world_size}")
    if type(tokens) is not int or not DECODE_TOKEN_MIN <= tokens <= DECODE_TOKEN_MAX:
        raise ValueError(
            f"Decode MegaMoE local token capacity must be in [{DECODE_TOKEN_MIN}, {DECODE_TOKEN_MAX}], got {tokens}"
        )

    config = MegaMoeKimi3DslConfig(
        tokens=tokens,
        hidden=model_config.hidden_size,
        latent=model_config.routed_expert_hidden_size,
        intermediate=model_config.moe_intermediate_size,
        routed_experts=model_config.num_experts,
        shared_experts=model_config.num_shared_experts,
        n_activated_experts=model_config.num_experts_per_token,
        w2_layout="nk_format50",
        workspace_bytes=512,
        ep_world_size=ep_world_size,
        tp_world_size=tp_world_size,
        ep_ccl_buffer_size=1024 * 1024 * 1024,
        tp_ccl_buffer_size=128 * 1024 * 1024,
    )
    ep_sym_buffer = get_symm_buffer_for_mega_moe(
        ep_device_group,
        num_experts=model_config.num_experts,
        num_max_tokens_per_rank=4 * tokens,
        num_topk=model_config.num_experts_per_token,
        hidden=model_config.routed_expert_hidden_size,
        intermediate_hidden=2 * model_config.moe_intermediate_size,
        dispatch_quant_mode=4,
        dispatch_quant_out_dtype=torch.float8_e4m3fn,
    )
    provider, ep_buffer_bytes = _provider_from_symm_buffer(
        ep_sym_buffer,
        ep_world_size=ep_world_size,
        required_bytes=config.required_ep_window_bytes,
    )

    tp_window_bytes = config.shared_tp_window_bytes
    tp_buffer_bytes = max(tp_window_bytes, 2 * 1024 * 1024)
    backend = tp_group._get_backend(torch.device("npu")) if hasattr(tp_group, "_get_backend") else None
    if backend is None:
        backend = dist.get_backend(tp_device_group)
    tp_group_name = (
        backend.get_hccl_comm_name(dist.get_rank(tp_device_group), init_comm=True)
        if hasattr(backend, "get_hccl_comm_name")
        else str(tp_group)
    )
    tp_context = get_comm_context(
        CommContext,
        tp_group_name,
        op_name="kimi_decode_megamoe_tp",
        comm_engine=CommEngine(
            protocol=CommEngine.Protocol.UBMEM,
            buffer_source=CommEngine.BufferSource.SELF_REGISTERED,
            buffer_size=tp_buffer_bytes,
        ),
    )
    tp_context._mega_moe_registered_buffer_bytes = tp_buffer_bytes
    epoch = torch.zeros(1, dtype=torch.int32, device=provider.device)
    error = torch.zeros(16, dtype=torch.int32, device=provider.device)
    context = build_unified_context_carrier(
        provider,
        tp_context,
        epoch,
        error,
        ep_world_size=ep_world_size,
        tp_world_size=tp_world_size,
        ep_buffer_bytes=ep_buffer_bytes,
        tp_buffer_bytes=tp_buffer_bytes,
        required_tp_buffer_bytes=tp_window_bytes,
    )
    context._mega_moe_context_owners = (ep_sym_buffer, tp_context, provider, epoch, error)
    return context, {
        "ep_world_size": ep_world_size,
        "ep_ccl_buffer_size": ep_buffer_bytes,
        "tp_world_size": tp_world_size,
        "tp_ccl_buffer_size": tp_buffer_bytes,
    }


def _quantize_decode_latent(weight: torch.Tensor):
    import torch_npu

    nk_weight = torch_npu.npu_format_cast(weight, 2).t().contiguous()
    quantized, scale = torch_npu.npu_dynamic_mx_quant(
        nk_weight, dst_type=torch.float8_e4m3fn
    )
    _, k = nk_weight.shape
    packed = torch_npu.npu_format_cast(quantized.t().contiguous(), 29)
    scale = scale.view(torch.uint8).reshape(weight.shape[1], k // 64, 2).transpose(0, 1).contiguous()
    return packed, scale


def prepare_decode_megamoe_weights(layer) -> None:
    """Create graph-stable Decode latent weight views after quant finalization."""
    if layer.shared_experts is None or layer.routed_expert_down_proj is None:
        raise ValueError("Decode MegaMoE requires Kimi latent and shared experts")
    if not getattr(layer.experts, "quantized", True):
        raise ValueError("Decode MegaMoE requires MXFP4 routed expert weights")
    hidden = layer.config.hidden_size
    latent = layer.config.routed_expert_hidden_size
    shared_width = layer.shared_experts.down_proj.input_size_per_partition
    for name, projection, k, n in (
        ("routed_expert_down_proj", layer.routed_expert_down_proj, hidden, latent),
        ("routed_expert_up_proj", layer.routed_expert_up_proj, latent, hidden),
    ):
        weight = projection.weight.detach()
        scale = getattr(projection, "weight_scale", None)
        if weight.dtype == torch.bfloat16 and scale is None and tuple(weight.shape) == (k, n):
            weight, scale = _quantize_decode_latent(weight)
        if weight.dtype != torch.float8_e4m3fn or tuple(weight.shape) != (k, n):
            raise ValueError(
                f"Decode MegaMoE {name} requires MXFP8 weight shape {(k, n)}, "
                f"got dtype={weight.dtype}, shape={tuple(weight.shape)}"
            )
        if scale is None or scale.dtype not in (torch.uint8, torch.float8_e8m0fnu):
            raise ValueError(f"Decode MegaMoE {name} requires E8M0 weight scales")
        projection.register_buffer("decode_megamoe_weight", weight, persistent=False)
        projection.register_buffer("decode_megamoe_scale", scale.detach(), persistent=False)

    routed = getattr(layer.experts, "routed_experts", layer.experts)
    w1 = getattr(routed, "cann_mega_moe_w13_weight_list", None)
    w2 = getattr(routed, "cann_mega_moe_w2_weight_list", None)
    s1 = getattr(routed, "cann_mega_moe_w13_weight_scale_list", None)
    s2 = getattr(routed, "cann_mega_moe_w2_weight_scale_list", None)
    if w1 is None:
        w1 = getattr(routed, "w13_weight_list", None)
        w2 = getattr(routed, "w2_weight_list", None)
        s1 = getattr(routed, "w13_weight_scale_list", None)
        s2 = getattr(routed, "w2_weight_scale_list", None)
    if w1 is None:
        w1 = getattr(routed, "w13_weight", None)
        w2 = getattr(routed, "w2_weight", None)
        s1 = getattr(routed, "w13_weight_scale", None)
        s2 = getattr(routed, "w2_weight_scale", None)
    if any(value is None for value in (w1, w2, s1, s2)):
        raise ValueError("Decode MegaMoE routed expert weights are unavailable after quantization")
    layer._decode_megamoe_weight_payload = (w1, w2, s1, s2)
    layer._decode_megamoe_shared_width = shared_width


def run_decode_megamoe(layer, hidden_states: torch.Tensor, decode_context) -> torch.Tensor:
    """Run the fused K3 Decode operator for one MoE layer."""
    from ops.mega_moe import mega_moe

    context, comm_kwargs = decode_context
    w1, w2, s1, s2 = layer._decode_megamoe_weight_payload
    norm = layer.routed_expert_norm.weight if layer.routed_expert_norm is not None else None
    situ = layer.experts.moe_config
    result = mega_moe(
        x=hidden_states,
        wg=layer.gate.weight,
        w_latent_down=layer.routed_expert_down_proj.decode_megamoe_weight,
        w_latent_down_scale=layer.routed_expert_down_proj.decode_megamoe_scale,
        w_latent_up=layer.routed_expert_up_proj.decode_megamoe_weight,
        w_latent_up_scale=layer.routed_expert_up_proj.decode_megamoe_scale,
        w1=w1,
        w2=w2,
        sw1=layer.shared_experts.gate_up_proj.weight,
        sw2=layer.shared_experts.down_proj.weight,
        norm_weight=None if norm is None else norm.float().contiguous(),
        bias=layer.gate.e_score_correction_bias.float().contiguous(),
        descale_w1=torch.cat([value.reshape(-1) for value in s1]).contiguous().view(torch.float8_e8m0fnu),
        descale_w2=torch.cat([value.reshape(-1) for value in s2]).contiguous().view(torch.float8_e8m0fnu),
        context=context,
        n_activated_experts=layer.config.num_experts_per_token,
        route_scale=float(layer.config.routed_scaling_factor),
        norm_eps=float(layer.config.rms_norm_eps),
        situ_beta=float(situ.activation_situ_beta or 1.0),
        situ_linear_beta=float(situ.activation_situ_linear_beta or 0.0),
        **comm_kwargs,
    )
    return result[0] if isinstance(result, tuple) else result
