"""Looped Qwen4-35B-A3B / Qwen3.8-Flash-Next model adapter for vllm-rlt."""

from __future__ import annotations

import gc
import importlib
import inspect
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    maybe_prefix,
)
from vllm.models import qwen4_exp as _qwen4_exp_pkg
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.looped_qwen_layers import (
    HCPreFoldedCrossPassMixer,
    HCPreFoldedWorkspaceEntry,
    LoopedCoreState,
    LoopedQwenConfig,
    SlicedLoRALinear,
    _clamp_slot,
    fold_lora_pair,
    load_ckpt_metadata_json,
    outlier_guarded_loopcd_hidden,
    resolve_adapter_checkpoint,
    resolve_looped_qwen_config,
    riccati_damp_step,
    zero_loop_modules,
)
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

logger = init_logger(__name__)

# Source: Qwen4-35B-A3B 40-layer geometry from jasontitus/loopedqwen.
_QWEN4_35B_LAYERS = 40
_QWEN4_35B_GEOMETRY = (12, 28, 8)
# Source: Qwen3.8-Flash-Next 48-layer geometry from jasontitus/loopedqwen.
_QWEN4_48L_LAYERS = 48
_QWEN4_48L_GEOMETRY = (16, 32, 8)
# Source: Qwen4Exp GQA output gate multiplier when attention output gate is enabled.
_ATTN_OUTPUT_GATE_MULT = 2

_KV_SCALE_ATTRS: tuple[str, ...] = (
    "k_scale",
    "v_scale",
    "q_scale",
    "_k_scale",
    "_v_scale",
    "_q_scale",
    "_k_scale_float",
    "_v_scale_float",
    "_q_scale_float",
)


def _resolve_vq4_impl_module() -> Any:
    """Resolve active upstream ``vllm.models.qwen4_exp`` backend module (nvidia or amd)."""
    if current_platform.is_xpu() or current_platform.is_tpu():
        raise NotImplementedError("Qwen4Exp currently supports CUDA and ROCm platforms")
    if current_platform.is_rocm():
        return importlib.import_module("vllm.models.qwen4_exp.amd.model")
    return importlib.import_module("vllm.models.qwen4_exp.nvidia.model")


if TYPE_CHECKING:
    from vllm.models.qwen4_exp.nvidia.model import (
        Qwen4ExpDecoderLayer,
        Qwen4ExpModel,
    )
    from vllm.models.qwen4_exp.nvidia.model import (
        Qwen4ExpForCausalLM as Qwen4ExpForCausalLMBase,
    )
    from vllm.models.qwen4_exp.nvidia.model import (
        Qwen4ExpForConditionalGeneration as Qwen4ExpForConditionalGenerationBase,
    )
else:
    _vq4_impl = _resolve_vq4_impl_module()
    Qwen4ExpDecoderLayer = _vq4_impl.Qwen4ExpDecoderLayer
    Qwen4ExpModel = _vq4_impl.Qwen4ExpModel
    Qwen4ExpForCausalLMBase = getattr(
        _vq4_impl,
        "Qwen4ExpForCausalLM",
        getattr(_qwen4_exp_pkg, "Qwen4ExpForCausalLM", None),
    )
    Qwen4ExpForConditionalGenerationBase = getattr(
        _vq4_impl,
        "Qwen4ExpForConditionalGeneration",
        getattr(_qwen4_exp_pkg, "Qwen4ExpForConditionalGeneration", None),
    )

_vq4_rt = _resolve_vq4_impl_module() if not TYPE_CHECKING else None


def _default_qwen4_geometry_for_layers(num_layers: int) -> tuple[int, int, int]:
    """Return ``(core_start, core_end, coda_lora_layers)`` for Qwen4 architectures."""
    n = int(num_layers)
    if n == _QWEN4_35B_LAYERS:
        return _QWEN4_35B_GEOMETRY
    if n == _QWEN4_48L_LAYERS:
        return _QWEN4_48L_GEOMETRY
    if n < 12:
        cs = max(1, n // 4)
        ce = min(n - 1, max(cs + 1, (3 * n) // 4))
        coda_l = max(1, n - ce)
        return (cs, ce, coda_l)
    blocks = max(3, n // 4)
    pre_blocks = max(1, (blocks - max(1, round(blocks * 0.4))) // 2)
    core_blocks = max(1, blocks - 2 * pre_blocks)
    cs = pre_blocks * 4
    ce = min(n - 4, (pre_blocks + core_blocks) * 4)
    coda_l = max(4, ((n - ce) * 2 // 3 // 4) * 4 or min(8, n - ce))
    return (cs, ce, coda_l)


def _resolve_qwen4_loop_config(vllm_config: VllmConfig) -> LoopedQwenConfig:
    hf_text = getattr(vllm_config.model_config, "hf_text_config", None)
    num_layers = int(getattr(hf_text, "num_hidden_layers", _QWEN4_35B_LAYERS) or _QWEN4_35B_LAYERS)
    cs, ce, coda_l = _default_qwen4_geometry_for_layers(num_layers)
    return resolve_looped_qwen_config(
        vllm_config,
        default_core_start=cs,
        default_core_end=ce,
        default_coda_lora_layers=coda_l,
    )


def _share_attr_list(dst: Any, src: Any, attrs: Sequence[str]) -> None:
    for attr in attrs:
        if hasattr(src, attr):
            setattr(dst, attr, getattr(src, attr))


def _share_qwen4_layer_base_modules(dst_layer: nn.Module, src_layer: nn.Module) -> None:
    """Share all frozen weight-bearing submodules from ``src_layer`` into ``dst_layer``.

    Keeps stateful per-pass owners distinct (``linear_attn``, ``self_attn``,
    ``self_attn.indexer``, and ``mlp.experts`` MoE runner shell) while sharing
    routed expert weights, hyper-connections, and attention projections by reference.
    """
    _share_attr_list(dst_layer, src_layer, ("attn_hyper_connection", "mlp_hyper_connection"))

    src_mlp = getattr(src_layer, "mlp", None)
    dst_mlp = getattr(dst_layer, "mlp", None)
    if src_mlp is not None and dst_mlp is not None:
        if hasattr(src_mlp, "gate"):
            dst_mlp.gate = src_mlp.gate
        if hasattr(src_mlp, "experts"):
            src_exp = src_mlp.experts
            dst_exp = getattr(dst_mlp, "experts", None)
            if (
                dst_exp is not None
                and hasattr(src_exp, "routed_experts")
                and hasattr(dst_exp, "routed_experts")
            ):
                dst_exp.routed_experts = src_exp.routed_experts
                if hasattr(dst_exp, "gate") and hasattr(dst_mlp, "gate"):
                    dst_exp.gate = dst_mlp.gate
            else:
                dst_mlp.experts = src_exp
        if hasattr(src_mlp, "shared_expert_gate"):
            dst_mlp.shared_expert_gate = src_mlp.shared_expert_gate
        src_se = getattr(src_mlp, "shared_expert", None)
        dst_se = getattr(dst_mlp, "shared_expert", None)
        if src_se is not None and dst_se is not None:
            _share_attr_list(
                dst_se,
                src_se,
                ("gate_up_proj", "gate_proj", "up_proj", "down_proj", "expert_gate", "act_fn"),
            )

    if getattr(src_layer, "layer_type", "") == "linear_attention" or hasattr(
        src_layer, "linear_attn"
    ):
        _share_attr_list(
            dst_layer.linear_attn,
            src_layer.linear_attn,
            (
                "in_proj_qkvz",
                "in_proj_ba",
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_b",
                "in_proj_a",
                "out_proj",
                "conv1d",
                "A_log",
                "dt_bias",
                "norm",
            ),
        )
    elif hasattr(src_layer, "self_attn") and hasattr(dst_layer, "self_attn"):
        dst_sa = dst_layer.self_attn
        src_sa = src_layer.self_attn
        _share_attr_list(
            dst_sa,
            src_sa,
            ("qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "rotary_emb"),
        )
        src_idx = getattr(src_sa, "indexer", None)
        dst_idx = getattr(dst_sa, "indexer", None)
        if src_idx is not None and dst_idx is not None:
            _share_attr_list(
                dst_idx, src_idx, ("index_qk_proj", "q_layernorm", "k_layernorm", "rotary_emb")
            )


@torch.no_grad()
def _propagate_loop_pass_kv_scales(
    base_layers: nn.ModuleList,
    loop_pass_layers: nn.ModuleList,
    core_start: int,
    core_end: int,
) -> None:
    """Copy calibrated KV/Q scale scalars from pass-0 attention owners into extra passes."""
    for pass_mod in loop_pass_layers:
        pass_layers = cast(Sequence[nn.Module], pass_mod)
        for i in range(core_end - core_start):
            src_layer = base_layers[core_start + i]
            dst_layer = pass_layers[i]
            if not (hasattr(src_layer, "self_attn") and hasattr(dst_layer, "self_attn")):
                continue
            for owner_getter in (
                lambda sa: getattr(sa, "attn", None),
                lambda sa: sa,
            ):
                src_owner = owner_getter(src_layer.self_attn)
                dst_owner = owner_getter(dst_layer.self_attn)
                if src_owner is None or dst_owner is None:
                    continue
                for attr in _KV_SCALE_ATTRS:
                    src_val = getattr(src_owner, attr, None)
                    dst_val = getattr(dst_owner, attr, None)
                    if src_val is None:
                        continue
                    if isinstance(src_val, torch.Tensor) and isinstance(dst_val, torch.Tensor):
                        dst_val.copy_(src_val)
                    elif isinstance(src_val, (int, float)) and isinstance(dst_val, (int, float)):
                        setattr(dst_owner, attr, src_val)


def _plan_qwen4_layer_loras(
    layer: nn.Module,
    tensors: dict[str, torch.Tensor],
    *,
    key_prefix: str,
    lora_alpha: float,
    p_idx: int | None,
    rem_idx: int | None,
    per_pass: bool,
    fp32_eval: bool,
    dtype: torch.dtype,
    device: torch.device,
    config: Any,
    max_slot: int | None = None,
    allow_new_wrappers: bool = True,
) -> tuple[int, list[Callable[[], None]]]:
    """Validate and stage pre-folded ``SlicedLoRALinear`` updates for one Qwen4 layer."""
    n_attached = 0
    commits: list[Callable[[], None]] = []

    def _fold(sub_key: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        pair = fold_lora_pair(
            tensors,
            f"{key_prefix}.{sub_key}",
            lora_alpha=lora_alpha,
            p_idx=p_idx,
            rem_idx=rem_idx,
            per_pass=per_pass,
            dtype=dtype,
            max_slot=max_slot,
        )
        return (pair[0].to(device=device), pair[1].to(device=device)) if pair is not None else None

    def _stage(
        owner: Any,
        attr: str,
        slices: list[tuple[int, int, torch.Tensor, torch.Tensor]],
    ) -> None:
        mod = getattr(owner, attr)
        if isinstance(mod, SlicedLoRALinear):
            mod.validate_slices(slices, allow_partial=True)

            def _update(
                m: SlicedLoRALinear = mod,
                s: list[tuple[int, int, torch.Tensor, torch.Tensor]] = slices,
            ) -> None:
                m.update_slices_(s, allow_partial=True)

            commits.append(_update)
            return
        if not allow_new_wrappers:
            raise RuntimeError(
                "Cannot attach new SlicedLoRALinear topology during adapter hot-reload."
            )
        SlicedLoRALinear.validate_base_slices(mod, slices)

        def _wrap(
            o: Any = owner,
            a: str = attr,
            m: nn.Module = mod,
            s: list[tuple[int, int, torch.Tensor, torch.Tensor]] = slices,
        ) -> None:
            setattr(o, a, SlicedLoRALinear(m, s, fp32_eval=fp32_eval))

        commits.append(_wrap)

    hidden = int(config.hidden_size)
    if getattr(layer, "layer_type", "") == "linear_attention" or hasattr(layer, "linear_attn"):
        la = layer.linear_attn
        key_dim = int(config.linear_num_key_heads) * int(config.linear_key_head_dim)
        val_dim = int(config.linear_num_value_heads) * int(config.linear_value_head_dim)
        qkv_dim = 2 * key_dim + val_dim
        num_v = int(config.linear_num_value_heads)

        pqkv = _fold("linear_attn.in_proj_qkv")
        pz = _fold("linear_attn.in_proj_z")
        if hasattr(la, "in_proj_qkvz"):
            qkvz_slices = []
            if pqkv is not None:
                qkvz_slices.append((0, qkv_dim, pqkv[0], pqkv[1]))
            if pz is not None:
                qkvz_slices.append((qkv_dim, qkv_dim + val_dim, pz[0], pz[1]))
            if qkvz_slices:
                _stage(la, "in_proj_qkvz", qkvz_slices)
                n_attached += len(qkvz_slices)
        else:
            if pqkv is not None and hasattr(la, "in_proj_qkv"):
                _stage(la, "in_proj_qkv", [(0, qkv_dim, pqkv[0], pqkv[1])])
                n_attached += 1
            if pz is not None and hasattr(la, "in_proj_z"):
                _stage(la, "in_proj_z", [(0, val_dim, pz[0], pz[1])])
                n_attached += 1

        pb = _fold("linear_attn.in_proj_b")
        pa = _fold("linear_attn.in_proj_a")
        if hasattr(la, "in_proj_ba"):
            ba_slices = []
            if pb is not None:
                ba_slices.append((0, num_v, pb[0], pb[1]))
            if pa is not None:
                ba_slices.append((num_v, 2 * num_v, pa[0], pa[1]))
            if ba_slices:
                _stage(la, "in_proj_ba", ba_slices)
                n_attached += len(ba_slices)
        else:
            if pb is not None and hasattr(la, "in_proj_b"):
                _stage(la, "in_proj_b", [(0, num_v, pb[0], pb[1])])
                n_attached += 1
            if pa is not None and hasattr(la, "in_proj_a"):
                _stage(la, "in_proj_a", [(0, num_v, pa[0], pa[1])])
                n_attached += 1

        po = _fold("linear_attn.out_proj")
        if po is not None:
            _stage(la, "out_proj", [(0, hidden, po[0], po[1])])
            n_attached += 1
    elif hasattr(layer, "self_attn"):
        sa = layer.self_attn
        raw_gate = getattr(config, "attn_output_gate", True)
        q_mult = _ATTN_OUTPUT_GATE_MULT if (raw_gate is None or bool(raw_gate)) else 1
        q_dim = int(config.num_attention_heads) * int(config.head_dim) * q_mult
        kv_dim = int(config.num_key_value_heads) * int(config.head_dim)

        qkv_slices: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
        pq = _fold("self_attn.q_proj")
        if pq is not None:
            qkv_slices.append((0, q_dim, pq[0], pq[1]))
        pk = _fold("self_attn.k_proj")
        if pk is not None:
            qkv_slices.append((q_dim, q_dim + kv_dim, pk[0], pk[1]))
        pv = _fold("self_attn.v_proj")
        if pv is not None:
            qkv_slices.append((q_dim + kv_dim, q_dim + 2 * kv_dim, pv[0], pv[1]))
        if hasattr(sa, "qkv_proj"):
            if qkv_slices:
                _stage(sa, "qkv_proj", qkv_slices)
                n_attached += len(qkv_slices)
        else:
            for attr, offset, pair in (
                ("q_proj", q_dim, pq),
                ("k_proj", kv_dim, pk),
                ("v_proj", kv_dim, pv),
            ):
                if pair is not None and hasattr(sa, attr):
                    _stage(sa, attr, [(0, offset, pair[0], pair[1])])
                    n_attached += 1

        po = _fold("self_attn.o_proj")
        if po is not None:
            _stage(sa, "o_proj", [(0, hidden, po[0], po[1])])
            n_attached += 1

    mlp = getattr(layer, "mlp", None)
    if mlp is not None:
        pr = _fold("mlp.gate")
        if pr is not None and hasattr(mlp, "gate"):
            n_exp = int(config.num_experts)
            _stage(mlp, "gate", [(0, n_exp, pr[0], pr[1])])

            def _sync_gate(m_blk: Any = mlp) -> None:
                if hasattr(m_blk, "experts") and hasattr(m_blk.experts, "gate"):
                    m_blk.experts.gate = m_blk.gate

            commits.append(_sync_gate)
            n_attached += 1

        se = getattr(mlp, "shared_expert", None)
        if se is not None:
            se_inter = int(config.shared_expert_intermediate_size)
            pg = _fold("mlp.shared_expert.gate_proj")
            pu = _fold("mlp.shared_expert.up_proj")
            if hasattr(se, "gate_up_proj"):
                gu_slices = []
                if pg is not None:
                    gu_slices.append((0, se_inter, pg[0], pg[1]))
                if pu is not None:
                    gu_slices.append((se_inter, 2 * se_inter, pu[0], pu[1]))
                if gu_slices:
                    _stage(se, "gate_up_proj", gu_slices)
                    n_attached += len(gu_slices)
            else:
                if pg is not None and hasattr(se, "gate_proj"):
                    _stage(se, "gate_proj", [(0, se_inter, pg[0], pg[1])])
                    n_attached += 1
                if pu is not None and hasattr(se, "up_proj"):
                    _stage(se, "up_proj", [(0, se_inter, pu[0], pu[1])])
                    n_attached += 1

            pd = _fold("mlp.shared_expert.down_proj")
            if pd is not None and hasattr(se, "down_proj"):
                _stage(se, "down_proj", [(0, hidden, pd[0], pd[1])])
                n_attached += 1

    return n_attached, commits


def _slice_span_tensors(tensor: torch.Tensor, spans: Sequence[Any]) -> list[torch.Tensor]:
    single = len(spans) == 1 and tensor.shape[0] == spans[0].token_count
    if single:
        return [tensor]
    parts: list[torch.Tensor] = []
    offset = 0
    for span in spans:
        parts.append(tensor[offset : offset + span.token_count])
        offset += span.token_count
    return parts


def _cat_span_tensors(parts: Sequence[torch.Tensor]) -> torch.Tensor:
    return parts[0] if len(parts) == 1 else torch.cat(list(parts), dim=0)


def _save_span_states(
    step: LoopExecution,
    spans: Sequence[Any],
    states: Sequence[LoopedCoreState],
) -> None:
    for span, state in zip(spans, states, strict=True):
        req_states = step.states_by_request.setdefault(span.request_id, {})
        req_states[span.token_start] = state


def _pop_span_states(step: LoopExecution, spans: Sequence[Any]) -> list[LoopedCoreState]:
    popped: list[LoopedCoreState] = []
    for span in spans:
        req_states = step.states_by_request.get(span.request_id)
        if req_states is None:
            raise KeyError(f"Missing loop states for request {span.request_id!r}")
        state = req_states.pop(span.token_start, None)
        if state is None:
            raise KeyError(
                f"Missing loop state for request {span.request_id!r} at token {span.token_start}"
            )
        assert isinstance(state, LoopedCoreState)
        popped.append(state)
    return popped


class LoopedQwen4ExpModel(Qwen4ExpModel):
    """Recurrent Qwen4Exp backbone supporting eager full passes and RLT step execution."""

    loop_cfg: LoopedQwenConfig
    cd_omega_buf: torch.Tensor
    cd_thinking_buf: torch.Tensor
    loop_pass_layers: nn.ModuleList
    workspace_entries: nn.ModuleList
    cross_pass_mixers: nn.ModuleList
    residual_gates: nn.ModuleList

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("LoopedQwen4ExpModel currently requires tensor_parallel_size == 1")
        if get_pp_group().world_size != 1:
            raise ValueError("LoopedQwen4ExpModel currently requires pipeline_parallel_size == 1")

        self.loop_cfg = _resolve_qwen4_loop_config(vllm_config)
        self._init_loop_cfg = replace(self.loop_cfg)
        n_layers = len(self.layers)
        if not (0 <= self.loop_cfg.core_start <= self.loop_cfg.core_end <= n_layers):
            raise ValueError(
                f"Invalid core slice [{self.loop_cfg.core_start}, {self.loop_cfg.core_end}) "
                f"for {n_layers} layers"
            )

        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        for pid in getattr(self.config, "ple_layer_ids", None) or ():
            if (int(pid) - 1) < 0 or (int(pid) - 1) >= cs:
                raise ValueError(
                    f"PLE layer {pid} (0-indexed {int(pid) - 1}) must precede core_start={cs}"
                )

        T = self.loop_cfg.num_passes
        hidden = int(self.config.hidden_size)
        hc_count = int(getattr(self.config, "hc_count", 4))
        hc_hidden = hidden * hc_count
        eps = float(getattr(self.config, "rms_norm_eps", 1e-6))

        self.loop_pass_layers = nn.ModuleList()
        self.workspace_entries = nn.ModuleList()
        self.cross_pass_mixers = nn.ModuleList()
        self.residual_gates = nn.ModuleList()
        self.register_buffer("cd_omega_buf", torch.zeros(1, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "cd_thinking_buf",
            torch.tensor([1.0 if self.loop_cfg.loop_cd_thinking else 0.0], dtype=torch.float32),
            persistent=False,
        )

        layer_sig = inspect.signature(Qwen4ExpDecoderLayer.__init__)
        if T > 1:
            layer_types = getattr(self.config, "layer_types", None)
            for p in range(1, T):
                # Alphabetic tag avoids digits before `.layers.{lid}` for extract_layer_index.
                pass_tag = chr(ord("a") + p)
                pass_layers = nn.ModuleList()
                pass_mixers = nn.ModuleList()
                for i in range(ce - cs):
                    lid = cs + i
                    extra_prefix = maybe_prefix(prefix, f"loop_pass_{pass_tag}.layers.{lid}")
                    kwargs: dict[str, Any] = {"prefix": extra_prefix}
                    if "layer_type" in layer_sig.parameters:
                        kwargs["layer_type"] = (
                            layer_types[lid]
                            if layer_types is not None
                            else getattr(self.layers[lid], "layer_type", "linear_attention")
                        )
                    if "topk_indices_buffer" in layer_sig.parameters:
                        kwargs["topk_indices_buffer"] = getattr(self, "topk_indices_buffer", None)
                    extra_layer = Qwen4ExpDecoderLayer(vllm_config, **kwargs)
                    _share_qwen4_layer_base_modules(extra_layer, self.layers[lid])
                    pass_layers.append(extra_layer)
                    pass_mixers.append(
                        HCPreFoldedCrossPassMixer(
                            hidden, hc_count, self.loop_cfg.mixer_rank, eps=eps
                        )
                    )
                    gc.collect()
                self.loop_pass_layers.append(pass_layers)
                if self.loop_cfg.mode == "gated_workspace":
                    self.workspace_entries.append(
                        HCPreFoldedWorkspaceEntry(
                            hidden, hc_count, self.loop_cfg.entry_rank, eps=eps
                        )
                    )
                elif self.loop_cfg.mode == "residual_refine":
                    gate_mod = nn.Module()
                    gate_mod.register_buffer("gate", torch.zeros(hc_hidden, dtype=torch.float32))
                    self.residual_gates.append(gate_mod)
                self.cross_pass_mixers.append(pass_mixers)

            comp_cfg = getattr(vllm_config, "compilation_config", None)
            moe_list = getattr(comp_cfg, "static_all_moe_layers", None)
            if isinstance(moe_list, list) and moe_list:
                self._reorder_static_moe_layers(moe_list, ce)

        self._loop_adapters_loaded = False
        self._loras_topology_frozen = False
        self._layer_fwd_params = set(inspect.signature(self.layers[0].forward).parameters)
        self._uses_deferred_hc = "prev_block_output" in self._layer_fwd_params

    def _reorder_static_moe_layers(self, moe_list: list[str], ce: int) -> None:
        ordered_moe: list[str] = []
        seen_moe: set[str] = set()

        def _collect(lyr: nn.Module) -> None:
            exp = getattr(getattr(lyr, "mlp", None), "experts", None)
            ln = getattr(exp, "layer_name", None)
            if isinstance(ln, str) and ln in moe_list and ln not in seen_moe:
                ordered_moe.append(ln)
                seen_moe.add(ln)

        for lid in range(0, ce):
            _collect(self.layers[lid])
        for pass_layers_mod in self.loop_pass_layers:
            for lyr in cast(Sequence[nn.Module], pass_layers_mod):
                _collect(lyr)
        for lid in range(ce, len(self.layers)):
            _collect(self.layers[lid])
        for ln in moe_list:
            if ln not in seen_moe:
                ordered_moe.append(ln)
        moe_list[:] = ordered_moe

    def _sync_cd_buffers(self, dev: torch.device) -> None:
        self.cd_omega_buf.data.fill_(float(self.loop_cfg.loop_cd_omega))
        self.cd_thinking_buf.data.fill_(1.0 if self.loop_cfg.loop_cd_thinking else 0.0)
        self.cd_omega_buf.data = self.cd_omega_buf.data.to(device=dev)
        self.cd_thinking_buf.data = self.cd_thinking_buf.data.to(device=dev)

    @torch.no_grad()
    def _zero_all_adapters(self) -> None:
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        n_coda = min(self.loop_cfg.coda_lora_layers, len(self.layers) - ce)
        base_lora_start = cs if self.loop_cfg.control_t1 else ce
        zero_loop_modules(
            list(self.workspace_entries),
            [list(cast(Sequence[nn.Module], pm)) for pm in self.cross_pass_mixers],
            [list(cast(Sequence[nn.Module], pl)) for pl in self.loop_pass_layers],
            list(self.layers[base_lora_start : ce + n_coda]),
            residual_gates=list(self.residual_gates),
        )

    def load_loop_adapters(self, ckpt_override: str | None = None) -> None:
        """Load safetensors adapter checkpoint or initialize all adapters to zero-identity."""
        if self.loop_cfg.num_passes <= 1 and not self.loop_cfg.control_t1:
            return
        if self._loop_adapters_loaded and ckpt_override is None:
            return
        target_ckpt = (
            resolve_adapter_checkpoint(ckpt_override)
            if ckpt_override is not None
            else self.loop_cfg.ckpt_path
        )
        embed_weight = getattr(self.embed_tokens, "weight", None)
        if not isinstance(embed_weight, torch.Tensor):
            raise RuntimeError("embed_tokens must own a weight tensor on rank 0")
        dev = embed_weight.device
        dtype = embed_weight.dtype

        if not target_ckpt:
            self._zero_all_adapters()
            if ckpt_override is not None:
                self.loop_cfg = replace(
                    self._init_loop_cfg,
                    ckpt_path=None,
                    t_max=None,
                    loop_cd_omega=0.0,
                    control_t1=self.loop_cfg.control_t1,
                    num_passes=1 if self.loop_cfg.control_t1 else self._init_loop_cfg.num_passes,
                )
            self._sync_cd_buffers(dev)
            self._loras_topology_frozen = True
            self._loop_adapters_loaded = True
            return

        if not Path(target_ckpt).is_file():
            raise FileNotFoundError(f"Adapter checkpoint not found: {target_ckpt}")

        import safetensors.torch as st_torch

        staged_cfg = replace(self.loop_cfg, ckpt_path=target_ckpt)
        if ckpt_override is not None:
            meta = load_ckpt_metadata_json(target_ckpt)
            for key in ("num_passes", "core_start", "core_end", "coda_lora_layers", "lora_alpha"):
                if key in meta:
                    setattr(staged_cfg, key, type(getattr(staged_cfg, key))(meta[key]))

        max_slot = staged_cfg.effective_max_slot()
        allow_new = not self._loras_topology_frozen
        tensors = st_torch.load_file(target_ckpt, device="cpu")
        T = staged_cfg.num_passes
        cs, ce = staged_cfg.core_start, staged_cfg.core_end

        staged_we: list[tuple[HCPreFoldedWorkspaceEntry, dict[str, torch.Tensor]]] = []
        staged_rg: list[tuple[nn.Module, torch.Tensor]] = []
        staged_mx: list[tuple[HCPreFoldedCrossPassMixer, dict[str, torch.Tensor]]] = []
        lora_commits: list[Callable[[], None]] = []

        rg_indices = sorted(
            int(k.split(".", 1)[1])
            for k in tensors
            if k.startswith("residual_gates.") and k.split(".", 1)[1].isdigit()
        )
        n_rg_slots = (max(rg_indices) + 1) if rg_indices else 0

        for p in range(1, T):
            p_idx = p - 1
            rem_idx = T - 1 - p
            if staged_cfg.mode == "gated_workspace":
                we = cast(HCPreFoldedWorkspaceEntry, self.workspace_entries[p - 1])
                staged_we.append(
                    (
                        we,
                        we.stage_from_ckpt(
                            tensors,
                            p_idx=p_idx,
                            rem_idx=rem_idx,
                            per_pass=staged_cfg.per_pass_conditioning,
                            max_slot=max_slot,
                            delta_rms_match=staged_cfg.delta_rms_match,
                        ),
                    )
                )
            elif staged_cfg.mode == "residual_refine":
                gm = self.residual_gates[p - 1]
                gate_buf = getattr(gm, "gate", None)
                if n_rg_slots > 0 and isinstance(gate_buf, torch.Tensor):
                    rg_slot = _clamp_slot(p_idx, n_rg_slots, max_slot)
                    rk = f"residual_gates.{rg_slot}"
                    if rk in tensors:
                        g_val = tensors[rk].float()
                        if tuple(g_val.shape) != tuple(gate_buf.shape):
                            raise ValueError(
                                f"Residual gate shape mismatch for {rk}: "
                                f"expected {tuple(gate_buf.shape)}, got {tuple(g_val.shape)}"
                            )
                        staged_rg.append((gm, g_val))

            pass_mixers_p = cast(Sequence[HCPreFoldedCrossPassMixer], self.cross_pass_mixers[p - 1])
            pass_layers_p = cast(Sequence[nn.Module], self.loop_pass_layers[p - 1])
            for i in range(ce - cs):
                mx = pass_mixers_p[i]
                staged_mx.append(
                    (
                        mx,
                        mx.stage_from_ckpt(
                            tensors,
                            step_idx=i,
                            p_idx=p_idx,
                            rem_idx=rem_idx,
                            per_pass=staged_cfg.per_pass_conditioning,
                            max_slot=max_slot,
                            delta_rms_match=staged_cfg.delta_rms_match,
                        ),
                    )
                )
                _, commits = _plan_qwen4_layer_loras(
                    pass_layers_p[i],
                    tensors,
                    key_prefix=f"core_steps.{i}.layer",
                    lora_alpha=staged_cfg.lora_alpha,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                    per_pass=staged_cfg.per_pass_conditioning,
                    fp32_eval=staged_cfg.fp32_lora_eval,
                    dtype=dtype,
                    device=dev,
                    config=self.config,
                    max_slot=max_slot,
                    allow_new_wrappers=allow_new,
                )
                lora_commits.extend(commits)

        n_coda = min(staged_cfg.coda_lora_layers, len(self.layers) - ce)
        for j in range(n_coda):
            _, commits = _plan_qwen4_layer_loras(
                self.layers[ce + j],
                tensors,
                key_prefix=f"coda.{j}",
                lora_alpha=staged_cfg.lora_alpha,
                p_idx=None,
                rem_idx=None,
                per_pass=False,
                fp32_eval=staged_cfg.fp32_lora_eval,
                dtype=dtype,
                device=dev,
                config=self.config,
                max_slot=max_slot,
                allow_new_wrappers=allow_new,
            )
            lora_commits.extend(commits)

        self._zero_all_adapters()
        for we, staged in staged_we:
            we.commit_staged(staged, dev=dev)
        for gm, g_val in staged_rg:
            gate_buf = getattr(gm, "gate", None)
            if isinstance(gate_buf, torch.Tensor):
                gate_buf.copy_(g_val.to(device=gate_buf.device, dtype=gate_buf.dtype))
        for mx, staged in staged_mx:
            mx.commit_staged(staged, dev=dev)
        for commit in lora_commits:
            commit()

        self.loop_cfg = staged_cfg
        self._sync_cd_buffers(dev)
        self._loras_topology_frozen = True
        self._loop_adapters_loaded = True

    def _call_layer_non_deferred(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        ple_toks: torch.Tensor | None,
    ) -> torch.Tensor:
        kw: dict[str, Any] = {"positions": positions, "hidden_states": hidden_states}
        if "ple_input_ids" in self._layer_fwd_params:
            kw["ple_input_ids"] = ple_toks
        elif "input_ids" in self._layer_fwd_params:
            kw["input_ids"] = ple_toks
        out = layer(**kw)
        if isinstance(out, tuple):
            return out[0] + out[1] if (len(out) >= 2 and out[1] is not None) else out[0]
        return out

    def _prepare_prelude_streams(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            if input_ids is None:
                raise ValueError("input_ids or inputs_embeds is required")
            hidden_states = self.embed_input_ids(input_ids)
        hc_count = int(getattr(self.config, "hc_count", 4))
        if hidden_states.shape[-1] == int(self.config.hidden_size):
            hidden_states = torch.cat([hidden_states] * hc_count, dim=-1)
        return hidden_states

    def _run_prelude(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ple_toks: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
        deepstack_input_embeds: IntermediateTensors | None,
    ) -> torch.Tensor:
        cs = self.loop_cfg.core_start
        if not self._uses_deferred_hc:
            for lid in range(0, cs):
                hidden_states = self._call_layer_non_deferred(
                    self.layers[lid], hidden_states, positions, ple_toks
                )
            return hidden_states

        hc_count = int(getattr(self.config, "hc_count", 4))
        block_output: torch.Tensor | None = None
        injection: torch.Tensor | None = None
        if (
            cs > 0
            and hasattr(self, "_start_layer_ple_prefetch")
            and getattr(self.layers[0], "ple", None) is not None
        ):
            self._start_layer_ple_prefetch(self.layers[0], ple_toks, query_start_loc, ngram_context)
        for lid in range(0, cs):
            if (
                lid + 1 < cs
                and hasattr(self, "_start_layer_ple_prefetch")
                and getattr(self.layers[lid + 1], "ple", None) is not None
            ):
                self._start_layer_ple_prefetch(
                    self.layers[lid + 1], ple_toks, query_start_loc, ngram_context
                )
            hidden_states, block_output, injection = self.layers[lid](
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=ple_toks,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
            if deepstack_input_embeds is not None and lid < len(deepstack_input_embeds):
                ds_emb = deepstack_input_embeds[f"deepstack_input_embeds_{lid}"]
                ds_emb = (
                    ds_emb.unsqueeze(-2)
                    .expand(*ds_emb.shape[:-1], hc_count, int(self.config.hidden_size))
                    .flatten(-2)
                )
                hidden_states = cast(Any, self.layers[lid]).mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
                block_output = None
                injection = None
                hidden_states = hidden_states + ds_emb
        if block_output is not None and cs > 0:
            hidden_states = cast(Any, self.layers[cs - 1]).mlp_hyper_connection.combine(
                hidden_states, block_output, injection
            )
        return hidden_states

    def _run_core_pass0(self, positions: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        if not self._uses_deferred_hc:
            hidden_states = anchor
            for lid in range(cs, ce):
                hidden_states = self._call_layer_non_deferred(
                    self.layers[lid], hidden_states, positions, None
                )
            return hidden_states

        hidden_states = anchor
        block_output: torch.Tensor | None = None
        injection: torch.Tensor | None = None
        for lid in range(cs, ce):
            hidden_states, block_output, injection = self.layers[lid](
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=None,
                query_start_loc=None,
                ngram_context=None,
            )
        if block_output is not None and ce > cs:
            hidden_states = cast(Any, self.layers[ce - 1]).mlp_hyper_connection.combine(
                hidden_states, block_output, injection
            )
        return hidden_states

    def _run_extra_pass(
        self,
        pass_idx: int,
        positions: torch.Tensor,
        anchor: torch.Tensor,
        m_prev: torch.Tensor,
        prev_m_before: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        mode = self.loop_cfg.mode
        if mode == "gated_workspace":
            x = self.workspace_entries[pass_idx - 1](anchor, m_prev)
        elif mode == "anchor_reset":
            x = anchor
        else:
            x = m_prev

        pass_layers = cast(Sequence[Any], self.loop_pass_layers[pass_idx - 1])
        pass_mixers = cast(
            Sequence[HCPreFoldedCrossPassMixer], self.cross_pass_mixers[pass_idx - 1]
        )
        if self._uses_deferred_hc:
            bo: torch.Tensor | None = None
            inj: torch.Tensor | None = None
            for i in range(ce - cs):
                if pass_mixers[i].has_mixer_slot is not False:
                    if bo is not None and i > 0:
                        x = pass_layers[i - 1].mlp_hyper_connection.combine(x, bo, inj)
                        bo = None
                        inj = None
                    x = pass_mixers[i](x, m_prev)
                x, bo, inj = pass_layers[i](
                    hidden_states=x,
                    prev_block_output=bo,
                    prev_injection=inj,
                    positions=positions,
                    input_ids=None,
                    query_start_loc=None,
                    ngram_context=None,
                )
            if bo is not None and (ce - cs) > 0:
                x = pass_layers[ce - cs - 1].mlp_hyper_connection.combine(x, bo, inj)
        else:
            for i in range(ce - cs):
                x = pass_mixers[i](x, m_prev)
                x = self._call_layer_non_deferred(pass_layers[i], x, positions, None)

        max_slot = self.loop_cfg.effective_max_slot()
        if mode == "residual_refine" and self.residual_gates:
            rg_idx = _clamp_slot(pass_idx - 1, len(self.residual_gates), max_slot)
            g = self.residual_gates[rg_idx].gate
            xf = m_prev.float()
            x = (xf + g * (x.float() - xf)).to(x.dtype)
        if self.loop_cfg.riccati_rho_guard > 0.0 and pass_idx >= 3 and prev_m_before is not None:
            x = riccati_damp_step(
                m_prev,
                x,
                m_prev - prev_m_before,
                pass_idx=pass_idx,
                rho_guard=self.loop_cfg.riccati_rho_guard,
            )
        return x

    def _apply_loopcd(
        self,
        m_prev: torch.Tensor,
        m0: torch.Tensor,
        m_penult: torch.Tensor,
        thinking_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        m_ref = m0 if self.loop_cfg.loop_cd_ref == "first" else m_penult
        omega_eff = (
            self.cd_omega_buf
            if thinking_mask is not None
            else (self.cd_omega_buf * self.cd_thinking_buf)
        )
        out, _ = outlier_guarded_loopcd_hidden(
            m_prev,
            m_ref,
            omega=omega_eff,
            rms_match_enabled=self.loop_cfg.loop_cd_rms_match,
            outlier_rms_thresh=self.loop_cfg.loop_cd_outlier_thresh,
            thinking=thinking_mask if thinking_mask is not None else True,
        )
        return out

    def _run_coda(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        ce = self.loop_cfg.core_end
        if not self._uses_deferred_hc:
            for lid in range(ce, len(self.layers)):
                hidden_states = self._call_layer_non_deferred(
                    self.layers[lid], hidden_states, positions, None
                )
            final_mixer = self.hyper_connection_mixer
            if final_mixer is None:
                raise RuntimeError("hyper_connection_mixer must not be None on Qwen4ExpModel")
            return final_mixer(hidden_states)

        block_output: torch.Tensor | None = None
        injection: torch.Tensor | None = None
        for lid in range(ce, len(self.layers)):
            hidden_states, block_output, injection = self.layers[lid](
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=None,
                query_start_loc=None,
                ngram_context=None,
            )
        final_mixer = self.hyper_connection_mixer
        if final_mixer is None:
            raise RuntimeError("hyper_connection_mixer must not be None on Qwen4ExpModel")
        if block_output is None or injection is None:
            raise RuntimeError("Coda layers did not produce pending HC outputs")
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        mtp_buf = getattr(self, "_mtp_hidden_buffer", None)
        if mtp_buf is not None:
            mtp_buf[: multi_hidden.shape[0]].copy_(multi_hidden)
        return sample_hidden_states

    def _run_step(
        self,
        step: LoopExecution,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        thinking_mask: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
        deepstack_input_embeds: IntermediateTensors | None,
    ) -> torch.Tensor:
        spans = step.ordered_spans or step.spans
        if step.op is LoopOp.PRELUDE:
            ple_toks = input_ids
            streams = self._prepare_prelude_streams(input_ids, inputs_embeds)
            anchor = self._run_prelude(
                positions,
                streams,
                ple_toks,
                query_start_loc,
                ngram_context,
                deepstack_input_embeds,
            )
            parts = _slice_span_tensors(anchor, spans)
            _save_span_states(step, spans, [LoopedCoreState(anchor=part) for part in parts])
            return anchor

        if step.op is LoopOp.CORE:
            if not spans:
                raise ValueError("CORE step requires at least one LoopSpan")
            depth = spans[0].depth
            if any(span.depth != depth for span in spans):
                raise ValueError("Mixed-depth CORE spans are not supported in fixed-depth mode")

            states = _pop_span_states(step, spans)
            if depth == 0:
                anchor = _cat_span_tensors([st.anchor for st in states])
                m0 = self._run_core_pass0(positions, anchor)
                m0_parts = _slice_span_tensors(m0, spans)
                next_states = [
                    LoopedCoreState(
                        anchor=st.anchor,
                        m0=part,
                        m_prev=part,
                        m_penult=part,
                        prev_m_before=part,
                    )
                    for st, part in zip(states, m0_parts, strict=True)
                ]
                _save_span_states(step, spans, next_states)
                return m0

            anchor = _cat_span_tensors([st.anchor for st in states])
            m_prev_parts: list[torch.Tensor] = []
            m0_parts = []
            prev_before_parts: list[torch.Tensor] = []
            for st in states:
                if st.m_prev is None or st.m0 is None:
                    raise RuntimeError("Missing pass-0 core tensors prior to depth > 0")
                m_prev_parts.append(st.m_prev)
                m0_parts.append(st.m0)
                prev_before_parts.append(
                    st.prev_m_before if st.prev_m_before is not None else st.m_prev
                )
            m_prev_in = _cat_span_tensors(m_prev_parts)
            prev_before_in = _cat_span_tensors(prev_before_parts) if depth >= 3 else None
            m_prev_out = self._run_extra_pass(
                depth, positions, anchor, m_prev_in, prev_m_before=prev_before_in
            )
            out_parts = _slice_span_tensors(m_prev_out, spans)
            next_states = [
                LoopedCoreState(
                    anchor=st.anchor,
                    m0=m0_p,
                    m_prev=new_p,
                    m_penult=prev_p,
                    prev_m_before=prev_p,
                )
                for st, m0_p, prev_p, new_p in zip(
                    states, m0_parts, m_prev_parts, out_parts, strict=True
                )
            ]
            _save_span_states(step, spans, next_states)
            return m_prev_out

        if step.op is LoopOp.CODA:
            states = _pop_span_states(step, spans)
            m0 = _cat_span_tensors([st.m0 for st in states if st.m0 is not None])
            m_prev = _cat_span_tensors([st.m_prev for st in states if st.m_prev is not None])
            m_penult = _cat_span_tensors([st.m_penult for st in states if st.m_penult is not None])
            hidden_states = self._apply_loopcd(m_prev, m0, m_penult, thinking_mask=thinking_mask)
            return self._run_coda(positions, hidden_states)

        raise ValueError(f"Unsupported loop op: {step.op!r}")

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
        thinking_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        step = loop_execution.get()
        if step is not None:
            return self._run_step(
                step,
                input_ids,
                positions,
                inputs_embeds,
                thinking_mask,
                query_start_loc,
                ngram_context,
                deepstack_input_embeds,
            )

        T = self.loop_cfg.num_passes
        if T <= 1:
            return super().forward(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                deepstack_input_embeds=deepstack_input_embeds,
            )

        streams = self._prepare_prelude_streams(input_ids, inputs_embeds)
        anchor = self._run_prelude(
            positions,
            streams,
            input_ids,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
        )
        m0 = self._run_core_pass0(positions, anchor)
        m_prev = m0
        m_penult = m0
        prev_m_before = m0
        for p in range(1, T):
            prev_delta_ref = prev_m_before
            m_penult = m_prev
            prev_m_before = m_prev
            m_prev = self._run_extra_pass(
                p, positions, anchor, m_prev, prev_m_before=prev_delta_ref
            )

        hidden_states = self._apply_loopcd(m_prev, m0, m_penult, thinking_mask=thinking_mask)
        return self._run_coda(positions, hidden_states)


class LoopedQwen4ExpForCausalLM(Qwen4ExpForCausalLMBase):
    """Text CausalLM wrapper exposing RLT Prelude/Core/Coda loop steps for Qwen4Exp."""

    rlt_loop_ops = True
    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={"model.language_model.": "model."})
    model: LoopedQwen4ExpModel

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config: Any = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.quant_config = vllm_config.quant_config
        self.config = config
        self.scheduler_config = vllm_config.scheduler_config
        self.model = LoopedQwen4ExpModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head: ParallelLMHead | PPMissingLayer
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors
        if hasattr(self, "set_moe_parameters"):
            self.set_moe_parameters(self.model.layers)
        vq4 = _vq4_rt if _vq4_rt is not None else _resolve_vq4_impl_module()
        enable_ll_gemm = getattr(vq4, "enable_qwen4_exp_low_latency_gemm", None)
        if callable(enable_ll_gemm):
            enable_ll_gemm(self, self.model_config.dtype)
        warmup_hc = getattr(vq4, "request_hc_down_silu_warmup", None)
        if callable(warmup_hc) and self.model_config.dtype == torch.bfloat16:
            comp_cfg = getattr(vllm_config, "compilation_config", None)
            warmup_hc(
                getattr(comp_cfg, "cudagraph_capture_sizes", None) or (),
                config.hc_lowrank,
                config.hc_count,
                config.hidden_size * config.hc_count,
            )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        vq4 = _vq4_rt if _vq4_rt is not None else _resolve_vq4_impl_module()
        ignored_sfx = list(getattr(vq4, "_QWEN4_EXP_IGNORED_MISSING_SUFFIXES", ()))
        mapper = self.hf_to_vllm_mapper | WeightsMapper(orig_to_new_substr={"mtp.": None})
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=ignored_sfx if ignored_sfx else None,
        )
        loaded = loader.load_weights(weights, mapper=mapper)
        _propagate_loop_pass_kv_scales(
            self.model.layers,
            self.model.loop_pass_layers,
            self.model.loop_cfg.core_start,
            self.model.loop_cfg.core_end,
        )
        self.model.load_loop_adapters()
        for name, _ in self.named_parameters():
            if name not in loaded:
                cand = name.replace(".base.", ".")
                cand = re.sub(r"\.loop_pass_[a-z]+\.layers\.", ".layers.", cand)
                if cand in loaded:
                    loaded.add(name)
        return loaded

    @property
    def loop_cfg(self) -> LoopedQwenConfig:
        return self.model.loop_cfg

    def set_loop_cd_omega(self, omega: float) -> float:
        val = float(omega)
        if not math.isfinite(val):
            raise ValueError(f"omega must be finite, got {omega!r}")
        self.model.loop_cfg.loop_cd_omega = val
        self.model.cd_omega_buf.fill_(val)
        return val

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        fwd_kw = dict(kwargs)
        thinking_mask = cast(torch.Tensor | None, fwd_kw.pop("thinking_mask", None))
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            thinking_mask=thinking_mask,
            **cast(dict[str, Any], fwd_kw),
        )


class LoopedQwen4ExpForConditionalGeneration(Qwen4ExpForConditionalGenerationBase):
    """Multimodal VLM wrapper delegating text backbone to LoopedQwen4ExpForCausalLM."""

    rlt_loop_ops = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        vq4 = _vq4_rt if _vq4_rt is not None else _resolve_vq4_impl_module()
        had_causal = hasattr(vq4, "Qwen4ExpForCausalLM")
        orig_causal = getattr(vq4, "Qwen4ExpForCausalLM", None)
        orig_model = getattr(vq4, "Qwen4ExpModel")
        setattr(vq4, "Qwen4ExpForCausalLM", LoopedQwen4ExpForCausalLM)
        setattr(vq4, "Qwen4ExpModel", LoopedQwen4ExpModel)
        try:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        finally:
            setattr(vq4, "Qwen4ExpModel", orig_model)
            if had_causal:
                setattr(vq4, "Qwen4ExpForCausalLM", orig_causal)

        if not isinstance(getattr(self, "language_model", None), LoopedQwen4ExpForCausalLM):
            with self._mark_language_model(vllm_config):
                cast(Any, self).language_model = LoopedQwen4ExpForCausalLM(
                    vllm_config=vllm_config,
                    prefix=maybe_prefix(prefix, "language_model"),
                )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

    @property
    def loop_cfg(self) -> LoopedQwenConfig:
        lm = cast(LoopedQwen4ExpForCausalLM, self.language_model)
        return lm.model.loop_cfg

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        lm = cast(LoopedQwen4ExpForCausalLM, self.language_model)
        _propagate_loop_pass_kv_scales(
            lm.model.layers,
            lm.model.loop_pass_layers,
            lm.model.loop_cfg.core_start,
            lm.model.loop_cfg.core_end,
        )
        lm.model.load_loop_adapters()
        for name, _ in self.named_parameters():
            if name not in loaded:
                cand = name.replace(".base.", ".")
                cand = re.sub(r"\.loop_pass_[a-z]+\.layers\.", ".layers.", cand)
                if cand in loaded:
                    loaded.add(name)
        return loaded

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | IntermediateTensors:
        step = loop_execution.get()
        if (step is not None and step.op in (LoopOp.CORE, LoopOp.CODA)) or getattr(
            super(), "forward", None
        ) is nn.Module.forward:
            return self.language_model(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
            )
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
