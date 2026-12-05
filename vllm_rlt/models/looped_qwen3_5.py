"""Looped Qwen3.5 / Qwen3.8-27B model adapter for vllm-rlt (fixed-depth eager)."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.models import qwen3_5 as _qwen3_5
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, maybe_prefix
from vllm.sequence import IntermediateTensors

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.looped_qwen_layers import (
    DEFAULT_CODA_LORA_LAYERS,
    DEFAULT_CORE_END,
    DEFAULT_CORE_START,
    LoopedCoreState,
    PreFoldedCrossPassMixer,
    PreFoldedWorkspaceEntry,
    SlicedLoRALinear,
    fold_lora_pair,
    load_ckpt_metadata_json,
    outlier_guarded_loopcd_hidden,
    resolve_adapter_checkpoint,
    resolve_looped_qwen_config,
    zero_loop_modules,
)
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

Qwen3_5DecoderLayer = _qwen3_5.Qwen3_5DecoderLayer
Qwen3_5Model = _qwen3_5.Qwen3_5Model
Qwen3_5ForCausalLMBase = getattr(
    _qwen3_5,
    "Qwen3_5ForCausalLM",
    getattr(_qwen3_5, "Qwen3_5ForCausalLMBase", None),
)
Qwen3_5ForConditionalGeneration = _qwen3_5.Qwen3_5ForConditionalGeneration

logger = init_logger(__name__)

# Source: Qwen3.5 GQA output gate multiplier when attention output gate is enabled.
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


def _build_decoder_layer(
    vllm_config: VllmConfig, *, layer_type: str, prefix: str
) -> Qwen3_5DecoderLayer:
    """Instantiate an upstream ``Qwen3_5DecoderLayer`` with an isolated cache prefix."""
    params = inspect.signature(Qwen3_5DecoderLayer.__init__).parameters
    kwargs: dict[str, Any] = {"prefix": prefix}
    if "layer_type" in params:
        kwargs["layer_type"] = layer_type
    return Qwen3_5DecoderLayer(vllm_config, **kwargs)


def _share_layer_base_modules(
    dst_layer: Qwen3_5DecoderLayer, src_layer: Qwen3_5DecoderLayer
) -> None:
    """Share frozen weight-bearing submodules of ``src_layer`` into ``dst_layer`` by reference.

    Extra core passes keep distinct ``Attention`` / ``QwenGatedDeltaNetAttention``
    wrappers and distinct prefixes for independent KV + GDN caches while sharing
    underlying projection weights with pass 0.
    """
    dst_layer.input_layernorm = src_layer.input_layernorm
    dst_layer.post_attention_layernorm = src_layer.post_attention_layernorm

    dst_layer.mlp.gate_up_proj = src_layer.mlp.gate_up_proj
    dst_layer.mlp.down_proj = src_layer.mlp.down_proj

    if getattr(dst_layer, "layer_type", None) == "linear_attention":
        dst_la = dst_layer.linear_attn
        src_la = src_layer.linear_attn
        for attr in (
            "in_proj_qkvz",
            "in_proj_ba",
            "out_proj",
            "conv1d",
            "A_log",
            "dt_bias",
            "norm",
        ):
            setattr(dst_la, attr, getattr(src_la, attr))
    else:
        dst_sa = dst_layer.self_attn
        src_sa = src_layer.self_attn
        for attr in ("qkv_proj", "o_proj", "q_norm", "k_norm", "rotary_emb"):
            setattr(dst_sa, attr, getattr(src_sa, attr))


@torch.no_grad()
def _propagate_loop_pass_kv_scales(
    base_layers: nn.ModuleList,
    loop_pass_layers: nn.ModuleList,
    core_start: int,
    core_end: int,
) -> None:
    """Copy calibrated KV/Q scale scalars from pass-0 attention modules into extra passes."""
    for pass_layers in loop_pass_layers:
        for i in range(core_end - core_start):
            src_layer = base_layers[core_start + i]
            dst_layer = pass_layers[i]
            if getattr(src_layer, "layer_type", None) == "linear_attention":
                continue
            src_attn = getattr(src_layer.self_attn, "attn", None)
            dst_attn = getattr(dst_layer.self_attn, "attn", None)
            if src_attn is None or dst_attn is None:
                continue
            for attr in _KV_SCALE_ATTRS:
                src_val = getattr(src_attn, attr, None)
                dst_val = getattr(dst_attn, attr, None)
                if src_val is None:
                    continue
                if isinstance(src_val, torch.Tensor) and isinstance(dst_val, torch.Tensor):
                    dst_val.copy_(src_val)
                elif isinstance(src_val, (int, float)) and isinstance(dst_val, (int, float)):
                    setattr(dst_attn, attr, src_val)


def _plan_layer_loras(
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
    """Validate and stage pre-folded ``SlicedLoRALinear`` updates before mutation."""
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
        owner: nn.Module,
        attr: str,
        slices: list[tuple[int, int, torch.Tensor, torch.Tensor]],
    ) -> None:
        mod = getattr(owner, attr)
        if isinstance(mod, SlicedLoRALinear):
            mod.validate_slices(slices, allow_partial=True)
            commits.append(lambda m=mod, s=slices: m.update_slices_(s, allow_partial=True))
            return
        if not allow_new_wrappers:
            raise RuntimeError("Cannot expand SlicedLoRALinear topology during adapter hot-reload.")
        SlicedLoRALinear.validate_base_slices(mod, slices)
        commits.append(
            lambda o=owner, a=attr, m=mod, s=slices: setattr(
                o, a, SlicedLoRALinear(m, s, fp32_eval=fp32_eval)
            )
        )

    if getattr(layer, "layer_type", None) == "linear_attention":
        la = layer.linear_attn
        key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        val_dim = config.linear_num_value_heads * config.linear_value_head_dim
        qkv_dim = key_dim + key_dim + val_dim
        num_v_heads = config.linear_num_value_heads

        pair = _fold("linear_attn.in_proj_qkv")
        if pair is not None:
            _stage(la, "in_proj_qkvz", [(0, qkv_dim, pair[0], pair[1])])
            n_attached += 1

        ba_slices: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
        pb = _fold("linear_attn.in_proj_b")
        if pb is not None:
            ba_slices.append((0, num_v_heads, pb[0], pb[1]))
        pa = _fold("linear_attn.in_proj_a")
        if pa is not None:
            ba_slices.append((num_v_heads, 2 * num_v_heads, pa[0], pa[1]))
        if ba_slices:
            _stage(la, "in_proj_ba", ba_slices)
            n_attached += len(ba_slices)

        po = _fold("linear_attn.out_proj")
        if po is not None:
            _stage(la, "out_proj", [(0, config.hidden_size, po[0], po[1])])
            n_attached += 1
    else:
        sa = layer.self_attn
        q_mult = _ATTN_OUTPUT_GATE_MULT if getattr(config, "attn_output_gate", True) else 1
        q_dim = config.num_attention_heads * config.head_dim * q_mult
        kv_dim = config.num_key_value_heads * config.head_dim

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
        if qkv_slices:
            _stage(sa, "qkv_proj", qkv_slices)
            n_attached += len(qkv_slices)

        po = _fold("self_attn.o_proj")
        if po is not None:
            _stage(sa, "o_proj", [(0, config.hidden_size, po[0], po[1])])
            n_attached += 1

    inter = config.intermediate_size
    pu = _fold("mlp.up_proj")
    if pu is not None:
        _stage(layer.mlp, "gate_up_proj", [(inter, 2 * inter, pu[0], pu[1])])
        n_attached += 1

    pd = _fold("mlp.down_proj")
    if pd is not None:
        _stage(layer.mlp, "down_proj", [(0, config.hidden_size, pd[0], pd[1])])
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


class LoopedQwen3_5Model(Qwen3_5Model):
    """Recurrent Qwen3.5 backbone supporting both eager full passes and RLT step execution."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("LoopedQwen3_5Model currently requires tensor_parallel_size == 1")
        if get_pp_group().world_size != 1:
            raise ValueError("LoopedQwen3_5Model currently requires pipeline_parallel_size == 1")

        self.loop_cfg = resolve_looped_qwen_config(
            vllm_config,
            default_core_start=DEFAULT_CORE_START,
            default_core_end=DEFAULT_CORE_END,
            default_coda_lora_layers=DEFAULT_CODA_LORA_LAYERS,
        )
        self._init_loop_cfg = replace(self.loop_cfg)
        n_layers = len(self.layers)
        if not (0 <= self.loop_cfg.core_start <= self.loop_cfg.core_end <= n_layers):
            raise ValueError(
                f"Invalid core slice [{self.loop_cfg.core_start}, {self.loop_cfg.core_end}) "
                f"for {n_layers} layers"
            )

        T = self.loop_cfg.num_passes
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        hidden = self.config.hidden_size

        self.loop_pass_layers = nn.ModuleList()
        self.workspace_entries = nn.ModuleList()
        self.cross_pass_mixers = nn.ModuleList()
        self.register_buffer("cd_omega_buf", torch.zeros(1, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "cd_thinking_buf",
            torch.tensor([1.0 if self.loop_cfg.loop_cd_thinking else 0.0], dtype=torch.float32),
            persistent=False,
        )

        if T > 1:
            layer_types = getattr(self.config, "layer_types", None)
            for p in range(1, T):
                # Use alphabetic pass tags before `.layers.{lid}` so layer-index parsing stays lid.
                pass_tag = chr(ord("a") + p)
                pass_layers = nn.ModuleList()
                pass_mixers = nn.ModuleList()
                for i in range(ce - cs):
                    lid = cs + i
                    layer_type = (
                        layer_types[lid]
                        if layer_types is not None
                        else getattr(self.layers[lid], "layer_type", "full_attention")
                    )
                    extra_prefix = maybe_prefix(prefix, f"loop_pass_{pass_tag}.layers.{lid}")
                    extra_layer = _build_decoder_layer(
                        vllm_config,
                        layer_type=layer_type,
                        prefix=extra_prefix,
                    )
                    _share_layer_base_modules(extra_layer, self.layers[lid])
                    pass_layers.append(extra_layer)
                    pass_mixers.append(PreFoldedCrossPassMixer(hidden, self.loop_cfg.mixer_rank))
                self.loop_pass_layers.append(pass_layers)
                self.workspace_entries.append(
                    PreFoldedWorkspaceEntry(hidden, self.loop_cfg.entry_rank)
                )
                self.cross_pass_mixers.append(pass_mixers)

        self._loop_adapters_loaded = False
        self._loras_topology_frozen = False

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
            self.workspace_entries,
            self.cross_pass_mixers,
            self.loop_pass_layers,
            self.layers[base_lora_start : ce + n_coda],
        )

    def load_loop_adapters(self, ckpt_override: str | None = None) -> None:
        """Load adapter safetensors checkpoint or initialize adapters to zero-identity."""
        if self.loop_cfg.num_passes <= 1 and not self.loop_cfg.control_t1:
            return
        if self._loop_adapters_loaded and ckpt_override is None:
            return
        target_ckpt = (
            resolve_adapter_checkpoint(ckpt_override)
            if ckpt_override is not None
            else self.loop_cfg.ckpt_path
        )
        dev = self.embed_tokens.weight.device
        dtype = self.embed_tokens.weight.dtype

        if not target_ckpt:
            self._zero_all_adapters()
            if ckpt_override is not None:
                self.loop_cfg = replace(
                    self._init_loop_cfg,
                    ckpt_path=None,
                    loop_cd_omega=0.0,
                    control_t1=self.loop_cfg.control_t1,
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

        staged_we: list[tuple[PreFoldedWorkspaceEntry, dict[str, torch.Tensor]]] = []
        staged_mx: list[tuple[PreFoldedCrossPassMixer, dict[str, torch.Tensor]]] = []
        lora_commits: list[Callable[[], None]] = []

        for p in range(1, T):
            p_idx = p - 1
            rem_idx = T - 1 - p
            we = self.workspace_entries[p - 1]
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
            for i in range(ce - cs):
                mx = self.cross_pass_mixers[p - 1][i]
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
                _, commits = _plan_layer_loras(
                    self.loop_pass_layers[p - 1][i],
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
            lid = ce + j
            _, commits = _plan_layer_loras(
                self.layers[lid],
                tensors,
                key_prefix=f"coda_layers.{lid}",
                lora_alpha=staged_cfg.lora_alpha,
                p_idx=None,
                rem_idx=None,
                per_pass=False,
                fp32_eval=staged_cfg.fp32_lora_eval,
                dtype=dtype,
                device=dev,
                config=self.config,
                allow_new_wrappers=allow_new,
            )
            lora_commits.extend(commits)

        self._zero_all_adapters()
        for we, staged in staged_we:
            we.commit_staged(staged, dev=dev)
        for mx, staged in staged_mx:
            mx.commit_staged(staged, dev=dev)
        for commit in lora_commits:
            commit()

        self.loop_cfg = staged_cfg
        self._sync_cd_buffers(dev)
        self._loras_topology_frozen = True
        self._loop_adapters_loaded = True

    def _run_layer_range(
        self,
        start: int,
        end: int,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        for lid in range(start, end):
            hidden_states, residual = self.layers[lid](
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
        return hidden_states, residual

    def _run_extra_pass(
        self,
        pass_idx: int,
        positions: torch.Tensor,
        anchor: torch.Tensor,
        m_prev: torch.Tensor,
    ) -> torch.Tensor:
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        x = self.workspace_entries[pass_idx - 1](anchor, m_prev)
        pass_layers = self.loop_pass_layers[pass_idx - 1]
        pass_mixers = self.cross_pass_mixers[pass_idx - 1]
        for i in range(ce - cs):
            x = pass_mixers[i](x, m_prev)
            h_out, res_out = pass_layers[i](
                positions=positions,
                hidden_states=x,
                residual=None,
            )
            x = h_out if res_out is None else h_out + res_out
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

    def _run_step(
        self,
        step: LoopExecution,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        thinking_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        spans = step.ordered_spans or step.spans
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end

        if step.op is LoopOp.PRELUDE:
            hidden_states = (
                inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
            )
            hidden_states, residual = self._run_layer_range(0, cs, positions, hidden_states, None)
            anchor = hidden_states if residual is None else hidden_states + residual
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
                hidden_states, residual = self._run_layer_range(cs, ce, positions, anchor, None)
                m0 = hidden_states if residual is None else hidden_states + residual
                m0_parts = _slice_span_tensors(m0, spans)
                next_states = [
                    LoopedCoreState(anchor=st.anchor, m0=part, m_prev=part, m_penult=part)
                    for st, part in zip(states, m0_parts, strict=True)
                ]
                _save_span_states(step, spans, next_states)
                return m0

            anchor = _cat_span_tensors([st.anchor for st in states])
            m_prev_parts: list[torch.Tensor] = []
            m0_parts = []
            for st in states:
                if st.m_prev is None or st.m0 is None:
                    raise RuntimeError("Missing pass-0 core tensors prior to depth > 0")
                m_prev_parts.append(st.m_prev)
                m0_parts.append(st.m0)
            m_prev_in = _cat_span_tensors(m_prev_parts)
            m_prev_out = self._run_extra_pass(depth, positions, anchor, m_prev_in)
            out_parts = _slice_span_tensors(m_prev_out, spans)
            next_states = [
                LoopedCoreState(anchor=st.anchor, m0=m0_p, m_prev=new_p, m_penult=prev_p)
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
            hidden_states, residual = self._run_layer_range(
                ce, len(self.layers), positions, hidden_states, None
            )
            hidden_states, _ = self.norm(hidden_states, residual)
            return hidden_states

        raise ValueError(f"Unsupported loop op: {step.op!r}")

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        thinking_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        step = loop_execution.get()
        if step is not None:
            return self._run_step(step, input_ids, positions, inputs_embeds, thinking_mask)

        T = self.loop_cfg.num_passes
        if T <= 1:
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)

        hidden_states = (
            inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        )
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end

        hidden_states, residual = self._run_layer_range(0, cs, positions, hidden_states, None)
        anchor = hidden_states if residual is None else hidden_states + residual

        hidden_states, residual = self._run_layer_range(cs, ce, positions, anchor, None)
        m0 = hidden_states if residual is None else hidden_states + residual
        m_prev = m0
        m_penult = m0

        for p in range(1, T):
            m_penult = m_prev
            m_prev = self._run_extra_pass(p, positions, anchor, m_prev)

        hidden_states = self._apply_loopcd(m_prev, m0, m_penult, thinking_mask=thinking_mask)
        hidden_states, residual = self._run_layer_range(
            ce, len(self.layers), positions, hidden_states, None
        )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class LoopedQwen3_5ForCausalLM(Qwen3_5ForCausalLMBase):
    """Text-only Looped Qwen3.5 / Qwen3.8-27B CausalLM registered in vllm-rlt."""

    rlt_loop_ops = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.": "model.",
            "model.visual.": None,
            "visual.": None,
            "mtp.": None,
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.scheduler_config = vllm_config.scheduler_config
        self.quant_config = vllm_config.quant_config
        self.config = config

        self.model = LoopedQwen3_5Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)

        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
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

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        thinking_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if loop_execution.get() is None and self.model.loop_cfg.num_passes <= 1:
            return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            thinking_mask=thinking_mask,
        )


class LoopedQwen3_5ForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """Multimodal Looped Qwen3.5 wrapper delegating text backbone to LoopedQwen3_5ForCausalLM."""

    rlt_loop_ops = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
        from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer
        from vllm.tokenizers.registry import cached_tokenizer_from_config

        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.get_multimodal_config()

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self.is_multimodal_pruning_enabled = multimodal_config.is_multimodal_pruning_enabled()
        self.video_pruning_rate = self.multimodal_config.video_pruning_rate
        self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)

        vision_cfg = getattr(config, "vision_config", None)
        if vision_cfg is not None:
            self.use_deepstack = hasattr(vision_cfg, "deepstack_visual_indexes")
            self.deepstack_num_level = (
                len(vision_cfg.deepstack_visual_indexes) if self.use_deepstack else 0
            )
            self.visual_dim = vision_cfg.out_hidden_size
            self.multiscale_dim = self.visual_dim * self.deepstack_num_level

            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.visual = Qwen3_VisionTransformer(
                    vision_cfg,
                    norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                    quant_config=quant_config,
                    input_norm=build_mm_input_norm(self.model_config),
                    prefix=maybe_prefix(prefix, "visual"),
                )
        else:
            self.visual = None

        with self._mark_language_model(vllm_config):
            self.language_model = LoopedQwen3_5ForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | IntermediateTensors:
        step = loop_execution.get()
        mm_keys = (
            "pixel_values",
            "pixel_values_videos",
            "image_grid_thw",
            "video_grid_thw",
        )
        if (
            (step is None or step.op is LoopOp.PRELUDE)
            and self.visual is not None
            and inputs_embeds is None
            and input_ids is not None
            and any(k in kwargs for k in mm_keys)
        ):
            return super().forward(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )
        return self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )
