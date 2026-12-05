"""CPU unit tests and real-vLLM checks for Looped Qwen4Exp plugin skeleton."""

from __future__ import annotations

import importlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import safetensors.torch as st_torch
import torch
from torch import nn

from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.models.looped_qwen_layers import (
    HCPreFoldedCrossPassMixer,
    HCPreFoldedWorkspaceEntry,
    LoopedCoreState,
    SlicedLoRALinear,
    resolve_looped_qwen_config,
)
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution


def _make_qwen4_vllm_config(
    *,
    hidden_size: int = 8,
    hc_count: int = 4,
    hc_lowrank: int = 8,
    intermediate_size: int = 16,
    shared_expert_intermediate_size: int = 8,
    num_hidden_layers: int = 4,
    num_experts: int = 4,
    num_experts_per_tok: int = 2,
    num_attention_heads: int = 2,
    num_key_value_heads: int = 1,
    head_dim: int = 4,
    linear_num_key_heads: int = 2,
    linear_key_head_dim: int = 4,
    linear_num_value_heads: int = 2,
    linear_value_head_dim: int = 4,
    ple_layer_ids: list[int] | None = None,
    layer_types: list[str] | None = None,
    looped_qwen: dict | None = None,
    vocab_size: int = 32,
):
    if layer_types is None:
        layer_types = [
            "linear_attention" if (i % 4 != 3) else "indexed_attention"
            for i in range(num_hidden_layers)
        ]
    hf_text_config = SimpleNamespace(
        model_type="qwen4_exp_text",
        hidden_size=hidden_size,
        hc_count=hc_count,
        hc_lowrank=hc_lowrank,
        intermediate_size=intermediate_size,
        moe_intermediate_size=intermediate_size,
        shared_expert_intermediate_size=shared_expert_intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        attn_output_gate=True,
        linear_num_key_heads=linear_num_key_heads,
        linear_key_head_dim=linear_key_head_dim,
        linear_num_value_heads=linear_num_value_heads,
        linear_value_head_dim=linear_value_head_dim,
        ple_layer_ids=list(ple_layer_ids or []),
        layer_types=layer_types,
        vocab_size=vocab_size,
        tie_word_embeddings=False,
        rms_norm_eps=1e-6,
        looped_qwen=looped_qwen,
    )
    hf_config = SimpleNamespace(
        model_type="qwen4_exp",
        text_config=hf_text_config,
        looped_qwen=looped_qwen,
        vision_config=None,
    )
    mm_cfg = SimpleNamespace(
        language_model_only=True,
        mm_encoder_tp_mode="weights",
        video_pruning_rate=0.0,
        is_multimodal_pruning_enabled=lambda: False,
    )
    model_config = SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=hf_text_config,
        dtype=torch.float32,
        multimodal_config=mm_cfg,
        get_multimodal_config=lambda: mm_cfg,
    )
    return SimpleNamespace(
        model_config=model_config,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=None, static_all_moe_layers=[]),
        parallel_config=SimpleNamespace(eplb_config=SimpleNamespace(num_redundant_experts=0)),
        quant_config=None,
    )


def _install_fake_qwen4_vllm(monkeypatch: pytest.MonkeyPatch):
    """Install lightweight vLLM + Qwen4Exp stubs when running without an installed vllm."""
    registered: dict[str, str] = {}

    class _FakeGatedResidual(nn.Module):
        def __init__(self, hidden: int, hc_count: int, *, use_combine: bool = True) -> None:
            super().__init__()
            self.hc_count = hc_count
            self.hidden = hidden
            self.hc_hidden = hidden * hc_count
            self.use_combine = use_combine
            self.mix_proj = nn.Linear(self.hc_hidden, hidden, bias=False)
            self.gate = nn.Parameter(torch.full((self.hc_hidden,), 0.1))

        def combine(
            self,
            hidden_states: torch.Tensor,
            block_output: torch.Tensor | None,
            injection: torch.Tensor | None,
        ) -> torch.Tensor:
            if block_output is None:
                return hidden_states
            repeated = block_output.repeat(1, self.hc_count)
            scale = 1.0 if injection is None else (1.0 + injection)
            return hidden_states + repeated * scale

        def mix(
            self, hidden_states: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            block_input = self.mix_proj(hidden_states)
            injection = torch.sigmoid(self.gate[:1]).expand(hidden_states.shape[0], self.hc_hidden)
            return hidden_states, block_input, injection

        def combine_and_mix(
            self,
            hidden_states: torch.Tensor,
            block_output: torch.Tensor | None,
            injection: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            combined = self.combine(hidden_states, block_output, injection)
            if not self.use_combine:
                single = self.mix_proj(combined)
                return combined, single, combined
            return self.mix(combined)

    class _FakeMoERunner(nn.Module):
        def __init__(self, num_experts: int, hidden: int, inter: int, layer_name: str) -> None:
            super().__init__()
            self.layer_name = layer_name
            self.routed_experts = nn.Parameter(torch.randn(num_experts, inter, hidden) * 0.02)
            self.gate = None

        def forward(self, x: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
            top = torch.softmax(scores, dim=-1).mean(dim=-1, keepdim=True)
            return x * (1.0 + 0.05 * top)

    class _FakeSharedExpert(nn.Module):
        def __init__(self, hidden: int, se_inter: int) -> None:
            super().__init__()
            self.gate_up_proj = nn.Linear(hidden, 2 * se_inter, bias=False)
            self.down_proj = nn.Linear(se_inter, hidden, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            gu = self.gate_up_proj(x)
            gate, up = gu.chunk(2, dim=-1)
            return self.down_proj(torch.relu(gate) * up)

    class _FakeSparseMoeBlock(nn.Module):
        def __init__(self, cfg, prefix: str) -> None:
            super().__init__()
            self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
            self.experts = _FakeMoERunner(
                cfg.num_experts, cfg.hidden_size, cfg.intermediate_size, f"{prefix}.experts"
            )
            self.experts.gate = self.gate
            self.shared_expert_gate = nn.Linear(cfg.hidden_size, 1, bias=False)
            self.shared_expert = _FakeSharedExpert(
                cfg.hidden_size, cfg.shared_expert_intermediate_size
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            scores = self.gate(x)
            routed = self.experts(x, scores)
            shared = self.shared_expert(x) * torch.sigmoid(self.shared_expert_gate(x))
            return routed + shared

    class _FakeLinearAttn(nn.Module):
        def __init__(self, cfg, prefix: str) -> None:
            super().__init__()
            self.prefix = prefix
            key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
            val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
            qkvz_dim = 2 * key_dim + 2 * val_dim
            ba_dim = 2 * cfg.linear_num_value_heads
            self.in_proj_qkvz = nn.Linear(cfg.hidden_size, qkvz_dim, bias=False)
            self.in_proj_ba = nn.Linear(cfg.hidden_size, ba_dim, bias=False)
            self.out_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.conv1d = nn.Conv1d(qkvz_dim, qkvz_dim, kernel_size=1)
            self.A_log = nn.Parameter(torch.zeros(cfg.linear_num_value_heads))
            self.dt_bias = nn.Parameter(torch.zeros(cfg.linear_num_value_heads))
            self.norm = nn.LayerNorm(cfg.hidden_size)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            qkvz = self.in_proj_qkvz(hidden_states)
            ba = self.in_proj_ba(hidden_states)
            mixed = qkvz[..., : hidden_states.shape[-1]] + 0.05 * ba.sum(dim=-1, keepdim=True)
            return self.out_proj(mixed)

    class _FakeQSAIndexer(nn.Module):
        def __init__(self, cfg, prefix: str) -> None:
            super().__init__()
            self.prefix = prefix
            self.index_qk_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.q_layernorm = nn.LayerNorm(cfg.hidden_size)
            self.k_layernorm = nn.LayerNorm(cfg.hidden_size)
            self.rotary_emb = nn.Identity()

    class _FakeSelfAttn(nn.Module):
        def __init__(self, cfg, prefix: str) -> None:
            super().__init__()
            self.prefix = prefix
            q_dim = cfg.num_attention_heads * cfg.head_dim * 2
            kv_dim = cfg.num_key_value_heads * cfg.head_dim
            self.qkv_proj = nn.Linear(cfg.hidden_size, q_dim + 2 * kv_dim, bias=False)
            self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.q_norm = nn.LayerNorm(cfg.head_dim)
            self.k_norm = nn.LayerNorm(cfg.head_dim)
            self.rotary_emb = nn.Identity()
            self.indexer = _FakeQSAIndexer(cfg, f"{prefix}.indexer")
            self.attn = SimpleNamespace(
                prefix=f"{prefix}.attn",
                k_scale=torch.tensor(1.0),
                v_scale=torch.tensor(1.0),
            )

        def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
            qkv = self.qkv_proj(hidden_states)
            idx_gate = torch.tanh(
                self.indexer.index_qk_proj(hidden_states).mean(dim=-1, keepdim=True)
            )
            return self.o_proj(qkv[..., : hidden_states.shape[-1]] + 0.05 * idx_gate)

    class _FakeQwen4ExpDecoderLayer(nn.Module):
        def __init__(
            self,
            vllm_config,
            *,
            layer_type: str,
            prefix: str = "",
            topk_indices_buffer=None,
        ) -> None:
            super().__init__()
            cfg = vllm_config.model_config.hf_text_config
            self.layer_type = layer_type
            self.prefix = prefix
            self.topk_indices_buffer = topk_indices_buffer
            parts = prefix.split(".")
            self.layer_idx = int(parts[-1]) if parts and parts[-1].isdigit() else 0
            self.ple = (
                nn.Embedding(cfg.vocab_size, cfg.hidden_size * cfg.hc_count)
                if (self.layer_idx + 1) in (cfg.ple_layer_ids or [])
                else None
            )
            if layer_type == "linear_attention":
                self.linear_attn = _FakeLinearAttn(cfg, f"{prefix}.linear_attn")
            else:
                self.self_attn = _FakeSelfAttn(cfg, f"{prefix}.self_attn")
            self.mlp = _FakeSparseMoeBlock(cfg, f"{prefix}.mlp")
            self.attn_hyper_connection = _FakeGatedResidual(cfg.hidden_size, cfg.hc_count)
            self.mlp_hyper_connection = _FakeGatedResidual(cfg.hidden_size, cfg.hc_count)

        def forward(
            self,
            hidden_states: torch.Tensor,
            prev_block_output: torch.Tensor | None,
            prev_injection: torch.Tensor | None,
            positions: torch.Tensor,
            *,
            input_ids: torch.Tensor | None,
            query_start_loc: torch.Tensor | None,
            ngram_context: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if self.ple is not None:
                if prev_block_output is not None:
                    hidden_states = self.attn_hyper_connection.combine(
                        hidden_states, prev_block_output, prev_injection
                    )
                    prev_block_output = prev_injection = None
                if input_ids is not None:
                    hidden_states = hidden_states + 0.05 * self.ple(input_ids)
            if prev_block_output is not None:
                hidden_states, block_input, injection = self.attn_hyper_connection.combine_and_mix(
                    hidden_states, prev_block_output, prev_injection
                )
            else:
                hidden_states, block_input, injection = self.attn_hyper_connection.mix(
                    hidden_states
                )
            if self.layer_type == "linear_attention":
                attn_out = self.linear_attn(block_input)
            else:
                attn_out = self.self_attn(block_input, positions)
            hidden_states, mlp_in, injection = self.mlp_hyper_connection.combine_and_mix(
                hidden_states, attn_out, injection
            )
            return hidden_states, self.mlp(mlp_in), injection

    class _FakeQwen4ExpModel(nn.Module):
        def __init__(self, *, vllm_config, prefix: str = "") -> None:
            super().__init__()
            cfg = vllm_config.model_config.hf_text_config
            self.config = cfg
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.topk_indices_buffer = torch.empty(1, dtype=torch.int32)
            self.layers = nn.ModuleList(
                [
                    _FakeQwen4ExpDecoderLayer(
                        vllm_config,
                        layer_type=cfg.layer_types[i],
                        prefix=f"{prefix}.layers.{i}" if prefix else f"layers.{i}",
                        topk_indices_buffer=self.topk_indices_buffer,
                    )
                    for i in range(cfg.num_hidden_layers)
                ]
            )
            self.hyper_connection_mixer = _FakeGatedResidual(
                cfg.hidden_size, cfg.hc_count, use_combine=False
            )

        def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.embed_tokens(input_ids)

        def make_empty_intermediate_tensors(self, *args, **kwargs):
            return None

        def forward(
            self,
            input_ids: torch.Tensor | None,
            positions: torch.Tensor,
            intermediate_tensors=None,
            inputs_embeds: torch.Tensor | None = None,
            query_start_loc=None,
            ngram_context=None,
            deepstack_input_embeds=None,
        ) -> torch.Tensor:
            h = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
            h = torch.cat([h] * self.config.hc_count, dim=-1)
            bo = inj = None
            for lyr in self.layers:
                h, bo, inj = lyr(
                    hidden_states=h,
                    prev_block_output=bo,
                    prev_injection=inj,
                    positions=positions,
                    input_ids=input_ids,
                    query_start_loc=query_start_loc,
                    ngram_context=ngram_context,
                )
            _, single, _ = self.hyper_connection_mixer.combine_and_mix(h, bo, inj)
            return single

    class _FakeQwen4ExpForCausalLM(nn.Module):
        hf_to_vllm_mapper = SimpleNamespace(orig_to_new_prefix={"model.language_model.": "model."})

        def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.lm_head(hidden_states)

    class _FakeQwen4ExpForConditionalGeneration(nn.Module):
        def __init__(self, *, vllm_config, prefix: str = "model") -> None:
            super().__init__()
            self.language_model = _vq4_nv_model.Qwen4ExpForCausalLM(
                vllm_config=vllm_config,
                prefix=f"{prefix}.language_model" if prefix else "language_model",
            )
            self.make_empty_intermediate_tensors = (
                self.language_model.make_empty_intermediate_tensors
            )

        @contextmanager
        def _mark_language_model(self, *args, **kwargs):
            yield

        def forward(
            self,
            input_ids: torch.Tensor | None,
            positions: torch.Tensor,
            intermediate_tensors=None,
            inputs_embeds: torch.Tensor | None = None,
            **kwargs,
        ) -> torch.Tensor:
            return self.language_model.model(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
            )

    class _FakeParallelLMHead(nn.Linear):
        def __init__(self, vocab_size: int, hidden_size: int, quant_config=None, prefix: str = ""):
            super().__init__(hidden_size, vocab_size, bias=False)

    class _FakeLogitsProcessor(nn.Module):
        def __init__(self, vocab_size: int) -> None:
            super().__init__()
            self.vocab_size = vocab_size

    class _FakeWeightsMapper:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def __or__(self, other):
            return self

    class _FakeAutoWeightsLoader:
        def __init__(self, model: nn.Module, ignore_unexpected_suffixes=None) -> None:
            self.model = model

        def load_weights(self, weights, mapper=None) -> set[str]:
            return {name for name, _ in weights}

    class _FakeRegistry:
        @staticmethod
        def register_model(arch: str, target: str) -> None:
            registered[arch] = target

    vllm_mod = ModuleType("vllm")
    vllm_config = ModuleType("vllm.config")
    vllm_config.VllmConfig = object
    vllm_dist = ModuleType("vllm.distributed")
    vllm_dist.get_tensor_model_parallel_world_size = lambda: 1
    vllm_dist.get_pp_group = lambda: SimpleNamespace(world_size=1, is_last_rank=True)
    vllm_logger = ModuleType("vllm.logger")
    vllm_logger.init_logger = lambda name: SimpleNamespace(
        warning=lambda *a, **k: None, info=lambda *a, **k: None
    )
    vllm_plat = ModuleType("vllm.platforms")
    vllm_plat.current_platform = SimpleNamespace(
        is_xpu=lambda: False, is_tpu=lambda: False, is_rocm=lambda: False
    )
    vllm_seq = ModuleType("vllm.sequence")
    vllm_seq.IntermediateTensors = object
    vllm_me = ModuleType("vllm.model_executor")
    vllm_models_exec = ModuleType("vllm.model_executor.models")
    vllm_models_exec.ModelRegistry = _FakeRegistry
    vllm_utils = ModuleType("vllm.model_executor.models.utils")
    vllm_utils.AutoWeightsLoader = _FakeAutoWeightsLoader
    vllm_utils.PPMissingLayer = nn.Identity
    vllm_utils.WeightsMapper = _FakeWeightsMapper
    vllm_utils.maybe_prefix = lambda prefix, name: f"{prefix}.{name}" if prefix else name
    vllm_layers = ModuleType("vllm.model_executor.layers")
    vllm_logits = ModuleType("vllm.model_executor.layers.logits_processor")
    vllm_logits.LogitsProcessor = _FakeLogitsProcessor
    vllm_vocab = ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    vllm_vocab.ParallelLMHead = _FakeParallelLMHead

    vllm_q4_pkg = ModuleType("vllm.models")
    vllm_q4 = ModuleType("vllm.models.qwen4_exp")
    _vq4_nv = ModuleType("vllm.models.qwen4_exp.nvidia")
    _vq4_nv_model = ModuleType("vllm.models.qwen4_exp.nvidia.model")
    _vq4_nv_model.Qwen4ExpDecoderLayer = _FakeQwen4ExpDecoderLayer
    _vq4_nv_model.Qwen4ExpModel = _FakeQwen4ExpModel
    _vq4_nv_model.Qwen4ExpForCausalLM = _FakeQwen4ExpForCausalLM
    _vq4_nv_model.Qwen4ExpForConditionalGeneration = _FakeQwen4ExpForConditionalGeneration
    _vq4_nv = ModuleType("vllm.models.qwen4_exp.nvidia")
    _vq4_nv.model = _vq4_nv_model
    vllm_q4.Qwen4ExpForCausalLM = _FakeQwen4ExpForCausalLM
    vllm_q4.Qwen4ExpForConditionalGeneration = _FakeQwen4ExpForConditionalGeneration

    stub_modules = {
        "vllm": vllm_mod,
        "vllm.config": vllm_config,
        "vllm.distributed": vllm_dist,
        "vllm.logger": vllm_logger,
        "vllm.platforms": vllm_plat,
        "vllm.sequence": vllm_seq,
        "vllm.model_executor": vllm_me,
        "vllm.model_executor.models": vllm_models_exec,
        "vllm.model_executor.models.utils": vllm_utils,
        "vllm.model_executor.layers": vllm_layers,
        "vllm.model_executor.layers.logits_processor": vllm_logits,
        "vllm.model_executor.layers.vocab_parallel_embedding": vllm_vocab,
        "vllm.models": vllm_q4_pkg,
        "vllm.models.qwen4_exp": vllm_q4,
        "vllm.models.qwen4_exp.nvidia": _vq4_nv,
        "vllm.models.qwen4_exp.nvidia.model": _vq4_nv_model,
    }
    for name, mod in stub_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    request_patch = ModuleType("vllm_rlt.compat.request_patch")
    request_patch.replace_request_class = lambda: None
    monkeypatch.setitem(sys.modules, "vllm_rlt.compat.request_patch", request_patch)
    monkeypatch.delitem(sys.modules, "vllm_rlt.models.looped_qwen4", raising=False)
    mod = importlib.import_module("vllm_rlt.models.looped_qwen4")
    monkeypatch.setitem(sys.modules, "vllm_rlt.models.looped_qwen4", mod)
    return mod, registered


def test_loop_layout_from_model_config_qwen4(tmp_path: Path):
    cfg = _make_qwen4_vllm_config(looped_qwen={"num_passes": 4}).model_config
    assert LoopLayout.from_model_config(cfg) == LoopLayout(4, True, True, False)

    ckpt_file = tmp_path / "ckpt_best_alesha_v3.safetensors"
    ckpt_file.write_bytes(b"")
    (tmp_path / "ckpt_best_alesha_v3.json").write_text(
        json.dumps({"loop_config": {"num_passes": 5}}), encoding="utf-8"
    )
    cfg_json = _make_qwen4_vllm_config(looped_qwen={"ckpt_path": str(ckpt_file)}).model_config
    assert LoopLayout.from_model_config(cfg_json) == LoopLayout(5, True, True, False)

    cfg_default = _make_qwen4_vllm_config(looped_qwen={}).model_config
    assert LoopLayout.from_model_config(cfg_default) == LoopLayout(3, True, True, False)

    cfg_plain = _make_qwen4_vllm_config(looped_qwen=None).model_config
    with pytest.raises(ValueError, match="qwen4_exp_text"):
        LoopLayout.from_model_config(cfg_plain)


def test_resolve_qwen4_geometry_and_sibling_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VLLM_LOOPED_CKPT", raising=False)
    monkeypatch.delenv("VLLM_LOOPED_NUM_PASSES", raising=False)
    monkeypatch.delenv("VLLM_LOOPED_CD_OMEGA", raising=False)

    mod, _ = _install_fake_qwen4_vllm(monkeypatch)
    assert mod._default_qwen4_geometry_for_layers(40) == (12, 28, 8)
    assert mod._default_qwen4_geometry_for_layers(48) == (16, 32, 8)

    ckpt_path = tmp_path / "alesha_v3.safetensors"
    ckpt_path.write_bytes(b"")
    (tmp_path / "alesha_v3.json").write_text(
        json.dumps(
            {
                "loop_config": {
                    "num_passes": 4,
                    "core_start": 1,
                    "core_end": 3,
                    "coda_lora_layers": 1,
                    "loop_cd_omega": 0.15,
                    "riccati_rho_guard": 0.58,
                }
            }
        ),
        encoding="utf-8",
    )
    cfg_with_json = resolve_looped_qwen_config(
        _make_qwen4_vllm_config(
            num_hidden_layers=40,
            looped_qwen={"ckpt_path": str(ckpt_path), "coda_lora_layers": 6},
        ),
        default_core_start=12,
        default_core_end=28,
        default_coda_lora_layers=8,
    )
    assert cfg_with_json.ckpt_path == str(ckpt_path.resolve())
    assert cfg_with_json.num_passes == 4
    assert cfg_with_json.core_start == 1
    assert cfg_with_json.core_end == 3
    assert cfg_with_json.coda_lora_layers == 6
    assert cfg_with_json.loop_cd_omega == pytest.approx(0.15)
    assert cfg_with_json.riccati_rho_guard == pytest.approx(0.58)


def test_ple_inside_core_rejected(monkeypatch: pytest.MonkeyPatch):
    mod, _ = _install_fake_qwen4_vllm(monkeypatch)
    bad_cfg = _make_qwen4_vllm_config(
        num_hidden_layers=4,
        ple_layer_ids=[2],
        looped_qwen={"num_passes": 2, "core_start": 1, "core_end": 3},
    )
    with pytest.raises(ValueError, match="must precede core_start=1"):
        mod.LoopedQwen4ExpForCausalLM(vllm_config=bad_cfg, prefix="")


def test_plugin_registers_looped_qwen4_models(monkeypatch: pytest.MonkeyPatch):
    _, registered = _install_fake_qwen4_vllm(monkeypatch)
    from vllm_rlt import plugin

    plugin.register()
    assert (
        registered["LoopedQwen4ExpForCausalLM"]
        == "vllm_rlt.models.looped_qwen4:LoopedQwen4ExpForCausalLM"
    )
    assert (
        registered["LoopedQwen4ExpForConditionalGeneration"]
        == "vllm_rlt.models.looped_qwen4:LoopedQwen4ExpForConditionalGeneration"
    )


def test_extra_passes_share_qwen4_weights_and_distinct_prefixes(monkeypatch: pytest.MonkeyPatch):
    mod, _ = _install_fake_qwen4_vllm(monkeypatch)
    vllm_cfg = _make_qwen4_vllm_config(
        num_hidden_layers=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "indexed_attention",
            "linear_attention",
        ],
        looped_qwen={"num_passes": 3, "core_start": 1, "core_end": 3, "coda_lora_layers": 1},
    )
    causal_lm = mod.LoopedQwen4ExpForCausalLM(vllm_config=vllm_cfg, prefix="")
    cond_gen = mod.LoopedQwen4ExpForConditionalGeneration(vllm_config=vllm_cfg, prefix="model")
    assert causal_lm.rlt_loop_ops is True
    assert cond_gen.rlt_loop_ops is True

    backbone = causal_lm.model
    assert len(backbone.loop_pass_layers) == 2

    prefixes_seen: list[str] = []
    for i, lid in enumerate(range(1, 3)):
        base_layer = backbone.layers[lid]
        base_subprefix = (
            base_layer.linear_attn.prefix
            if base_layer.layer_type == "linear_attention"
            else base_layer.self_attn.prefix
        )
        prefixes_seen.append(base_subprefix)

        for p_idx in range(2):
            extra = backbone.loop_pass_layers[p_idx][i]
            assert (
                extra.attn_hyper_connection.gate.data_ptr()
                == base_layer.attn_hyper_connection.gate.data_ptr()
            )
            assert (
                extra.mlp_hyper_connection.gate.data_ptr()
                == base_layer.mlp_hyper_connection.gate.data_ptr()
            )
            assert (
                extra.mlp.experts.routed_experts.data_ptr()
                == base_layer.mlp.experts.routed_experts.data_ptr()
            )
            assert extra.mlp.experts is not base_layer.mlp.experts
            assert (
                extra.mlp.shared_expert.gate_up_proj.weight.data_ptr()
                == base_layer.mlp.shared_expert.gate_up_proj.weight.data_ptr()
            )
            if base_layer.layer_type == "linear_attention":
                assert (
                    extra.linear_attn.in_proj_qkvz.weight.data_ptr()
                    == base_layer.linear_attn.in_proj_qkvz.weight.data_ptr()
                )
                extra_prefix = extra.linear_attn.prefix
            else:
                assert (
                    extra.self_attn.qkv_proj.weight.data_ptr()
                    == base_layer.self_attn.qkv_proj.weight.data_ptr()
                )
                assert (
                    extra.self_attn.indexer.index_qk_proj.weight.data_ptr()
                    == base_layer.self_attn.indexer.index_qk_proj.weight.data_ptr()
                )
                assert extra.self_attn.indexer.prefix != base_layer.self_attn.indexer.prefix
                extra_prefix = extra.self_attn.prefix
            assert extra_prefix != base_subprefix
            prefixes_seen.append(extra_prefix)

    assert len(prefixes_seen) == len(set(prefixes_seen))


def _write_qwen4_test_adapter_ckpt(
    ckpt_path: Path,
    *,
    hidden: int = 8,
    hc_count: int = 4,
    se_inter: int = 8,
    num_experts: int = 4,
    rank: int = 4,
):
    hc_hidden = hidden * hc_count
    key_dim = 2 * 4
    val_dim = 2 * 4
    qkv_dim = 2 * key_dim + val_dim
    num_v_heads = 2
    q_dim = 2 * 4 * 2

    tensors: dict[str, torch.Tensor] = {
        "workspace_entry.norm_s.weight": torch.ones(hc_hidden, dtype=torch.float32),
        "workspace_entry.norm_a.weight": torch.ones(hc_hidden, dtype=torch.float32),
        "workspace_entry.entry_a": 0.05 * torch.randn(rank, 2 * hc_hidden),
        "workspace_entry.entry_b": 0.05 * torch.randn(hc_hidden, rank),
        "workspace_entry.g_state_base": 0.1 * torch.ones(hc_hidden),
        "workspace_entry.g_mix_base": 0.1 * torch.ones(hc_hidden),
        "workspace_entry.g_state_pass": torch.zeros(4, hc_hidden),
        "workspace_entry.g_state_rem": torch.zeros(4, hc_hidden),
        "workspace_entry.g_mix_pass": torch.zeros(4, hc_hidden),
        "workspace_entry.g_mix_rem": torch.zeros(4, hc_hidden),
    }

    def _add_lora(prefix: str, in_dim: int, out_dim: int) -> None:
        tensors[f"{prefix}.lora_a"] = 0.05 * torch.randn(rank, in_dim)
        tensors[f"{prefix}.lora_b"] = 0.05 * torch.randn(out_dim, rank)
        tensors[f"{prefix}.pass_delta"] = torch.zeros(4, rank)
        tensors[f"{prefix}.rem_delta"] = torch.zeros(4, rank)

    for step_idx, layer_type in ((0, "linear_attention"), (1, "indexed_attention")):
        pfx = f"core_steps.{step_idx}.mixer"
        tensors[f"{pfx}.norm.weight"] = torch.ones(hc_hidden)
        tensors[f"{pfx}.mix_a"] = 0.05 * torch.randn(rank, hc_hidden)
        tensors[f"{pfx}.mix_b"] = 0.05 * torch.randn(hc_hidden, rank)
        tensors[f"{pfx}.gamma"] = 0.1 * torch.ones(hc_hidden)
        tensors[f"{pfx}.delta_kappa"] = 0.05 * torch.ones(hc_hidden)
        if layer_type == "linear_attention":
            _add_lora(f"core_steps.{step_idx}.layer.linear_attn.in_proj_qkv", hidden, qkv_dim)
            _add_lora(f"core_steps.{step_idx}.layer.linear_attn.in_proj_b", hidden, num_v_heads)
            _add_lora(f"core_steps.{step_idx}.layer.linear_attn.in_proj_a", hidden, num_v_heads)
            _add_lora(f"core_steps.{step_idx}.layer.linear_attn.out_proj", hidden, hidden)
        else:
            _add_lora(f"core_steps.{step_idx}.layer.self_attn.q_proj", hidden, q_dim)
            _add_lora(f"core_steps.{step_idx}.layer.self_attn.o_proj", hidden, hidden)
        _add_lora(f"core_steps.{step_idx}.layer.mlp.gate", hidden, num_experts)
        _add_lora(f"core_steps.{step_idx}.layer.mlp.shared_expert.up_proj", hidden, se_inter)
        _add_lora(f"core_steps.{step_idx}.layer.mlp.shared_expert.down_proj", se_inter, hidden)

    _add_lora("coda.0.mlp.shared_expert.up_proj", hidden, se_inter)
    _add_lora("coda.0.mlp.shared_expert.down_proj", se_inter, hidden)

    st_torch.save_file(tensors, str(ckpt_path))
    ckpt_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "loop_config": {
                    "num_passes": 3,
                    "core_start": 1,
                    "core_end": 3,
                    "coda_lora_layers": 1,
                    "mixer_rank": rank,
                    "entry_rank": rank,
                    "lora_rank": rank,
                    "lora_alpha": 8.0,
                    "loop_cd_omega": 0.15,
                }
            }
        ),
        encoding="utf-8",
    )


def test_zero_init_and_qwen4_ckpt_loading_shapes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(0)
    mod, _ = _install_fake_qwen4_vllm(monkeypatch)

    zero_cfg = _make_qwen4_vllm_config(
        num_hidden_layers=4,
        looped_qwen={
            "num_passes": 3,
            "core_start": 1,
            "core_end": 3,
            "coda_lora_layers": 1,
            "mixer_rank": 4,
            "entry_rank": 4,
        },
    )
    zero_lm = mod.LoopedQwen4ExpForCausalLM(vllm_config=zero_cfg, prefix="")
    zero_lm.model.load_loop_adapters()
    assert isinstance(zero_lm.model.workspace_entries[0], HCPreFoldedWorkspaceEntry)
    assert isinstance(zero_lm.model.cross_pass_mixers[0][0], HCPreFoldedCrossPassMixer)
    assert torch.all(zero_lm.model.workspace_entries[0].gs_eff == 0)
    assert torch.all(zero_lm.model.cross_pass_mixers[0][0].g_eff == 0)
    assert float(zero_lm.model.cd_omega_buf.item()) == 0.0

    ckpt_path = tmp_path / "alesha_test.safetensors"
    _write_qwen4_test_adapter_ckpt(ckpt_path)
    ckpt_cfg = _make_qwen4_vllm_config(
        num_hidden_layers=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "indexed_attention",
            "linear_attention",
        ],
        looped_qwen={"ckpt_path": str(ckpt_path)},
    )
    ckpt_lm = mod.LoopedQwen4ExpForCausalLM(vllm_config=ckpt_cfg, prefix="")
    ckpt_lm.load_weights([])

    assert isinstance(
        ckpt_lm.model.loop_pass_layers[0][0].linear_attn.in_proj_qkvz, SlicedLoRALinear
    )
    assert isinstance(ckpt_lm.model.loop_pass_layers[0][1].self_attn.qkv_proj, SlicedLoRALinear)
    assert isinstance(ckpt_lm.model.loop_pass_layers[0][0].mlp.gate, SlicedLoRALinear)
    assert isinstance(ckpt_lm.model.layers[3].mlp.shared_expert.gate_up_proj, SlicedLoRALinear)
    assert float(ckpt_lm.model.cd_omega_buf.item()) == pytest.approx(0.15)
    assert torch.count_nonzero(ckpt_lm.model.workspace_entries[0].gs_eff) > 0


def test_qwen4_step_by_step_matches_single_shot_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    torch.manual_seed(42)
    mod, _ = _install_fake_qwen4_vllm(monkeypatch)

    ckpt_path = tmp_path / "alesha_test.safetensors"
    _write_qwen4_test_adapter_ckpt(ckpt_path)
    vllm_cfg = _make_qwen4_vllm_config(
        num_hidden_layers=4,
        ple_layer_ids=[1],
        layer_types=[
            "linear_attention",
            "linear_attention",
            "indexed_attention",
            "linear_attention",
        ],
        looped_qwen={"ckpt_path": str(ckpt_path)},
    )
    lm = mod.LoopedQwen4ExpForCausalLM(vllm_config=vllm_cfg, prefix="")
    lm.load_weights([])

    input_ids = torch.tensor([1, 5, 9, 2, 7], dtype=torch.long)
    positions = torch.tensor([0, 1, 2, 0, 1], dtype=torch.long)

    with torch.no_grad():
        ref_out = lm(input_ids, positions)

    assert ref_out.shape == (5, 8)
    states_by_request: dict[str, dict[int, object]] = {}
    prelude_spans = (
        LoopSpan("req-a", token_start=0, token_count=3, depth=0, prefill=True),
        LoopSpan("req-b", token_start=0, token_count=2, depth=0, prefill=True),
    )

    with torch.no_grad():
        tok = loop_execution.set(
            LoopExecution(LoopOp.PRELUDE, prelude_spans, states_by_request, {})
        )
        try:
            lm(input_ids, positions)
        finally:
            loop_execution.reset(tok)

        assert isinstance(states_by_request["req-a"][0], LoopedCoreState)
        assert states_by_request["req-a"][0].anchor.shape == (3, 32)
        assert states_by_request["req-a"][0].m0 is None

        for depth in range(3):
            core_spans = (
                LoopSpan(
                    "req-a",
                    token_start=0,
                    token_count=3,
                    depth=depth,
                    prefill=True,
                    last_core=(depth == 2),
                ),
                LoopSpan(
                    "req-b",
                    token_start=0,
                    token_count=2,
                    depth=depth,
                    prefill=True,
                    last_core=(depth == 2),
                ),
            )
            tok = loop_execution.set(LoopExecution(LoopOp.CORE, core_spans, states_by_request, {}))
            try:
                lm(None, positions)
            finally:
                loop_execution.reset(tok)

        st_a = states_by_request["req-a"][0]
        assert isinstance(st_a, LoopedCoreState)
        assert st_a.anchor.shape == (3, 32)
        assert st_a.m0 is not None and st_a.m0.shape == (3, 32)
        assert st_a.m_prev is not None and st_a.m_prev.shape == (3, 32)
        assert st_a.m_penult is not None and st_a.m_penult.shape == (3, 32)

        coda_spans = (
            LoopSpan("req-a", token_start=0, token_count=3, depth=3, prefill=True, sample=True),
            LoopSpan("req-b", token_start=0, token_count=2, depth=3, prefill=True, sample=True),
        )
        tok = loop_execution.set(LoopExecution(LoopOp.CODA, coda_spans, states_by_request, {}))
        try:
            step_out = lm(None, positions)
        finally:
            loop_execution.reset(tok)

    assert torch.allclose(step_out, ref_out, atol=1e-5, rtol=1e-5)
    assert states_by_request == {"req-a": {}, "req-b": {}}


def test_real_vllm_qwen4_exp_registration_and_class_hierarchy():
    pytest.importorskip(
        "vllm",
        reason="vllm is not installed locally; run in the vllm==0.35.0rc0 CPU test environment",
    )
    sys.modules.pop("vllm_rlt.models.looped_qwen4", None)
    sys.modules.pop("vllm_rlt.compat.request_patch", None)
    from vllm.model_executor.models import ModelRegistry
    from vllm.models.qwen4_exp import Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration

    from vllm_rlt import plugin
    from vllm_rlt.models.looped_qwen4 import (
        LoopedQwen4ExpForCausalLM,
        LoopedQwen4ExpForConditionalGeneration,
    )

    plugin.register()
    assert "LoopedQwen4ExpForCausalLM" in ModelRegistry.get_supported_archs()
    assert "LoopedQwen4ExpForConditionalGeneration" in ModelRegistry.get_supported_archs()
    assert issubclass(LoopedQwen4ExpForCausalLM, Qwen4ExpForCausalLM)
    assert issubclass(LoopedQwen4ExpForConditionalGeneration, Qwen4ExpForConditionalGeneration)
    assert LoopedQwen4ExpForCausalLM.rlt_loop_ops is True
    assert LoopedQwen4ExpForConditionalGeneration.rlt_loop_ops is True


def test_real_vllm_qwen4_exp_config_sharing_and_prefix_isolation(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip(
        "vllm",
        reason="vllm is not installed locally; run in the vllm==0.35.0rc0 CPU test environment",
    )
    sys.modules.pop("vllm_rlt.models.looped_qwen4", None)
    from transformers import Qwen4ExpTextConfig
    from vllm.config import CompilationConfig, DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.models.qwen4_exp.nvidia import hyperconnection as q4_hc
    from vllm.models.qwen4_exp.nvidia import model as q4_nv

    from vllm_rlt.models.looped_qwen4 import LoopedQwen4ExpForCausalLM

    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(
        parallel_state,
        "_PP",
        SimpleNamespace(world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True),
    )

    def _cpu_grouped_gemma_rmsnorm(
        x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
    ) -> torch.Tensor:
        d = x.shape[-1] // num_groups
        xg = x.float().reshape(x.shape[0], num_groups, d)
        rrms = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
        w = (
            weight.float().reshape(1, num_groups, d)
            if weight.numel() == x.shape[-1]
            else weight.float().reshape(1, 1, d)
        )
        return (xg * rrms * (1.0 + w)).reshape(x.shape).to(x.dtype)

    def _cpu_hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
        xf = x.float() / hc_count
        return (xf * torch.sigmoid(xf)).to(x.dtype)

    def _cpu_hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
        d = gate.shape[-1] // hc_count
        xg = x.float().reshape(x.shape[0], hc_count, d)
        gg = gate.float().reshape(gate.shape[0], hc_count, d)
        return (torch.sigmoid(gg) * xg).mean(dim=1).to(x.dtype)

    def _cpu_hc_combine(
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection_logits: torch.Tensor | None,
        hc_count: int,
    ) -> torch.Tensor:
        d = residual.shape[-1] // hc_count
        res = residual.float().reshape(residual.shape[0], hc_count, d)
        blk = block_output.float().unsqueeze(1)
        if injection_logits is not None:
            blk = blk * (2.0 * torch.sigmoid(injection_logits.float() / hc_count)).unsqueeze(-1)
        return (res + blk).reshape(residual.shape).to(residual.dtype)

    def _cpu_hc_combine_norm(
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection_logits: torch.Tensor | None,
        norm_weight: torch.Tensor,
        eps: float,
        hc_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = _cpu_hc_combine(residual, block_output, injection_logits, hc_count)
        return out, _cpu_grouped_gemma_rmsnorm(out, norm_weight, eps, hc_count)

    monkeypatch.setattr(q4_hc, "grouped_gemma_rmsnorm", _cpu_grouped_gemma_rmsnorm)
    monkeypatch.setattr(q4_hc, "hc_silu", _cpu_hc_silu)
    monkeypatch.setattr(q4_hc, "hc_gate_mix", _cpu_hc_gate_mix)
    monkeypatch.setattr(q4_hc, "hc_combine", _cpu_hc_combine)
    monkeypatch.setattr(q4_hc, "hc_combine_norm", _cpu_hc_combine_norm)

    # Avoid allocating 512x40-layer MoE/GDN kernels on CPU by substituting lightweight
    # pure-PyTorch leaves while still executing real Qwen4ExpModel & GatedResidual.
    class _CpuLinearAttnStub(nn.Module):
        def __init__(self, config, *, vllm_config, prefix="", **kwargs):
            super().__init__()
            self.prefix = prefix
            self.in_proj_qkvz = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            self.in_proj_ba = nn.Linear(
                config.hidden_size, config.linear_num_value_heads * 2, bias=False
            )
            self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            self.conv1d = nn.Conv1d(config.hidden_size, config.hidden_size, kernel_size=1)
            self.A_log = nn.Parameter(torch.zeros(config.linear_num_value_heads))
            self.dt_bias = nn.Parameter(torch.zeros(config.linear_num_value_heads))
            self.norm = nn.LayerNorm(config.hidden_size)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.out_proj(self.in_proj_qkvz(hidden_states))

    class _CpuFullAttnStub(nn.Module):
        def __init__(self, config, *, prefix="", **kwargs):
            super().__init__()
            self.prefix = prefix
            self.qkv_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
            self.rotary_emb = nn.Identity()
            self.attn = SimpleNamespace(prefix=f"{prefix}.attn")

        def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
            return self.o_proj(self.qkv_proj(hidden_states))

    class _CpuMoeStub(nn.Module):
        def __init__(self, *, vllm_config, prefix="", **kwargs):
            super().__init__()
            cfg = vllm_config.model_config.hf_text_config
            self.n_shared_experts = 1
            self.n_logical_experts = cfg.num_experts
            self.n_physical_experts = cfg.num_experts
            self.n_local_physical_experts = cfg.num_experts
            self.n_routed_experts = cfg.num_experts
            self.n_redundant_experts = 0
            self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
            self.experts = SimpleNamespace(
                layer_name=f"{prefix}.experts",
                routed_experts=nn.Parameter(
                    torch.randn(cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size) * 0.02
                ),
                gate=self.gate,
            )
            self.shared_expert_gate = nn.Linear(cfg.hidden_size, 1, bias=False)
            self.shared_expert = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

        def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
            return self.shared_expert(x)

    monkeypatch.setattr(q4_nv, "QwenGatedDeltaNetAttention", _CpuLinearAttnStub)
    monkeypatch.setattr(q4_nv, "Qwen3NextAttention", _CpuFullAttnStub)
    monkeypatch.setattr(q4_nv, "Qwen4ExpSparseMoeBlock", _CpuMoeStub)
    monkeypatch.setattr(q4_nv, "enable_qwen4_exp_low_latency_gemm", lambda *a, **k: None)

    text_cfg = Qwen4ExpTextConfig(
        vocab_size=32,
        hidden_size=16,
        hc_count=4,
        hc_lowrank=8,
        intermediate_size=16,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_hidden_layers=4,
        num_experts=4,
        num_experts_per_tok=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_num_key_heads=2,
        linear_key_head_dim=4,
        linear_num_value_heads=2,
        linear_value_head_dim=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "indexed_attention",
            "linear_attention",
        ],
        ple_layer_ids=[],
        rms_norm_eps=1e-6,
    )
    text_cfg.looped_qwen = {"num_passes": 3, "core_start": 1, "core_end": 3, "coda_lora_layers": 1}

    vc = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(mode=0, custom_ops=["none"]),
    )
    vc.model_config = SimpleNamespace(
        hf_config=text_cfg,
        hf_text_config=text_cfg,
        dtype=torch.float32,
        head_dtype=None,
    )
    vc.scheduler_config = SimpleNamespace(max_num_batched_tokens=32)

    with set_current_vllm_config(vc):
        lm = LoopedQwen4ExpForCausalLM(vllm_config=vc, prefix="")

    assert lm.loop_cfg.core_start == 1
    assert lm.loop_cfg.core_end == 3
    assert len(lm.model.loop_pass_layers) == 2

    # Check weight sharing + isolated cache prefixes inside real Qwen4ExpModel / GatedResidual.
    for i, lid in enumerate((1, 2)):
        base = lm.model.layers[lid]
        extra = lm.model.loop_pass_layers[0][i]
        assert (
            extra.attn_hyper_connection.hc_norm.weight.data_ptr()
            == base.attn_hyper_connection.hc_norm.weight.data_ptr()
        )
        assert (
            extra.mlp.experts.routed_experts.data_ptr()
            == base.mlp.experts.routed_experts.data_ptr()
        )
        if base.layer_type == "linear_attention":
            assert extra.linear_attn.prefix != base.linear_attn.prefix
        else:
            assert extra.self_attn.prefix != base.self_attn.prefix

    lm = lm.to(dtype=torch.float32)
    torch.manual_seed(7)
    with torch.no_grad():
        for param in lm.parameters():
            param.normal_(std=0.02)
    for module in lm.modules():
        quant_method = getattr(module, "quant_method", None)
        if isinstance(quant_method, QuantizeMethodBase):
            quant_method.process_weights_after_loading(module)
    input_ids = torch.tensor([1, 4, 2, 6, 3], dtype=torch.long)
    positions = torch.tensor([0, 1, 2, 0, 1], dtype=torch.long)
    with torch.no_grad():
        ref_out = lm(input_ids, positions)
        states: dict[str, dict[int, object]] = {}
        prelude_spans = (
            LoopSpan("r1", token_start=0, token_count=3, depth=0, prefill=True),
            LoopSpan("r2", token_start=0, token_count=2, depth=0, prefill=True),
        )
        tok = loop_execution.set(LoopExecution(LoopOp.PRELUDE, prelude_spans, states, {}))
        try:
            lm(input_ids, positions)
        finally:
            loop_execution.reset(tok)
        for depth in range(3):
            core_spans = (
                LoopSpan(
                    "r1",
                    token_start=0,
                    token_count=3,
                    depth=depth,
                    prefill=True,
                    last_core=(depth == 2),
                ),
                LoopSpan(
                    "r2",
                    token_start=0,
                    token_count=2,
                    depth=depth,
                    prefill=True,
                    last_core=(depth == 2),
                ),
            )
            tok = loop_execution.set(LoopExecution(LoopOp.CORE, core_spans, states, {}))
            try:
                lm(None, positions)
            finally:
                loop_execution.reset(tok)
        coda_spans = (
            LoopSpan("r1", token_start=0, token_count=3, depth=3, prefill=True, sample=True),
            LoopSpan("r2", token_start=0, token_count=2, depth=3, prefill=True, sample=True),
        )
        tok = loop_execution.set(LoopExecution(LoopOp.CODA, coda_spans, states, {}))
        try:
            step_out = lm(None, positions)
        finally:
            loop_execution.reset(tok)
    assert step_out.shape == (5, 16)
    assert torch.isfinite(step_out).all()
    assert torch.allclose(step_out, ref_out, atol=1e-5, rtol=1e-5)
