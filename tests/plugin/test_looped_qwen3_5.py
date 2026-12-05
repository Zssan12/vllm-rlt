"""CPU unit tests for Looped Qwen3.5 skeleton, config, sharing, and step execution."""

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
    LoopedCoreState,
    SlicedLoRALinear,
    resolve_looped_qwen_config,
)
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution


def _make_qwen_vllm_config(
    *,
    hidden_size: int = 16,
    intermediate_size: int = 24,
    num_hidden_layers: int = 4,
    num_attention_heads: int = 2,
    num_key_value_heads: int = 1,
    head_dim: int = 8,
    linear_num_key_heads: int = 2,
    linear_key_head_dim: int = 4,
    linear_num_value_heads: int = 4,
    linear_value_head_dim: int = 4,
    layer_types: list[str] | None = None,
    looped_qwen: dict | None = None,
    vocab_size: int = 32,
):
    if layer_types is None:
        layer_types = [
            "linear_attention" if i % 2 == 0 else "full_attention" for i in range(num_hidden_layers)
        ]
    hf_text_config = SimpleNamespace(
        model_type="qwen3_5_text",
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        attn_output_gate=True,
        linear_num_key_heads=linear_num_key_heads,
        linear_key_head_dim=linear_key_head_dim,
        linear_num_value_heads=linear_num_value_heads,
        linear_value_head_dim=linear_value_head_dim,
        layer_types=layer_types,
        vocab_size=vocab_size,
        tie_word_embeddings=False,
        rms_norm_eps=1e-6,
        looped_qwen=looped_qwen,
    )
    hf_config = SimpleNamespace(
        model_type="qwen3_5",
        text_config=hf_text_config,
        looped_qwen=looped_qwen,
        vision_config=None,
    )
    mm_cfg = SimpleNamespace(
        mm_encoder_tp_mode="weights",
        video_pruning_rate=0.0,
        is_multimodal_pruning_enabled=lambda: False,
    )
    model_config = SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=hf_text_config,
        get_multimodal_config=lambda: mm_cfg,
    )
    return SimpleNamespace(
        model_config=model_config,
        scheduler_config=SimpleNamespace(),
        quant_config=None,
    )


def _install_fake_vllm(monkeypatch: pytest.MonkeyPatch):
    """Install lightweight vLLM stubs when running without an installed vllm package."""
    registered: dict[str, str] = {}

    class _FakeRMSNorm(nn.Module):
        def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(hidden_size))
            self.eps = eps

        def forward(
            self, x: torch.Tensor, residual: torch.Tensor | None = None
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            if residual is not None:
                x = x + residual
            normed = x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
            return normed * self.weight, x

    class _FakeMLP(nn.Module):
        def __init__(self, hidden_size: int, inter: int) -> None:
            super().__init__()
            self.gate_up_proj = nn.Linear(hidden_size, 2 * inter, bias=False)
            self.down_proj = nn.Linear(inter, hidden_size, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            gu = self.gate_up_proj(x)
            gate, up = gu.chunk(2, dim=-1)
            return self.down_proj(torch.relu(gate) * up)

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
            self.norm = _FakeRMSNorm(cfg.hidden_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            qkvz = self.in_proj_qkvz(x)
            ba = self.in_proj_ba(x)
            mixed = qkvz[..., : x.shape[-1]] + 0.05 * ba.sum(dim=-1, keepdim=True)
            return self.out_proj(mixed)

    class _FakeSelfAttn(nn.Module):
        def __init__(self, cfg, prefix: str) -> None:
            super().__init__()
            self.prefix = prefix
            q_dim = cfg.num_attention_heads * cfg.head_dim * 2
            kv_dim = cfg.num_key_value_heads * cfg.head_dim
            self.qkv_proj = nn.Linear(cfg.hidden_size, q_dim + 2 * kv_dim, bias=False)
            self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.q_norm = _FakeRMSNorm(cfg.head_dim)
            self.k_norm = _FakeRMSNorm(cfg.head_dim)
            self.rotary_emb = nn.Identity()
            self.attn = SimpleNamespace(
                prefix=f"{prefix}.attn",
                k_scale=torch.tensor(1.0),
                v_scale=torch.tensor(1.0),
            )

        def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            qkv = self.qkv_proj(x)
            return self.o_proj(qkv[..., : x.shape[-1]])

    class _FakeQwen3_5DecoderLayer(nn.Module):
        def __init__(self, vllm_config, *, layer_type: str, prefix: str = "") -> None:
            super().__init__()
            cfg = vllm_config.model_config.hf_text_config
            self.layer_type = layer_type
            self.prefix = prefix
            self.input_layernorm = _FakeRMSNorm(cfg.hidden_size)
            self.post_attention_layernorm = _FakeRMSNorm(cfg.hidden_size)
            self.mlp = _FakeMLP(cfg.hidden_size, cfg.intermediate_size)
            if layer_type == "linear_attention":
                self.linear_attn = _FakeLinearAttn(cfg, f"{prefix}.linear_attn")
            else:
                self.self_attn = _FakeSelfAttn(cfg, f"{prefix}.self_attn")

        def forward(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            residual: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            normed, res = self.input_layernorm(hidden_states, residual)
            if self.layer_type == "linear_attention":
                attn_out = self.linear_attn(normed)
            else:
                attn_out = self.self_attn(positions, normed)
            normed_mlp, res = self.post_attention_layernorm(attn_out, res)
            return self.mlp(normed_mlp), res

    class _FakeQwen3_5Model(nn.Module):
        def __init__(self, *, vllm_config, prefix: str = "") -> None:
            super().__init__()
            cfg = vllm_config.model_config.hf_text_config
            self.config = cfg
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.layers = nn.ModuleList(
                [
                    _FakeQwen3_5DecoderLayer(
                        vllm_config,
                        layer_type=cfg.layer_types[i],
                        prefix=f"{prefix}.layers.{i}" if prefix else f"layers.{i}",
                    )
                    for i in range(cfg.num_hidden_layers)
                ]
            )
            self.norm = _FakeRMSNorm(cfg.hidden_size)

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
        ) -> torch.Tensor:
            hidden_states = (
                inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
            )
            residual = None
            for layer in self.layers:
                hidden_states, residual = layer(positions, hidden_states, residual)
            hidden_states, _ = self.norm(hidden_states, residual)
            return hidden_states

    class _FakeQwen3_5ForCausalLM(nn.Module):
        pass

    class _FakeQwen3_5ForConditionalGeneration(nn.Module):
        @contextmanager
        def _mark_tower_model(self, *args, **kwargs):
            yield

        @contextmanager
        def _mark_language_model(self, *args, **kwargs):
            yield

        def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.language_model.lm_head(hidden_states)

    class _FakeParallelLMHead(nn.Linear):
        def __init__(self, vocab_size: int, hidden_size: int, quant_config=None, prefix: str = ""):
            super().__init__(hidden_size, vocab_size, bias=False)

        def tie_weights(self, embed: nn.Embedding):
            self.weight = embed.weight
            return self

    class _FakeLogitsProcessor(nn.Module):
        def __init__(self, vocab_size: int) -> None:
            super().__init__()
            self.vocab_size = vocab_size

    class _FakeWeightsMapper:
        def __init__(self, orig_to_new_prefix: dict[str, str | None]) -> None:
            self.orig_to_new_prefix = orig_to_new_prefix

    class _FakeAutoWeightsLoader:
        def __init__(self, model: nn.Module) -> None:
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
    vllm_dist.get_pp_group = lambda: SimpleNamespace(world_size=1)
    vllm_logger = ModuleType("vllm.logger")
    vllm_logger.init_logger = lambda name: SimpleNamespace(warning=lambda *a, **k: None)
    vllm_seq = ModuleType("vllm.sequence")
    vllm_seq.IntermediateTensors = object
    vllm_me = ModuleType("vllm.model_executor")
    vllm_models = ModuleType("vllm.model_executor.models")
    vllm_models.ModelRegistry = _FakeRegistry
    vllm_qwen35 = ModuleType("vllm.model_executor.models.qwen3_5")
    vllm_qwen35.Qwen3_5DecoderLayer = _FakeQwen3_5DecoderLayer
    vllm_qwen35.Qwen3_5Model = _FakeQwen3_5Model
    vllm_qwen35.Qwen3_5ForCausalLM = _FakeQwen3_5ForCausalLM
    vllm_qwen35.Qwen3_5ForConditionalGeneration = _FakeQwen3_5ForConditionalGeneration
    vllm_utils = ModuleType("vllm.model_executor.models.utils")
    vllm_utils.AutoWeightsLoader = _FakeAutoWeightsLoader
    vllm_utils.WeightsMapper = _FakeWeightsMapper
    vllm_utils.maybe_prefix = lambda prefix, name: f"{prefix}.{name}" if prefix else name
    vllm_layers = ModuleType("vllm.model_executor.layers")
    vllm_logits = ModuleType("vllm.model_executor.layers.logits_processor")
    vllm_logits.LogitsProcessor = _FakeLogitsProcessor
    vllm_vocab = ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    vllm_vocab.ParallelLMHead = _FakeParallelLMHead
    vllm_fusion = ModuleType("vllm.model_executor.layers.fusion")
    vllm_mm_norm = ModuleType("vllm.model_executor.layers.fusion.mm_input_norm")
    vllm_mm_norm.build_mm_input_norm = lambda *a, **k: None
    vllm_qwen3_vl = ModuleType("vllm.model_executor.models.qwen3_vl")
    vllm_qwen3_vl.Qwen3_VisionTransformer = lambda *a, **k: nn.Identity()
    vllm_tok = ModuleType("vllm.tokenizers")
    vllm_tok_reg = ModuleType("vllm.tokenizers.registry")
    vllm_tok_reg.cached_tokenizer_from_config = lambda *a, **k: None

    stub_modules = {
        "vllm": vllm_mod,
        "vllm.config": vllm_config,
        "vllm.distributed": vllm_dist,
        "vllm.logger": vllm_logger,
        "vllm.sequence": vllm_seq,
        "vllm.model_executor": vllm_me,
        "vllm.model_executor.models": vllm_models,
        "vllm.model_executor.models.qwen3_5": vllm_qwen35,
        "vllm.model_executor.models.utils": vllm_utils,
        "vllm.model_executor.layers": vllm_layers,
        "vllm.model_executor.layers.logits_processor": vllm_logits,
        "vllm.model_executor.layers.vocab_parallel_embedding": vllm_vocab,
        "vllm.model_executor.layers.fusion": vllm_fusion,
        "vllm.model_executor.layers.fusion.mm_input_norm": vllm_mm_norm,
        "vllm.model_executor.models.qwen3_vl": vllm_qwen3_vl,
        "vllm.tokenizers": vllm_tok,
        "vllm.tokenizers.registry": vllm_tok_reg,
    }
    for name, mod in stub_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    request_patch = ModuleType("vllm_rlt.compat.request_patch")
    request_patch.replace_request_class = lambda: None
    monkeypatch.setitem(sys.modules, "vllm_rlt.compat.request_patch", request_patch)
    monkeypatch.delitem(sys.modules, "vllm_rlt.models.looped_qwen3_5", raising=False)
    mod = importlib.import_module("vllm_rlt.models.looped_qwen3_5")
    return mod, registered


def test_loop_layout_from_model_config_looped_qwen(tmp_path: Path):
    cfg = _make_qwen_vllm_config(looped_qwen={"num_passes": 4}).model_config
    assert LoopLayout.from_model_config(cfg) == LoopLayout(4, True, True, False)

    ckpt_file = tmp_path / "ckpt_200.safetensors"
    ckpt_file.write_bytes(b"")
    (tmp_path / "ckpt_200.json").write_text(
        json.dumps({"loop_config": {"num_passes": 5}}), encoding="utf-8"
    )
    cfg_json = _make_qwen_vllm_config(looped_qwen={"ckpt_path": str(ckpt_file)}).model_config
    assert LoopLayout.from_model_config(cfg_json) == LoopLayout(5, True, True, False)

    cfg_default = _make_qwen_vllm_config(looped_qwen={}).model_config
    assert LoopLayout.from_model_config(cfg_default) == LoopLayout(3, True, True, False)

    cfg_plain = _make_qwen_vllm_config(looped_qwen=None).model_config
    with pytest.raises(ValueError, match="qwen3_5_text"):
        LoopLayout.from_model_config(cfg_plain)


def test_resolve_looped_qwen_config_defaults_and_sibling_json(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("VLLM_LOOPED_CKPT", raising=False)
    monkeypatch.delenv("VLLM_LOOPED_NUM_PASSES", raising=False)
    monkeypatch.delenv("VLLM_LOOPED_CD_OMEGA", raising=False)

    cfg_defaults = resolve_looped_qwen_config(_make_qwen_vllm_config(looped_qwen={}))
    assert cfg_defaults.num_passes == 3
    assert cfg_defaults.core_start == 24
    assert cfg_defaults.core_end == 40
    assert cfg_defaults.coda_lora_layers == 12
    assert cfg_defaults.loop_cd_omega == 0.0

    ckpt_path = tmp_path / "adapter.safetensors"
    ckpt_path.write_bytes(b"")
    (tmp_path / "adapter.json").write_text(
        json.dumps(
            {
                "loop_config": {
                    "num_passes": 4,
                    "core_start": 1,
                    "core_end": 3,
                    "coda_lora_layers": 1,
                    "loop_cd_omega": 0.25,
                }
            }
        ),
        encoding="utf-8",
    )
    cfg_with_json = resolve_looped_qwen_config(
        _make_qwen_vllm_config(looped_qwen={"ckpt_path": str(ckpt_path), "coda_lora_layers": 2})
    )
    assert cfg_with_json.ckpt_path == str(ckpt_path.resolve())
    assert cfg_with_json.num_passes == 4
    assert cfg_with_json.core_start == 1
    assert cfg_with_json.core_end == 3
    assert cfg_with_json.coda_lora_layers == 2
    assert cfg_with_json.loop_cd_omega == pytest.approx(0.25)


def test_plugin_registers_looped_qwen3_5_models(monkeypatch: pytest.MonkeyPatch):
    _, registered = _install_fake_vllm(monkeypatch)
    from vllm_rlt import plugin

    plugin.register()
    assert (
        registered["LoopedQwen3_5ForCausalLM"]
        == "vllm_rlt.models.looped_qwen3_5:LoopedQwen3_5ForCausalLM"
    )
    assert (
        registered["LoopedQwen3_5ForConditionalGeneration"]
        == "vllm_rlt.models.looped_qwen3_5:LoopedQwen3_5ForConditionalGeneration"
    )


def test_extra_passes_share_weights_and_distinct_prefixes(monkeypatch: pytest.MonkeyPatch):
    mod, _ = _install_fake_vllm(monkeypatch)
    vllm_cfg = _make_qwen_vllm_config(
        looped_qwen={"num_passes": 3, "core_start": 1, "core_end": 3, "coda_lora_layers": 1}
    )
    causal_lm = mod.LoopedQwen3_5ForCausalLM(vllm_config=vllm_cfg, prefix="")
    cond_gen = mod.LoopedQwen3_5ForConditionalGeneration(vllm_config=vllm_cfg, prefix="model")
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
                extra.input_layernorm.weight.data_ptr()
                == base_layer.input_layernorm.weight.data_ptr()
            )
            assert (
                extra.post_attention_layernorm.weight.data_ptr()
                == base_layer.post_attention_layernorm.weight.data_ptr()
            )
            assert (
                extra.mlp.gate_up_proj.weight.data_ptr()
                == base_layer.mlp.gate_up_proj.weight.data_ptr()
            )
            assert (
                extra.mlp.down_proj.weight.data_ptr() == base_layer.mlp.down_proj.weight.data_ptr()
            )
            if base_layer.layer_type == "linear_attention":
                assert (
                    extra.linear_attn.in_proj_qkvz.weight.data_ptr()
                    == base_layer.linear_attn.in_proj_qkvz.weight.data_ptr()
                )
                assert (
                    extra.linear_attn.out_proj.weight.data_ptr()
                    == base_layer.linear_attn.out_proj.weight.data_ptr()
                )
                extra_prefix = extra.linear_attn.prefix
            else:
                assert (
                    extra.self_attn.qkv_proj.weight.data_ptr()
                    == base_layer.self_attn.qkv_proj.weight.data_ptr()
                )
                assert (
                    extra.self_attn.o_proj.weight.data_ptr()
                    == base_layer.self_attn.o_proj.weight.data_ptr()
                )
                extra_prefix = extra.self_attn.prefix
            assert extra_prefix != base_subprefix
            prefixes_seen.append(extra_prefix)

    assert len(prefixes_seen) == len(set(prefixes_seen))


def _write_test_adapter_ckpt(ckpt_path: Path, *, hidden: int = 16, inter: int = 24, rank: int = 4):
    key_dim = 2 * 4
    val_dim = 4 * 4
    qkv_dim = 2 * key_dim + val_dim
    num_v_heads = 4
    q_dim = 2 * 8 * 2
    o_dim = hidden

    tensors: dict[str, torch.Tensor] = {
        "workspace_entry.norm_s.weight": torch.ones(hidden, dtype=torch.float32),
        "workspace_entry.norm_a.weight": torch.ones(hidden, dtype=torch.float32),
        "workspace_entry.entry_a": 0.05 * torch.randn(rank, 2 * hidden),
        "workspace_entry.entry_b": 0.05 * torch.randn(hidden, rank),
        "workspace_entry.g_state_base": 0.1 * torch.ones(hidden),
        "workspace_entry.g_mix_base": 0.1 * torch.ones(hidden),
        "workspace_entry.g_state_pass": torch.zeros(4, hidden),
        "workspace_entry.g_state_rem": torch.zeros(4, hidden),
        "workspace_entry.g_mix_pass": torch.zeros(4, hidden),
        "workspace_entry.g_mix_rem": torch.zeros(4, hidden),
    }

    def _add_lora(prefix: str, in_dim: int, out_dim: int) -> None:
        tensors[f"{prefix}.lora_a"] = 0.05 * torch.randn(rank, in_dim)
        tensors[f"{prefix}.lora_b"] = 0.05 * torch.randn(out_dim, rank)
        tensors[f"{prefix}.pass_delta"] = torch.zeros(4, rank)
        tensors[f"{prefix}.rem_delta"] = torch.zeros(4, rank)

    for step_idx, layer_type in ((0, "full_attention"), (1, "linear_attention")):
        pfx = f"core_steps.{step_idx}.mixer"
        tensors[f"{pfx}.norm.weight"] = torch.ones(hidden)
        tensors[f"{pfx}.mix_a"] = 0.05 * torch.randn(rank, hidden)
        tensors[f"{pfx}.mix_b"] = 0.05 * torch.randn(hidden, rank)
        tensors[f"{pfx}.gamma"] = 0.1 * torch.ones(hidden)
        tensors[f"{pfx}.delta_kappa"] = 0.05 * torch.ones(hidden)
        if layer_type == "linear_attention":
            _add_lora(f"core_steps.{step_idx}.layer.linear_attn.in_proj_qkv", hidden, qkv_dim)
            _add_lora(f"core_steps.{step_idx}.layer.linear_attn.in_proj_b", hidden, num_v_heads)
            _add_lora(f"core_steps.{step_idx}.layer.linear_attn.in_proj_a", hidden, num_v_heads)
            _add_lora(f"core_steps.{step_idx}.layer.linear_attn.out_proj", hidden, o_dim)
        else:
            _add_lora(f"core_steps.{step_idx}.layer.self_attn.q_proj", hidden, q_dim)
            _add_lora(f"core_steps.{step_idx}.layer.self_attn.o_proj", hidden, o_dim)
        _add_lora(f"core_steps.{step_idx}.layer.mlp.up_proj", hidden, inter)
        _add_lora(f"core_steps.{step_idx}.layer.mlp.down_proj", inter, hidden)

    _add_lora("coda_layers.3.mlp.up_proj", hidden, inter)
    _add_lora("coda_layers.3.mlp.down_proj", inter, hidden)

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


def test_zero_init_and_ckpt_adapter_loading_shapes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(0)
    mod, _ = _install_fake_vllm(monkeypatch)

    zero_cfg = _make_qwen_vllm_config(
        looped_qwen={
            "num_passes": 3,
            "core_start": 1,
            "core_end": 3,
            "coda_lora_layers": 1,
            "mixer_rank": 4,
            "entry_rank": 4,
        }
    )
    zero_lm = mod.LoopedQwen3_5ForCausalLM(vllm_config=zero_cfg, prefix="")
    zero_lm.model.load_loop_adapters()
    assert torch.all(zero_lm.model.workspace_entries[0].gs_eff == 0)
    assert torch.all(zero_lm.model.cross_pass_mixers[0][0].g_eff == 0)
    assert float(zero_lm.model.cd_omega_buf.item()) == 0.0

    ckpt_path = tmp_path / "looped.safetensors"
    _write_test_adapter_ckpt(ckpt_path)
    ckpt_cfg = _make_qwen_vllm_config(looped_qwen={"ckpt_path": str(ckpt_path)})
    ckpt_lm = mod.LoopedQwen3_5ForCausalLM(vllm_config=ckpt_cfg, prefix="")
    ckpt_lm.load_weights([])

    assert isinstance(ckpt_lm.model.loop_pass_layers[0][0].self_attn.qkv_proj, SlicedLoRALinear)
    assert isinstance(
        ckpt_lm.model.loop_pass_layers[0][1].linear_attn.in_proj_qkvz, SlicedLoRALinear
    )
    assert isinstance(ckpt_lm.model.layers[3].mlp.gate_up_proj, SlicedLoRALinear)
    assert float(ckpt_lm.model.cd_omega_buf.item()) == pytest.approx(0.15)
    assert torch.count_nonzero(ckpt_lm.model.workspace_entries[0].gs_eff) > 0


def test_step_by_step_matches_single_shot_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    torch.manual_seed(42)
    mod, _ = _install_fake_vllm(monkeypatch)

    ckpt_path = tmp_path / "looped.safetensors"
    _write_test_adapter_ckpt(ckpt_path)
    vllm_cfg = _make_qwen_vllm_config(looped_qwen={"ckpt_path": str(ckpt_path)})
    lm = mod.LoopedQwen3_5ForCausalLM(vllm_config=vllm_cfg, prefix="")
    lm.load_weights([])

    input_ids = torch.tensor([1, 5, 9, 2, 7], dtype=torch.long)
    positions = torch.tensor([0, 1, 2, 0, 1], dtype=torch.long)

    with torch.no_grad():
        ref_out = lm(input_ids, positions)

    states_by_request: dict[str, dict[int, object]] = {}
    spans_a = [
        LoopSpan("req-a", token_start=0, token_count=3, depth=0, prefill=True),
        LoopSpan("req-b", token_start=0, token_count=2, depth=0, prefill=True),
    ]

    with torch.no_grad():
        tok = loop_execution.set(
            LoopExecution(LoopOp.PRELUDE, tuple(spans_a), states_by_request, {})
        )
        try:
            lm(input_ids, positions)
        finally:
            loop_execution.reset(tok)

        assert isinstance(states_by_request["req-a"][0], LoopedCoreState)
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
        assert st_a.anchor.shape == (3, 16)
        assert st_a.m0 is not None and st_a.m0.shape == (3, 16)
        assert st_a.m_prev is not None and st_a.m_prev.shape == (3, 16)
        assert st_a.m_penult is not None and st_a.m_penult.shape == (3, 16)

        coda_spans = (
            LoopSpan("req-a", token_start=0, token_count=3, depth=3, prefill=True, sample=True),
            LoopSpan("req-b", token_start=0, token_count=2, depth=3, prefill=True, sample=True),
        )
        tok = loop_execution.set(LoopExecution(LoopOp.CODA, coda_spans, states_by_request, {}))
        try:
            step_out = lm(None, positions)
        finally:
            loop_execution.reset(tok)

    assert torch.allclose(step_out, ref_out, atol=1e-6, rtol=1e-5)
    assert states_by_request == {"req-a": {}, "req-b": {}}


def test_real_vllm_qwen3_5_gdn_cpu_smoke():
    vllm = pytest.importorskip(
        "vllm",
        reason="vllm is not installed in this environment; real Qwen3.5 GDN layers require vllm",
    )
    if not torch.cuda.is_available():
        pytest.skip(
            f"vllm {getattr(vllm, '__version__', 'installed')} GDN linear-attention kernels "
            "cannot execute on CPU without CUDA"
        )
