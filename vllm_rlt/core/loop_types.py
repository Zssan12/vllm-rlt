"""Work units exchanged between the loop scheduler and the model runner."""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

# Source: LoopedRuntimeConfig default in jasontitus/loopedqwen.
DEFAULT_LOOPED_QWEN_NUM_PASSES = 3

_LOOPED_QWEN4_MODEL_TYPES = ("qwen4_exp_text", "qwen4_exp", "qwen4_moe_text", "qwen4_moe")


def _read_field(obj: object, key: str, default=None):
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _resolve_looped_qwen_num_passes(looped: object) -> int:
    env_passes = os.environ.get("VLLM_LOOPED_NUM_PASSES", "").strip()
    if env_passes:
        return int(env_passes)
    num_passes = _read_field(looped, "num_passes")
    if num_passes is not None:
        return int(num_passes)
    ckpt_path = _read_field(looped, "ckpt_path") or os.environ.get("VLLM_LOOPED_CKPT")
    if ckpt_path:
        meta_path = Path(str(ckpt_path)).with_suffix(".json")
        if meta_path.is_file():
            with meta_path.open("r", encoding="utf-8") as handle:
                meta = json.load(handle)
            meta_cfg = meta.get("loop_config", meta) if isinstance(meta, Mapping) else {}
            if isinstance(meta_cfg, Mapping) and meta_cfg.get("num_passes") is not None:
                return int(meta_cfg["num_passes"])
    return DEFAULT_LOOPED_QWEN_NUM_PASSES


class LoopOp(StrEnum):
    PRELUDE = "prelude"
    CORE = "core"
    CODA = "coda"


@dataclass(frozen=True, slots=True)
class LoopLayout:
    num_loops: int
    has_prelude: bool
    has_coda: bool
    variable_depth: bool
    early_exit: bool = False

    @property
    def first_op(self) -> LoopOp:
        return LoopOp.PRELUDE if self.has_prelude else LoopOp.CORE

    @classmethod
    def from_model_config(cls, model_config) -> "LoopLayout":
        text = model_config.hf_text_config
        if text.model_type == "ouro":
            return cls(text.total_ut_steps, False, False, True, early_exit=True)
        loop = getattr(text, "loop_config", None)
        if loop and hasattr(text, "num_loop_passes"):
            return cls(text.num_loop_passes, True, True, loop["is_varloop"])
        if text.model_type in _LOOPED_QWEN4_MODEL_TYPES:
            looped = getattr(text, "looped_qwen", None)
            if looped is None:
                looped = getattr(getattr(model_config, "hf_config", None), "looped_qwen", None)
            if looped is not None:
                return cls(_resolve_looped_qwen_num_passes(looped), True, True, False)
        raise ValueError(f"the rlt scheduler does not support model type {text.model_type!r}")


@dataclass(frozen=True, slots=True)
class LoopSpan:
    """A contiguous range of token positions at one loop depth."""

    request_id: str
    token_start: int
    token_count: int
    depth: int
    prefill: bool = False
    last_core: bool = False
    sample: bool = False
    exit_threshold: float | None = None
    min_loops: int = 1
    propose_draft: bool = False
    draft_coda: bool = False
    input_token: int | None = None
    coda_remainder: int = 0
    chunk_id: int = 0
    explicit_position: bool = False
    block_start: int | None = None

    def __post_init__(self) -> None:
        if self.token_start < 0 or self.token_count < 1 or self.depth < 0:
            raise ValueError("loop span needs a nonnegative start and depth and positive count")
        if self.coda_remainder < 0 or (self.coda_remainder and (not self.prefill or self.sample)):
            raise ValueError("a CODA remainder requires a nonsampling prefill prefix")

    @property
    def token_end(self) -> int:
        return self.token_start + self.token_count

    @property
    def check_exit(self) -> bool:
        return self.exit_threshold is not None

    @property
    def verifies_block(self) -> bool:
        return self.block_start is not None and self.token_count > 1
