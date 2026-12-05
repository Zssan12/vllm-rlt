"""vLLM general plugin entry point."""


def register() -> None:
    from vllm.model_executor.models import ModelRegistry

    from vllm_rlt.compat.request_patch import replace_request_class

    replace_request_class()
    ModelRegistry.register_model(
        "Inkling2LoopForConditionalGeneration",
        "vllm_rlt.models.inkling2.model:LoopInklingForConditionalGeneration",
    )
    ModelRegistry.register_model("OuroForCausalLM", "vllm_rlt.models.ouro:LoopOuroForCausalLM")
    ModelRegistry.register_model(
        "LoopedQwen4ExpForCausalLM",
        "vllm_rlt.models.looped_qwen4:LoopedQwen4ExpForCausalLM",
    )
    ModelRegistry.register_model(
        "LoopedQwen4ExpForConditionalGeneration",
        "vllm_rlt.models.looped_qwen4:LoopedQwen4ExpForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "LoopedQwen4MoeForCausalLM",
        "vllm_rlt.models.looped_qwen4:LoopedQwen4ExpForCausalLM",
    )
    ModelRegistry.register_model(
        "LoopedQwen4MoeForConditionalGeneration",
        "vllm_rlt.models.looped_qwen4:LoopedQwen4ExpForConditionalGeneration",
    )
