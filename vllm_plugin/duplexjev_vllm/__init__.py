"""vLLM plugin for DuplexJev speech-decision models (https://github.com/adventists-ai/duplexjev).

Registered as a `vllm.general_plugins` entry point: `pip install duplexjev-vllm`, then
`vllm serve adventists-ai/DuplexJev-27B`.
"""
__version__ = "0.5.0"

ARCH = "DuplexJevForConditionalGeneration"
ARCHS = {ARCH: "duplexjev_vllm.model:DuplexJevForConditionalGeneration",
         "DuplexJevHybridForConditionalGeneration": "duplexjev_vllm.model:DuplexJevHybridForConditionalGeneration",
         "DuplexJevGemmaForConditionalGeneration": "duplexjev_vllm.model:DuplexJevGemmaForConditionalGeneration",
         "DuplexJevVisionForConditionalGeneration": "duplexjev_vllm.vision_model:DuplexJevVisionForConditionalGeneration"}


def register():
    from transformers import AutoConfig

    from .configuration_qwen3_asr_encoder import Qwen3ASREncoderConfig

    try:
        AutoConfig.register(Qwen3ASREncoderConfig.model_type, Qwen3ASREncoderConfig)
    except ValueError:
        pass  # already registered in this process

    from vllm import ModelRegistry

    supported = ModelRegistry.get_supported_archs()
    try:
        from vllm.model_executor.models.interfaces import IsHybrid  # noqa: F401
        hybrid_ok = True
    except ImportError:
        hybrid_ok = False

    for arch, path in ARCHS.items():
        if arch == "DuplexJevHybridForConditionalGeneration" and not hybrid_ok:
            continue  # this vLLM build has no hybrid (gated-delta-net) support
        if arch not in supported:
            ModelRegistry.register_model(arch, path)
