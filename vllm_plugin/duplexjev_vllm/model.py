"""vLLM model for DuplexJev checkpoints: Qwen3-ASR audio encoder + Ultravox-style projector + a vLLM text model.

Everything except the audio tower and the preprocessing is vLLM's own Ultravox implementation.
"""
from functools import lru_cache

from transformers import AutoTokenizer, WhisperFeatureExtractor

import vllm.model_executor.models.ultravox as U
from vllm.multimodal import MULTIMODAL_REGISTRY

import torch
import torch.nn.functional as F

from .modeling_qwen3_asr_encoder import Qwen3ASREncoder, _get_feat_extract_output_lengths
from .processing import DuplexJevProcessor


class DuplexJevAudioTower(Qwen3ASREncoder):
    """Qwen3-ASR encoder with the (features, lens) -> hidden_states call used by vLLM's Ultravox."""

    def forward(self, input_features, audio_lens=None):
        h = super().forward(input_features, audio_len=audio_lens).last_hidden_state
        # The encoder pads its output to the longest valid clip in the call; vLLM concatenates several calls, so
        # pad every call to the length implied by the (shared) padded mel length instead.
        n = int(_get_feat_extract_output_lengths(torch.tensor(input_features.shape[-1]), self.n_window))
        if h.shape[1] < n:
            h = F.pad(h, (0, 0, 0, n - h.shape[1]))
        return h[:, :n]


def _make_tower(*, vllm_config, prefix: str = "", enable_pp: bool = False):
    return DuplexJevAudioTower(vllm_config.model_config.hf_config)


@lru_cache(maxsize=8)
def _processor(model: str, revision, trust_remote_code: bool, stack_factor: int, ds: int, full: bool = False,
               align: bool = True):
    fe = WhisperFeatureExtractor.from_pretrained(model, revision=revision)
    tok = AutoTokenizer.from_pretrained(model, revision=revision, trust_remote_code=trust_remote_code)
    return DuplexJevProcessor(fe, tok, stack_factor=stack_factor, encoder_ds_factor=ds, full_length=full, align=align)


class DuplexJevProcessingInfo(U.UltravoxProcessingInfo):
    def get_hf_processor(self, **kwargs):
        mc = self.ctx.model_config
        cfg = mc.hf_config
        p = _processor(mc.model, mc.revision, mc.trust_remote_code,
                       cfg.stack_factor, int(getattr(cfg.audio_config, "encoder_ds_factor", 8)),
                       bool(getattr(cfg, "audio_full_length", False)),
                       bool(getattr(cfg, "audio_align", "Hybrid" not in (cfg.architectures or [""])[0])))
        p.audio_token_replacement = U._AUDIO_PLACEHOLDER_OVERRIDE
        p.audio_replacement_token_id = cfg.audio_token_index
        return p


@MULTIMODAL_REGISTRY.register_processor(U.UltravoxMultiModalProcessor, info=DuplexJevProcessingInfo,
                                        dummy_inputs=U.UltravoxDummyInputsBuilder)
class DuplexJevForConditionalGeneration(U.UltravoxModel):
    def __init__(self, *, vllm_config, prefix: str = ""):
        orig = U.UltravoxWhisperEncoder
        U.UltravoxWhisperEncoder = _make_tower
        try:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        finally:
            U.UltravoxWhisperEncoder = orig


class DuplexJevGemmaForConditionalGeneration(DuplexJevForConditionalGeneration):
    """DuplexJev on a Gemma-4 language model.

    Two differences from the Qwen models, both from how the connector was trained:
    - the audio soft tokens are wrapped in Gemma's native audio markers, ``<|audio>`` ... ``<audio|>``;
    - the projector output is multiplied by ``audio_embed_scale`` (3.0) before it enters the LLM, which puts the audio
      tokens at about the RMS of Gemma's (sqrt(hidden)-scaled) text embeddings.
    """

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int):
        if modality.startswith("audio"):
            return "<|audio><|audio|><audio|>"
        raise ValueError("Only audio modality is supported")

    def __init__(self, *, vllm_config, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._audio_embed_scale = float(getattr(vllm_config.model_config.hf_config, "audio_embed_scale", 3.0))

    def embed_multimodal(self, **kwargs):
        emb = super().embed_multimodal(**kwargs)
        s = self._audio_embed_scale
        if s == 1.0 or emb is None or len(emb) == 0:
            return emb
        return type(emb)(e * s for e in emb) if not isinstance(emb, torch.Tensor) else emb * s


# DuplexJev-27B (v2.0): Qwen3.8-27B is a hybrid language model (attention + gated-delta-net recurrent layers). vLLM only
# allocates the recurrent-state cache when the top-level model class declares IsHybrid, so the plain wrapper fails at
# start-up. Imported lazily so that older vLLM builds without these helpers still load the other architectures.
try:
    from vllm.model_executor.layers.mamba.mamba_utils import (MambaStateCopyFuncCalculator, MambaStateDtypeCalculator,
                                                              MambaStateShapeCalculator)
    from vllm.model_executor.models.interfaces import IsHybrid, SupportsMRoPE
except ImportError:  # pragma: no cover - vLLM without gated-delta-net support
    IsHybrid = None

if IsHybrid is not None:
    class DuplexJevHybridForConditionalGeneration(DuplexJevForConditionalGeneration, IsHybrid, SupportsMRoPE):
        """DuplexJev on a hybrid (attention + gated-delta-net) language model, e.g. DuplexJev-27B."""

        # Qwen3.8 uses M-RoPE; with audio only, every token (text and audio soft tokens) sits at its sequence index on
        # all three axes, the same positions the text-only model and the training code use.
        def get_mrope_input_positions(self, input_tokens, mm_features):
            positions = torch.arange(len(input_tokens), dtype=torch.long)
            return positions.unsqueeze(0).expand(3, -1), 0

        @classmethod
        def get_mamba_state_dtype_from_config(cls, vllm_config):
            cc = vllm_config.cache_config
            return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
                vllm_config.model_config.dtype, cc.mamba_cache_dtype, cc.mamba_ssm_cache_dtype)

        @classmethod
        def get_mamba_state_shape_from_config(cls, vllm_config):
            c = vllm_config.model_config.hf_text_config
            n = vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config else 0
            return MambaStateShapeCalculator.gated_delta_net_state_shape(
                vllm_config.parallel_config.tensor_parallel_size, c.linear_num_key_heads, c.linear_num_value_heads,
                c.linear_key_head_dim, c.linear_value_head_dim, c.linear_conv_kernel_dim, n)

        @classmethod
        def get_mamba_state_copy_func(cls):
            return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()
