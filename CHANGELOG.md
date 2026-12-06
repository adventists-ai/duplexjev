# Changelog

## duplexjev-vllm 0.5.1 (2026-12-06)

- Docs only: DuplexJev-27B must be served with `--chat-template-content-format string` (otherwise every audio request
  returns HTTP 400). The serve commands in the plugin README (PyPI page) and the main README now include it.

## duplexjev-vllm 0.5.0 (2026-12)

- **DuplexJev-27B (v2.0) support.** New architecture `DuplexJevHybridForConditionalGeneration` for hybrid language models
  (attention + gated-delta-net layers, e.g. Qwen3.8-27B): declares `IsHybrid` so vLLM allocates the recurrent-state
  cache, and M-RoPE positions for audio-only prompts. Registered only when the installed vLLM supports hybrid models;
  older vLLM builds keep loading the other DuplexJev architectures.
- New `"audio_align"` setting: right-padding each clip to a whole number of audio tokens is now optional. It stays on for
  the existing checkpoints and is off by default for the hybrid architecture, which was trained without it.
  `DJ_ALIGN=1/0` overrides the config either way.
- Checked on DuplexJev-27B against the build used for its published evaluations: identical scores.

## 0.7.1 (2026-11-30)

- **Fix: Qwen3-ASR encoder positional embedding under transformers ≥ 5.** The encoder's sinusoidal positional embedding is a
  non-persistent buffer (derived math, not stored in checkpoints). With transformers ≥ 5, `from_pretrained()` could leave it
  uninitialised (all-zero or NaN), silently removing position information from the encoder (NaN makes the output unusable).
  The vendored encoder (`duplexjev/_uv`, `duplexjev/research/encoder`, `vllm_plugin`) now detects this and recomputes the
  buffer; outputs match the original Qwen3-ASR-0.6B encoder again (cosine 1.000). The same fix is live in the Hugging Face
  encoder repos (`adventists-ai/Qwen3-ASR-0.6B-Encoder`, `-XAttn`), so the research connectors pick it up automatically.
  Installs that follow the docs (`duplexjev[speech]`, transformers 4.51–4.55) and the `vision` path (encoder built directly)
  were not affected.
