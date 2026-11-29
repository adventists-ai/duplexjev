# Changelog

## 0.7.1 (2026-11-30)

- **Fix: Qwen3-ASR encoder positional embedding under transformers ≥ 5.** The encoder's sinusoidal positional embedding is a
  non-persistent buffer (derived math, not stored in checkpoints). With transformers ≥ 5, `from_pretrained()` could leave it
  uninitialised (all-zero or NaN), silently removing position information from the encoder (NaN makes the output unusable).
  The vendored encoder (`duplexjev/_uv`, `duplexjev/research/encoder`, `vllm_plugin`) now detects this and recomputes the
  buffer; outputs match the original Qwen3-ASR-0.6B encoder again (cosine 1.000). The same fix is live in the Hugging Face
  encoder repos (`adventists-ai/Qwen3-ASR-0.6B-Encoder`, `-XAttn`), so the research connectors pick it up automatically.
  Installs that follow the docs (`duplexjev[speech]`, transformers 4.51–4.55) and the `vision` path (encoder built directly)
  were not affected.
