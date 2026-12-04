# LISTEN, full set: per-item predictions (DuplexJev-32B-Para v1.3)

Per-item predictions of DuplexJev-32B-Para v1.3 on the four audio-only conditions of
[LISTEN](https://huggingface.co/datasets/VibeCheck1/LISTEN_full) (Chen, Elsner, Perrault; EACL 2026).
These are the predictions behind the 38.9 four-condition mean we report.

| Condition | `experiment_type` | Items | Accuracy (%) |
|---|---|---:|---:|
| Neutral text (NT) | 1 | 4,286 | 50.61 |
| Emotion-matched, audio (EM) | 2B | 3,942 | 36.94 |
| Emotion-mismatched, audio (EMM) | 3B | 486 | 39.92 |
| Paralinguistic, no lexical content (PARA) | 4 | 975 | 28.10 |
| **Mean of the four** | | | **38.89** |

## What "full set" means here

Every item of `VibeCheck1/LISTEN_full` with these four `experiment_type` values, from **both** HF
splits (`train` and `test`). We did not train on LISTEN, so we scored all items. Accuracy on the
`test` split only: NT 48.95 (n=858), EM 35.38 (n=814), EMM 38.10 (n=105); PARA has no `test` items.
Each row carries `hf_split` and `hf_id`, so any subset can be rescored.

## Files

- `predictions.csv` — one row per item: `hf_split`, `hf_id`, `experiment_type`, `condition`,
  `dataset_source`, `gold_answer`, `predicted_answer`, `correct`, `choices` (`|`-separated, in the
  dataset's order), `choice_probs` (same order).
- `predictions.jsonl` — the same rows, plus the item's `question`.
- `summary.json` — counts and accuracy per condition.

## Protocol

- Model: DuplexJev-32B-Para v1.3 (checkpoint `nvsc32b`, PyTorch).
- Input: the item's audio (resampled to 16 kHz), the dataset's own `question` and `choices`.
  The transcript is **not** given.
- Prompt: `The user said: <audio>\n\n{question}\n\nOptions:\nA. ...\nB. ...\n\nAnswer with only the letter of the correct option.`
- Readout: softmax over the option-letter tokens at the next position (no free-form generation).
  Options are shown in all n cyclic rotations; the probabilities are averaged back to the original
  option order, and the prediction is the argmax. `choice_probs` holds these averaged probabilities.

## Caveats

- ESD and CREMA-D (sources inside the neutral-text condition) are in our training data.
- Rotation averaging is our protocol; models we compared through APIs were asked once, in the
  original option order (see `../paraling_compare`).
