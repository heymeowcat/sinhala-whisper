---
language:
  - si
license: cc-by-sa-4.0
library_name: transformers
tags:
  - whisper
  - automatic-speech-recognition
  - sinhala
datasets:
  - heymeowcat/SinhalaASR-Bench
metrics:
  - wer
  - cer
base_model: openai/whisper-{{SIZE}}
pipeline_tag: automatic-speech-recognition
---

# sinhala-whisper-{{SIZE}}

Whisper {{SIZE}} fine-tuned for **Sinhala** (`si`), part of a family released
with the [`SinhalaASR-Bench`](https://huggingface.co/datasets/heymeowcat/SinhalaASR-Bench)
benchmark.

<!-- One paragraph. What it is, what it beats, what it does not do. No adjectives
     you cannot defend with a number. -->

## Results

WER with bootstrap 95% confidence intervals on `SinhalaASR-Bench`. Beam size 5,
no external LM, VAD chunking at silence for long audio.

| Track | Utterances | Hours | WER % | 95% CI | CER % | Notes |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| `read` (OpenSLR-52 test) | | | | | | read speech, 16 kHz |
| `community` (Common Voice-si) | | | | | | phone mics, accents |
| `wild` (broadcast/conversational) | | | | | | human-transcribed |
| **all** | | | | | | headline number |

For comparability with previous work, also on `SinhaSpeech/sinhala-asr-data`
`stratified_v7` test:

| Test set | WER % | CER % |
| --- | ---: | ---: |
| `stratified_v7` test (15,860 utts) | | |

Reference points from other releases are omitted here deliberately: their reported
numbers come from splits that are not published, so they cannot be compared to
this table without re-scoring them on it.

Deployment artifacts (same weights, different format):

| Format | WER % (read) | Size | Notes |
| --- | ---: | ---: | --- |
| `transformers` fp32/bf16 | — | | reference |
| CTranslate2 `int8_float16` | — | | `faster-whisper` |
| GGUF `q5_0` | — | | `whisper.cpp` |

Quantisation cost must stay within ~0.3 abs WER; if it does not, that row is a
bug, not a trade-off.

## Usage

```python
from transformers import pipeline

pipe = pipeline(
    "automatic-speech-recognition",
    model="heymeowcat/sinhala-whisper-{{SIZE}}",
    chunk_length_s=30,
)
print(pipe("audio.wav", generate_kwargs={"language": "si", "task": "transcribe"})["text"])
```

<!-- BEGIN EXTRA FORMATS -->
`faster-whisper` (recommended for anything long):

```python
from faster_whisper import WhisperModel

model = WhisperModel("heymeowcat/sinhala-whisper-{{SIZE}}-ct2", device="cuda", compute_type="int8_float16")
segments, _ = model.transcribe("audio.wav", language="si", task="transcribe", beam_size=5)
print(" ".join(s.text.strip() for s in segments))
```

`whisper.cpp`:

```bash
whisper-cli -m ggml-sinhala-{{SIZE}}-q5_0.bin -l si -f audio.wav
```
<!-- END EXTRA FORMATS -->

## What it does not do

- **No timestamps** in the published configs (timestamps cost WER). A
  timestamp-capable variant, if released, is a separate repo.
- **No punctuation guarantee.** Sinhala punctuation is inconsistent across
  training sources; output punctuation should be treated as advisory.
- **Code-switched Sinhala/English is the weak spot.** Real speech mixes
  English heavily; read-speech WER flatters the model.
- **Long audio needs VAD chunking**, not fixed 30 s slices.
  `sinhala_asr.inference.chunk_long_audio` (the `--chunk-long` evaluator flag
  uses it) cuts at the quietest frame near each boundary; done badly, chunking
  manufactures errors that look like model errors.
- Numbers, dates and names are the dominant error class. See the error
  analysis below.

## Training

| | |
| --- | --- |
| Base | `openai/whisper-{{SIZE}}` |
| Data | OpenSLR-52 (CC-BY-SA-4.0), Common Voice-si (CC0), <!-- + tiers --> |
| Hours | |
| Splits | speaker-disjoint, frozen in `splits.json` (seed 42) |
| Epochs / LR / batch | |
| Precision | bf16 autocast, full fp32 master weights |
| Hardware | |
| Label normalisation | `canonical_label` (keeps ZWJ/ZWNJ, geminates) |
| Eval normalisation | `normalize_for_eval` (strips punctuation/case) |

## Error analysis

<!-- Three to five concrete, quoted examples: a geminate confusion, a
     code-switch, an English proper noun, a number. Quote reference and
     hypothesis. This section is why people trust the model card. -->

## Licence

Weights: **CC-BY-SA-4.0**, because the dominant training corpus (OpenSLR-52) is
CC-BY-SA-4.0 and a fine-tune is plausibly a derivative work. Attribution:
Kjartansson et al., *Crowd-Sourced Speech Corpora for Javanese, Sundanese,
Sinhala, Nepali, and Bangladeshi Bengali*, SLTU 2018.

If you need a permissive licence for commercial use, talk to a lawyer about
whether ShareAlike reaches the weights in your jurisdiction. Do not assume it
does or does not.

## Citation

```bibtex
@misc{sinhala-whisper,
  title  = {sinhala-whisper: open Sinhala ASR and the SinhalaASR-Bench benchmark},
  author = {heymeowcat},
  year   = {2026},
  url    = {https://huggingface.co/heymeowcat/sinhala-whisper-{{SIZE}}}
}
```
