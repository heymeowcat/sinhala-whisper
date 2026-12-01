# Method

Facts needed to reproduce `SinhalaASR-Bench`. All numbers come from files in
this repository (`data/manifests/splits.json`) and from the run outputs
described under *Reproduce*.

## Corpus

OpenSLR-52 (SLTU 2018), CC-BY-SA-4.0: 185,293 utterances, 224.5 h of read
Sinhala speech, 16 kHz mono FLAC. Decoded with `soundfile`; 0 decode errors.

| split | utterances | hours |
| --- | ---: | ---: |
| train | 171,926 | 207.1 |
| dev | 4,075 | 4.9 |
| test | 9,292 | 11.2 |

Splits are speaker-disjoint and reproducible; `splits.json` records the
assignment fingerprint `555d966496382441`. Manifest rows carry `id`, `source`,
`text`, `audio`, `duration`, `speaker`, `split`.

## Text

Two normalisations, defined in `src/sinhala_asr/text.py`:

- `canonical_label` — training targets. Keeps zero-width joiners, geminates and
  punctuation.
- `normalize_for_eval` — scoring. Strips punctuation, collapses whitespace,
  lowercases Latin. Used identically for every system in the benchmark.

Median utterance 4.0 s, p99 10.0 s; 2 clips exceed 30 s.

## Metrics

Defined in `src/sinhala_asr/scoring.py`, reported by `sinhala_asr.evaluate`:

| metric | definition |
| --- | --- |
| WER | `jiwer.process_words` on normalised text, references as annotated |
| CER | `jiwer.process_characters` on normalised text, spaces included |
| CER-ns | character error rate after removing all whitespace from both sides |

Corpus-level rates are sums of errors divided by sums of reference units. A
per-utterance median CER-ns and a word-count-mismatch rate are also reported.
Confidence intervals are 1,000 bootstrap resamples of utterances, seed 0.

WER is the headline because published Sinhala results report it. CER-ns isolates
text accuracy from word-boundary disagreement: `අපගේ` and `අප ගේ` are the same
word written two ways, and a mid-training checkpoint here had 57% WER against a
7.6% median per-utterance CER-ns.

## Inference

`src/sinhala_asr/inference.py`: 30 s Whisper windows, `language=si`,
`task=transcribe`, no external LM. Beam size and chunking are recorded in every
`metrics.json` under `settings`. Generation uses the checkpoint's own
`generation_config`.

## Reproduce

```bash
python -m sinhala_asr.prepare openslr52 --raw data/raw/slr52
powershell -ExecutionPolicy Bypass -File scripts/prepare_corpus.ps1
python -m sinhala_asr.evaluate --model <model> --split test --num-beams 5 \
  --out-dir reports/<run>
python scripts/publish.py --run <run> --model-dir final --repo heymeowcat/<model>
```

## Licences

Code: Apache-2.0 (`LICENSE`). Model weights and benchmark derivatives:
CC-BY-SA-4.0 (`LICENSE-WEIGHTS.txt`), inherited from OpenSLR-52.
