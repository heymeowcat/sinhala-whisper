# sinhala-whisper

Training, evaluation and release pipeline for open Sinhala Whisper ASR models,
published with a frozen, speaker-disjoint benchmark.

- Code: this repository, Apache-2.0.
- Weights: CC-BY-SA-4.0, inherited from OpenSLR-52.
- Method, splits and metrics: [METHOD.md](METHOD.md).
- Hugging Face: `heymeowcat/SinhalaASR-Bench` (dataset) and model repos under
  `heymeowcat/`, published after evaluation.

## Setup

Python 3.10-3.12. A CUDA 12.8 build of torch is expected:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/bootstrap.ps1
```

The exact versions behind the released weights are pinned in
[`constraints.txt`](constraints.txt) (Python 3.12.15, torch 2.11.0+cu128,
transformers 5.23.0); `python scripts/freeze_env.py` regenerates it.

## Data

OpenSLR-52 is ~14.6 GB of resumable zips; `fetch_slr52.py` downloads and
extracts them. The rest of the pipeline is one idempotent pass:

```powershell
python scripts/fetch_slr52.py --out data/raw/slr52
powershell -ExecutionPolicy Bypass -File scripts/prepare_corpus.ps1
```

This indexes 185,293 utterances (224.5 h), writes the speaker-disjoint split,
probes every FLAC and writes `reports/qc.md`.

| split | utterances | hours |
| --- | ---: | ---: |
| train | 171,926 | 207.1 |
| dev | 4,075 | 4.9 |
| test | 9,292 | 11.2 |

## Train and evaluate

```powershell
python -m sinhala_asr.train --config configs/smoke.yaml
python -m sinhala_asr.train --config configs/small_full_12gb.yaml
python -m sinhala_asr.evaluate --model runs/small-full/final --split test --num-beams 5
python scripts/error_analysis.py reports/small-full/predictions.jsonl \
  --out reports/small-full/error_analysis.md
```

`small_full_12gb.yaml`: whisper-small, batch 4 x 8 accumulation, bf16, 6 epochs.

## Export and publish

```powershell
python -m sinhala_asr.export_ct2 --model runs/small-full/final \
  --out dist/small-ct2 --quant int8_float16
python -m sinhala_asr.export_gguf --model runs/small-full/final \
  --out dist/small-q5_0.gguf --quant q5_0
python scripts/make_bench.py --manifests data/manifests \
  --repo heymeowcat/SinhalaASR-Bench
python scripts/publish.py --run runs/small-full --model-dir final \
  --repo heymeowcat/whisper-small-sinhala
```

`publish.py` stages weights, a card rendered from the measured files, the
licence and optional exports into `dist/release/`, then writes the exact
`huggingface-cli upload` commands to `PUSH.md`. It does not upload by itself.

## Layout

```
src/sinhala_asr/   data, training, inference, scoring, evaluation, export
scripts/           corpus prep, throughput benchmarks, publishing
configs/           training configurations
tests/             smoke test
templates/         model card template used by scripts/publish.py
```

## Licences

| artefact | licence |
| --- | --- |
| code in this repository | Apache-2.0 (`LICENSE`) |
| released model weights and benchmark derivatives | CC-BY-SA-4.0 (`LICENSE-WEIGHTS.txt`) |

OpenSLR-52 is CC-BY-SA-4.0. Share-alike therefore applies to the weights.
