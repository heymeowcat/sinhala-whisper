"""Fine-tune Whisper for Sinhala.

    python -m sinhala_asr.train --config configs/turbo_lora.yaml

Designed to run on anything from a 12 GB consumer card (LoRA, turbo/small) to
a rented A100 (full fine-tune, large-v3).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from . import configure_stdio
from .data import DataCollatorWhisper, WhisperDataset, rows_for_split
from .text import normalize_for_eval

TOTAL_CPUS = os.cpu_count() or 4


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    model: str = "openai/whisper-large-v3-turbo"
    manifests: str = "data/manifests"
    output_dir: str = "runs/turbo-lora"
    language: str = "si"
    task: str = "transcribe"

    epochs: float = 3.0
    max_steps: int = -1
    lr: float = 1e-5
    batch_size: int = 8
    grad_accum: int = 2
    warmup_steps: int = 500
    warmup_ratio: float = 0.0
    weight_decay: float = 0.01
    scheduler: str = "linear"
    label_smoothing: float = 0.0

    precision: str = "auto"  # auto | bf16 | fp16 | fp32
    gradient_checkpointing: bool = True
    freeze_encoder: bool = False
    attn_implementation: str = ""  # "" | sdpa | flash_attention_2 | eager

    lora: bool = False
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_targets: str = "q_proj,v_proj,k_proj,out_proj,fc1,fc2"

    speed_prob: float = 0.0
    noise_prob: float = 0.0
    prepend_prefix: bool = True
    max_audio_s: float = 30.0
    fast_mel: bool = True

    eval_steps: int = 500
    save_steps: int = 500
    save_total_limit: int = 3
    logging_steps: int = 25
    eval_batch_size: int = 8
    dataloader_workers: int = min(8, TOTAL_CPUS)
    # Threads per dataloader worker. 0 leaves torch's default; with multiple
    # workers that oversubscribes the CPU. 1 is the measured fast setting.
    worker_threads: int = 1
    generation_max_length: int = 225
    early_stopping_patience: int = 5

    seed: int = 42
    report_to: str = "none"
    resume_from: str = ""
    max_train_samples: int = 0
    max_eval_samples: int = 0
    dataloader_pin_memory: bool = True

    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str | Path) -> "TrainConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f for f in cls.__dataclass_fields__}
        kwargs = {k: v for k, v in data.items() if k in known}
        # PyYAML follows YAML 1.1: `1e-5` is a *string*, `1.0e-5` is a float.
        # Coerce to the declared default type so a config can never poison the
        # optimizer with a string learning rate.
        defaults = cls()
        for k, v in list(kwargs.items()):
            default = getattr(defaults, k)
            if isinstance(default, bool):
                if isinstance(v, str):
                    kwargs[k] = v.strip().lower() in {"1", "true", "yes", "on"}
            elif isinstance(default, int) and not isinstance(v, bool):
                kwargs[k] = int(v)
            elif isinstance(default, float):
                kwargs[k] = float(v)
        return cls(**kwargs)


def resolve_precision(cfg: TrainConfig) -> tuple[bool, bool]:
    if cfg.precision == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return False, True
        if torch.cuda.is_available():
            return True, False
        return False, False
    if cfg.precision == "bf16":
        return False, True
    if cfg.precision == "fp16":
        return True, False
    return False, False


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def build_compute_metrics(processor):
    import jiwer

    def compute_metrics(pred) -> dict[str, float]:
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        # The Trainer pads shorter generations with -100; the tokenizer cannot
        # decode negative ids, so map them to the pad token.
        pred_ids = np.where(pred_ids < 0, processor.tokenizer.pad_token_id, pred_ids)
        label_ids = np.where(label_ids == -100, processor.tokenizer.pad_token_id, label_ids)

        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.batch_decode(label_ids, skip_special_tokens=True)

        refs = [normalize_for_eval(s) for s in label_str]
        hyps = [normalize_for_eval(s) for s in pred_str]
        pairs = [(r, h) for r, h in zip(refs, hyps) if r]
        if not pairs:
            return {"wer": 100.0, "cer": 100.0, "cer_nospace": 100.0}
        r_list, h_list = zip(*pairs)
        # Percentages, matching sinhala_asr.evaluate.
        return {
            "wer": 100 * float(jiwer.wer(list(r_list), list(h_list))),
            "cer": 100 * float(jiwer.cer(list(r_list), list(h_list))),
            # Whitespace-insensitive CER; see METHOD.md.
            "cer_nospace": 100
            * float(
                jiwer.cer(
                    ["".join(r.split()) for r in r_list],
                    ["".join(h.split()) for h in h_list],
                )
            ),
        }

    return compute_metrics


def preprocess_logits_for_metrics(logits, labels):
    """For ``predict_with_generate=False`` only; never pass when generating.

    With generation the Trainer already returns token ids, and this hook would
    argmax over the sequence axis and replace the ids with indices.
    """
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def _sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Seeded random subset, in manifest order so batching stays deterministic."""
    import random

    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(rows)), n))
    return [rows[i] for i in idx]


def _restore_suppress_tokens(generation_config, base_model: str) -> None:
    """Reinstate Whisper's suppress lists on checkpoints saved without them.

    An empty ``suppress_tokens`` lets the decoder wander into non-speech tokens
    and repeat them, which shows up as absurd WER rather than a crash.
    """
    if getattr(generation_config, "suppress_tokens", None):
        return
    try:
        import json as _json

        from huggingface_hub import hf_hub_download

        path = hf_hub_download(base_model, "generation_config.json")
        base = _json.loads(Path(path).read_text(encoding="utf-8"))
        generation_config.suppress_tokens = base.get("suppress_tokens") or []
        generation_config.begin_suppress_tokens = base.get("begin_suppress_tokens") or []
    except Exception:
        return


def main(argv: list[str] | None = None) -> None:
    configure_stdio()
    cfg = parse_args(argv)
    run(cfg)


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    p = argparse.ArgumentParser(prog="sw-train")
    p.add_argument("--config", default=None, help="YAML with TrainConfig fields")
    p.add_argument("--model", default=None)
    p.add_argument("--manifests", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--epochs", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--lora", action="store_true", default=None)
    p.add_argument("--freeze-encoder", action="store_true", default=None)
    p.add_argument("--speed-prob", type=float, default=None)
    p.add_argument("--noise-prob", type=float, default=None)
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--resume-from", default=None)
    p.add_argument("--report-to", default=None)
    p.add_argument("--no-gradient-checkpointing", action="store_true", default=None)
    args = p.parse_args(argv)

    cfg = TrainConfig.from_file(args.config) if args.config else TrainConfig()
    overrides = {
        "model": args.model,
        "manifests": args.manifests,
        "output_dir": args.output_dir,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lora": args.lora,
        "freeze_encoder": args.freeze_encoder,
        "speed_prob": args.speed_prob,
        "noise_prob": args.noise_prob,
        "max_train_samples": args.max_train_samples,
        "resume_from": args.resume_from,
        "report_to": args.report_to,
    }
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    if args.no_gradient_checkpointing:
        cfg.gradient_checkpointing = False
    return cfg


def run(cfg: TrainConfig) -> None:
    from transformers import (
        EarlyStoppingCallback,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        TrainerCallback,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # Dataloader workers are separate processes on Windows; they inherit this
    # env var when torch initialises there. Without it each worker spawns a full
    # thread pool and they fight: 6 workers x 8 threads on 8 cores made the mel
    # step 11x slower than one thread per worker (155 ms vs 14 ms per clip).
    if cfg.worker_threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(cfg.worker_threads)
        torch.set_num_threads(cfg.worker_threads)

    class EpochSeedCallback(TrainerCallback):
        """Advance ``WhisperDataset.epoch`` so augmentation differs every epoch.

        The dataset keys its per-utterance RNG on ``{seed}:{epoch}:{id}``; if the
        epoch never changes, the same 20% of clips get the same speed factor on
        every pass, which is a fixed perturbation rather than augmentation.
        """

        def __init__(self, dataset) -> None:
            self.dataset = dataset

        def on_epoch_begin(self, args, state, control, **kwargs):
            epoch = int(state.epoch) if state.epoch else 0
            set_epoch = getattr(self.dataset, "set_epoch", None)
            if set_epoch is not None:
                set_epoch(epoch)
            return control

    class ProcessorSaveCallback(TrainerCallback):
        """Add ``preprocessor_config.json`` to each checkpoint.

        ``processing_class`` writes only ``processor_config.json``; CT2 and
        whisper.cpp converters look for the feature-extractor file.
        """

        def __init__(self, processor) -> None:
            self.processor = processor

        def on_save(self, args, state, control, **kwargs):
            ckpt = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if ckpt.is_dir():
                self.processor.feature_extractor.save_pretrained(str(ckpt))
            return control

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_config.json").write_text(
        json.dumps(cfg.__dict__, indent=2, default=str), encoding="utf-8"
    )

    processor = WhisperProcessor.from_pretrained(cfg.model, language=cfg.language, task=cfg.task)
    processor.tokenizer.set_prefix_tokens(language=cfg.language, task=cfg.task)

    use_bf16 = (
        cfg.precision in {"auto", "bf16"}
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    )
    attn = cfg.attn_implementation or None
    # Load in float32 and let the Trainer's autocast do bf16/fp16 compute.
    # Loading bf16 weights directly breaks `generate` during evaluation
    # (no autocast there), which fails with a float/bfloat16 bias mismatch.
    model = WhisperForConditionalGeneration.from_pretrained(
        cfg.model,
        attn_implementation=attn,
        low_cpu_mem_usage=True,
    )

    model.config.use_cache = False
    model.generation_config.forced_decoder_ids = None
    model.generation_config.language = cfg.language
    model.generation_config.task = cfg.task
    model.generation_config.return_timestamps = False
    # Keep the pretrained suppress/begin-suppress lists: they block the
    # non-speech tokens that make Whisper fall into repetition loops.
    _restore_suppress_tokens(model.generation_config, model.config._name_or_path)

    # SpecAugment: the one augmentation that is essentially free. Keep it mild
    # for low-resource fine-tuning.
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = 0.05
    model.config.mask_feature_prob = 0.05
    model.config.mask_time_length = 10
    model.config.mask_feature_length = 10

    if cfg.freeze_encoder:
        model.freeze_encoder()
        model.enable_input_require_grads()

    if cfg.lora:
        from peft import LoraConfig, get_peft_model

        targets = [t.strip() for t in cfg.lora_targets.split(",") if t.strip()]
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            target_modules=targets,
            lora_dropout=cfg.lora_dropout,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        model.enable_input_require_grads()
        model.print_trainable_parameters()

    train_rows = rows_for_split(cfg.manifests, "train")
    dev_rows = rows_for_split(cfg.manifests, "dev")
    # Seeded sample, not a prefix: manifests are ordered by speaker.
    if cfg.max_train_samples and len(train_rows) > cfg.max_train_samples:
        train_rows = _sample(train_rows, cfg.max_train_samples, cfg.seed)
    if cfg.max_eval_samples and len(dev_rows) > cfg.max_eval_samples:
        dev_rows = _sample(dev_rows, cfg.max_eval_samples, cfg.seed + 1)

    train_ds = WhisperDataset(
        train_rows,
        processor,
        max_audio_s=cfg.max_audio_s,
        speed_prob=cfg.speed_prob,
        noise_prob=cfg.noise_prob,
        prepend_prefix=cfg.prepend_prefix,
        fast_mel=cfg.fast_mel,
        seed=cfg.seed,
    )
    eval_ds = WhisperDataset(
        dev_rows,
        processor,
        max_audio_s=cfg.max_audio_s,
        prepend_prefix=cfg.prepend_prefix,
        fast_mel=cfg.fast_mel,
    )
    print(f"[data] train={len(train_ds)} (dropped {train_ds.dropped}) dev={len(eval_ds)}")

    fp16, bf16 = resolve_precision(cfg)

    warmup_steps = cfg.warmup_steps
    if cfg.warmup_ratio > 0:
        # Warmup as a fraction of the run: safer than a fixed step count when the
        # number of epochs or the corpus size changes between runs.
        total = cfg.max_steps if cfg.max_steps > 0 else int(
            math.ceil(len(train_ds) / max(1, cfg.batch_size * cfg.grad_accum) * cfg.epochs)
        )
        warmup_steps = max(1, int(total * cfg.warmup_ratio))
    print(f"[train] warmup_steps={warmup_steps}")

    args = Seq2SeqTrainingArguments(
        output_dir=str(out),
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        warmup_steps=warmup_steps,
        num_train_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        lr_scheduler_type=cfg.scheduler,
        weight_decay=cfg.weight_decay,
        label_smoothing_factor=cfg.label_smoothing,
        fp16=fp16,
        bf16=bf16,
        gradient_checkpointing=cfg.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if cfg.gradient_checkpointing else None,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        logging_steps=cfg.logging_steps,
        predict_with_generate=True,
        generation_max_length=cfg.generation_max_length,
        generation_num_beams=1,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_num_workers=cfg.dataloader_workers,
        dataloader_pin_memory=cfg.dataloader_pin_memory,
        report_to=[] if cfg.report_to == "none" else [cfg.report_to],
        seed=cfg.seed,
        data_seed=cfg.seed,
        ddp_find_unused_parameters=False,
        ignore_data_skip=False,
    )

    callbacks = [
        EpochSeedCallback(train_ds),
        ProcessorSaveCallback(processor),
    ]
    # Patience 0 disables early stopping so the full schedule always runs;
    # load_best_model_at_end still keeps the best checkpoint.
    if cfg.early_stopping_patience > 0:
        callbacks.insert(
            0, EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)
        )
    do_profile = str(cfg.extra.get("profile", "")).lower() in {"1", "true", "yes"}
    trainer_cls = Seq2SeqTrainer
    prof: dict[str, list[float]] = {"total": [], "micro": []}
    if do_profile:
        # Set `profile: true` in the YAML to time real Trainer steps. The
        # standalone bench times only forward/backward on a ready-made batch;
        # this also covers the dataloader, accumulation and Trainer overhead.
        # Comparing the two tells us whether a slow step is compute or data.
        class TimedTrainer(Seq2SeqTrainer):
            def training_step(self, model, inputs, num_items_in_batch=None):
                t0 = time.perf_counter()
                out = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                prof["micro"].append(1000 * (time.perf_counter() - t0))
                return out

        trainer_cls = TimedTrainer

        class TimingCallback(TrainerCallback):
            def __init__(self) -> None:
                self.t0 = 0.0

            def on_step_begin(self, args, state, control, **kwargs):
                self.t0 = time.perf_counter()

            def on_step_end(self, args, state, control, **kwargs):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                prof["total"].append(1000 * (time.perf_counter() - self.t0))

            def on_train_end(self, args, state, control, **kwargs):
                def median_tail(xs):
                    tail = xs[len(xs) // 4 :]  # ignore warmup
                    return statistics.median(tail) if tail else float("nan")

                total = median_tail(prof["total"])
                micro = median_tail(prof["micro"])
                print()
                print(f"[profile] optimizer steps      {len(prof['total'])}")
                print(f"[profile] microbatches          {len(prof['micro'])}")
                print(f"[profile] median total step    {total:8.0f} ms")
                print(f"[profile] median microbatch    {micro:8.0f} ms x {cfg.grad_accum} = {micro*cfg.grad_accum:.0f} ms")
                print(f"[profile] data wait + overhead {total - micro*cfg.grad_accum:8.0f} ms "
                      f"({100*(total-micro*cfg.grad_accum)/max(total,1):.0f}% of the step)")
                print(
                    f"[profile] projected {cfg.epochs} epochs: "
                    f"{total * math.ceil(len(train_ds)/(cfg.batch_size*cfg.grad_accum)) * cfg.epochs / 3.6e6:.1f} h"
                )

        callbacks.append(TimingCallback())

    trainer = trainer_cls(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorWhisper(processor),
        compute_metrics=build_compute_metrics(processor),
        # Deliberately NOT preprocess_logits_for_metrics: with
        # predict_with_generate=True the Trainer already hands `compute_metrics`
        # generated token ids, and the logits hook would argmax over the
        # sequence axis and destroy them (2500% WER, see that function).
        #
        # processing_class makes every checkpoint self-contained: without it the
        # saved dirs have weights and tokenizer but no feature-extractor config,
        # so WhisperProcessor.from_pretrained(checkpoint_dir) fails and the
        # checkpoint cannot be evaluated or published without going back to the
        # base model.
        processing_class=processor,
        callbacks=callbacks,
    )

    trainer.train(resume_from_checkpoint=cfg.resume_from or None)

    final_dir = out / "final"
    if cfg.lora:
        # Keep the adapter for reproducibility, but publish merged weights so
        # the repo loads as a plain Whisper checkpoint everywhere (including
        # CT2/GGUF converters, which do not understand PEFT adapters).
        model.save_pretrained(str(out / "lora_adapter"))
        merged = model.merge_and_unload()
        for stale in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
            (final_dir / stale).unlink(missing_ok=True)
        merged.save_pretrained(str(final_dir), safe_serialization=True)
    else:
        trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))
    # transformers 5 writes the processor config under processor_config.json;
    # CTranslate2/whisper.cpp converters still look for preprocessor_config.json.
    processor.feature_extractor.save_pretrained(str(final_dir))
    print(f"[done] saved -> {final_dir}")

    metrics = trainer.evaluate()
    (out / "final_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
