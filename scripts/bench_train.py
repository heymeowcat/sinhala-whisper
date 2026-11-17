"""Measure forward+backward throughput on real Sinhala clips.

    python scripts/bench_train.py --model openai/whisper-small --batch-size 4

CUDA is synchronised inside the timed region; without that the number is only
kernel-launch time, not GPU time.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CORPUS_UTTS = 185_293  # OpenSLR-52


def main() -> None:
    from sinhala_asr import configure_stdio

    configure_stdio()
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="openai/whisper-small")
    p.add_argument("--manifests", default="data/scratch")
    p.add_argument("--split", default="train")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--no-checkpointing", action="store_true")
    p.add_argument("--lora", action="store_true")
    args = p.parse_args()

    import torch
    from torch.utils.data import DataLoader

    from sinhala_asr.data import DataCollatorWhisper, WhisperDataset, rows_for_split

    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(args.model, language="si", task="transcribe")
    processor.tokenizer.set_prefix_tokens(language="si", task="transcribe")

    rows = rows_for_split(args.manifests, args.split)
    ds = WhisperDataset(rows, processor, verbose=False)
    collate = DataCollatorWhisper(processor)

    model = WhisperForConditionalGeneration.from_pretrained(
        args.model, attn_implementation="sdpa", low_cpu_mem_usage=True
    )
    if args.lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                r=32, lora_alpha=64, lora_dropout=0.05,
                target_modules=["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2"],
                init_lora_weights="gaussian",
            ),
        )
        model.print_trainable_parameters()
    if not args.no_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.train()

    use_bf16 = args.precision == "bf16" and torch.cuda.is_bf16_supported()
    use_fp16 = args.precision == "fp16" and not use_bf16
    autocast_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else None)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    scaler = torch.amp.GradScaler("cuda") if use_fp16 else None

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    times: list[float] = []
    step = 0
    it = iter(loader)
    while step < args.steps + args.warmup:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        batch = {k: v.to(device) for k, v in batch.items()}

        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None):
            out = model(**batch)
            loss = out.loss / args.grad_accum
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % args.grad_accum == 0:
            if scaler is not None:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
        # CUDA kernels are asynchronous. Without this synchronise, t1-t0 is
        # only the time to *launch* kernels, not to run them, and this script
        # reports ~84 ms where the real step costs ~169 ms. That error made a
        # 13-hour job look like a 6.5-hour job and burned a training run.
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        if step >= args.warmup:
            times.append(t1 - t0)
        step += 1

    per_batch = statistics.median(times)
    utts_per_s = args.batch_size / per_batch
    steps_per_epoch = math.ceil(CORPUS_UTTS / (args.batch_size * args.grad_accum))
    opt_batches_per_epoch = steps_per_epoch * args.grad_accum
    epoch_h = opt_batches_per_epoch * per_batch / 3600

    print()
    print(f"model           {args.model}{' + LoRA' if args.lora else ''}")
    print(f"precision       {args.precision}  checkpointing={not args.no_checkpointing}")
    print(f"batch x accum   {args.batch_size} x {args.grad_accum} = {args.batch_size * args.grad_accum}")
    print(f"median batch    {per_batch * 1000:.0f} ms   ({utts_per_s:.2f} utts/s)")
    if torch.cuda.is_available():
        print(f"peak VRAM       {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    print()
    print(f"OpenSLR-52 @ {CORPUS_UTTS:,} utts: {steps_per_epoch:,} opt-steps/epoch")
    print(f"projected       {epoch_h:.2f} h / epoch")
    for ep in (3, 6, 10):
        print(f"                {ep} epochs = {epoch_h * ep:.1f} h")


if __name__ == "__main__":
    main()
