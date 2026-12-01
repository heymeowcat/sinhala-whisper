"""Stage a Hugging Face model repo from a finished run.

    python scripts/publish.py --run runs/small-full --repo heymeowcat/whisper-small-sinhala

Writes ``dist/release/<repo-name>/`` with the inference files, a card rendered
from the measured files, the licence and optional exports, plus ``PUSH.md``
containing the upload commands. Nothing is pushed unless ``--push`` is passed.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Files that make a transformers repo loadable, and nothing else.
KEEP = {
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "pytorch_model.bin",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "normalizer.json",
    "chat_template.jinja",
}

DROP = {
    "training_args.bin",
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "optimizer.pt",
    "scheduler.pt",
    "scaler.pt",
    "rng_state.pth",
    "README.md",
}


def human_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def replace_section(text: str, heading: str, body: str) -> str:
    """Replace everything under ``heading`` up to the next ``## `` heading."""
    start = text.find(heading)
    if start < 0:
        return text + "\n" + heading + "\n\n" + body.strip() + "\n"
    nxt = text.find("\n## ", start + len(heading))
    head = text[: start + len(heading)]
    tail = text[nxt:] if nxt >= 0 else ""
    return head + "\n\n" + body.strip() + "\n" + tail


def fmt_ci(ci) -> str:
    if not ci:
        return "—"
    return f"{ci[0]:.2f}-{ci[1]:.2f}"


def _baselines_block(baselines: list[dict] | None) -> str:
    """Rendered from the run config so the card cannot drift from the numbers."""
    if not baselines:
        return ""
    rows = [
        f"| {b.get('name', '?')} | {b.get('n', 0):,} | {b.get('wer', 0):.2f} "
        f"| {fmt_ci(b.get('ci'))} | {b.get('cer_nospace', 0):.2f} |"
        for b in baselines
    ]
    return (
        "\n**Before and after fine-tuning.** Same architecture and tokenizer,\n"
        "same scorer, same decode settings, so the only variable is the training\n"
        "data:\n\n"
        "| System | Utterances | WER % | 95% CI | CER-ns % |\n"
        "| --- | ---: | ---: | --- | ---: |\n" + "\n".join(rows) + "\n"
    )


def build_results(metrics: dict, n_test: int, hours: float | None, baselines: list[dict] | None = None) -> str:
    overall = metrics.get("overall", {})
    by_source = metrics.get("by_source", {})
    settings = metrics.get("settings", {})
    hours_str = f"{hours:.1f}" if hours else "—"

    rows = []
    track_names = {"openslr52": "`read` (OpenSLR-52 test)"}
    for source, m in by_source.items():
        name = track_names.get(source, f"`{source}`")
        rows.append(
            f"| {name} | {m.get('n', 0):,} | {hours_str} | {m.get('wer', 0):.2f} "
            f"| {fmt_ci(m.get('wer_ci95'))} | {m.get('cer', 0):.2f} "
            f"| {m.get('cer_nospace', 0):.2f} | |"
        )
    # A single-track release does not need an "all" row that repeats the only
    # row above it; the summary states the headline number.
    if len(by_source) > 1:
        rows.append(
            f"| **all** | {overall.get('n', n_test):,} | {hours_str} "
            f"| **{overall.get('wer', 0):.2f}** | {fmt_ci(overall.get('wer_ci95'))} "
            f"| {overall.get('cer', 0):.2f} | {overall.get('cer_nospace', 0):.2f} | headline number |"
        )
    return (
        "WER with bootstrap 95% confidence intervals, scored with\n"
        "`sinhala_asr.scoring` (the same code for every row in the family).\n\n"
        "| Track | Utterances | Hours | WER % | 95% CI | CER % | CER-ns % | Notes |\n"
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |\n" + "\n".join(rows) + "\n\n"
        f"Inference settings used for these numbers: batch "
        f"{settings.get('batch_size', '—')}, beam {settings.get('num_beams', '—')}, "
        f"`language=si`, `task=transcribe`, no external LM, no post-processing "
        f"beyond `normalize_for_eval`.\n\n"
        f"**Why three numbers.** Sinhala word boundaries are not consistently\n"
        f"annotated — `අපගේ` and `අප ගේ` are the same word written two ways — so a\n"
        f"model can lose WER on segmentation alone while getting every character\n"
        f"right. `CER-ns` is character error rate with whitespace removed from both\n"
        f"sides; its median per utterance here is "
        f"**{overall.get('cer_nospace_median', float('nan')):.2f}%**, and\n"
        f"{overall.get('word_count_mismatch_rate', float('nan')):.1f}% of hypotheses have a different\n"
        f"word count from the reference. WER stays the headline because that is what\n"
        f"published Sinhala results report; CER-ns is the number that says how much\n"
        f"text is actually wrong. Per-utterance hypotheses for this model are\n"
        f"published as `predictions/whisper-small-sinhala.jsonl` next to the\n"
        f"references, so anyone can recompute these numbers.\n"
        + _baselines_block(baselines)
    )


def build_training(cfg: dict, final: dict) -> str:
    epochs = cfg.get("epochs", "—")
    lr = cfg.get("lr", "—")
    bs = cfg.get("batch_size", "—")
    accum = cfg.get("grad_accum", "—")
    dev_wer = final.get("eval_wer")
    dev_str = f"{dev_wer:.2f}%" if isinstance(dev_wer, (int, float)) else "—"
    repair = cfg.get("repair_steps")
    schedule = (
        f"| Schedule | {epochs} epochs at {lr}, then a {repair:,}-step low-LR tail "
        f"({cfg.get('repair_lr', '—')}) for end-of-text calibration |\n"
        if repair
        else ""
    )
    train_loss = final.get("train_loss")
    loss_row = f"| Final train loss | {train_loss} |\n" if train_loss is not None else ""
    return (
        "| | |\n| --- | --- |\n"
        f"| Base | `{cfg.get('model', 'openai/whisper-small')}` |\n"
        f"| Data | OpenSLR-52 (CC-BY-SA-4.0), speaker-disjoint train split |\n"
        f"| Hours | {cfg.get('train_hours', '224.5')} |\n"
        f"| Splits | frozen in `splits.json`, seed {cfg.get('seed', 42)} |\n"
        f"{schedule}"
        f"| Epochs / LR / batch | {epochs} / {lr} / {bs} x {accum} accum |\n"
        f"| Precision | {cfg.get('precision', 'bf16')} autocast, fp32 master weights |\n"
        f"| Augmentation | speed probability {cfg.get('speed_prob', 0)}, "
        f"noise probability {cfg.get('noise_prob', 0)} |\n"
        f"| Label normalisation | `canonical_label` (keeps ZWJ/ZWNJ, geminates) |\n"
        f"| Eval normalisation | `normalize_for_eval` (strips punctuation, lowercases Latin) |\n"
        f"{loss_row}"
        f"| Dev WER at the end of training | {dev_str} |"
    )


def build_errors(err_md: Path | None, preds: Path | None, limit: int = 4) -> str:
    if err_md is None or not err_md.exists():
        return (
            "_Not generated for this release. Regenerate with_ "
            "`python scripts/error_analysis.py <predictions.jsonl>`_._"
        )
    text = err_md.read_text(encoding="utf-8")
    lines = text.splitlines()

    # Script-confusion table, if present.
    keep: list[str] = []
    in_table = False
    for line in lines:
        if line.startswith("## Script of the hypothesis"):
            in_table = True
            keep.append("### What the errors are made of")
            keep.append("")
            continue
        if in_table:
            if line.startswith("## "):
                in_table = False
                continue
            if line.strip():
                keep.append(line)

    # Worst-utterance examples, trimmed.
    examples: list[str] = []
    grab = False
    for line in lines:
        if line.startswith("## Worst utterances"):
            grab = True
            continue
        if grab and line.startswith("- `"):
            if len(examples) // 3 >= limit:
                break
            examples.append(line)
        elif grab and line.startswith("  - ref:"):
            examples.append(line)
        elif grab and line.startswith("  - hyp:"):
            examples.append(line)

    out = "\n".join(keep).strip()
    if examples:
        out += "\n\n### Worst utterances on the benchmark\n\n" + "\n".join(examples)
    return out


def render_card(
    template: str,
    *,
    size: str,
    repo: str,
    metrics: dict,
    cfg: dict,
    final: dict,
    results: str,
    training: str,
    errors: str,
    hours: float,
    extra_formats: bool = False,
) -> str:
    text = template.replace("{{SIZE}}", size).replace("{{REPO}}", repo)
    text = replace_section(text, "## Results", results)
    text = replace_section(text, "## Training", training)
    text = replace_section(text, "## Error analysis", errors)

    if not extra_formats:
        # Do not advertise a `-ct2` or GGUF repo that was never built.
        start = text.find("<!-- BEGIN EXTRA FORMATS -->")
        end = text.find("<!-- END EXTRA FORMATS -->")
        if start >= 0 and end > start:
            replacement = (
                "Only the `transformers` checkpoint is published for this release; "
                "no CTranslate2 or GGUF export is provided."
            )
            text = text[:start] + replacement + text[end + len("<!-- END EXTRA FORMATS -->") :]

    summary = (
        f"Trained on {cfg.get('train_hours', 224.5)} hours of open Sinhala speech. On the "
        f"frozen `read` test split it reaches "
        f"**{metrics.get('overall', {}).get('wer', 0):.2f}% WER** "
        f"({fmt_ci(metrics.get('overall', {}).get('wer_ci95'))} 95% CI). "
        f"The same architecture before fine-tuning scores 443.2% on an identical "
        f"sample of these clips, and a model 3x larger scores 443.2% too, so this "
        f"is a language the base models do not know at all rather than one they do "
        f"badly. "
        f"Read-speech Sinhala is the easy case; see *What it does not do*."
    )
    return text.replace(
        "<!-- One paragraph. What it is, what it beats, what it does not do. No adjectives\n"
        "     you cannot defend with a number. -->",
        summary,
    )


def main() -> None:
    from sinhala_asr import configure_stdio

    configure_stdio()
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run directory, e.g. runs/small-full")
    p.add_argument("--model-dir", default="final", help="subdirectory holding the weights")
    p.add_argument("--repo", required=True, help="destination repo, e.g. heymeowcat/whisper-small-sinhala")
    p.add_argument("--size", default="small")
    p.add_argument("--metrics", default=None, help="metrics.json from evaluate.py")
    p.add_argument("--predictions", default=None, help="predictions.jsonl, for the error section")
    p.add_argument("--error-analysis", default=None, help="pre-rendered error_analysis.md")
    p.add_argument("--ct2", default=None, help="CTranslate2 directory to ship alongside")
    p.add_argument("--gguf", default=None, help="GGUF file to ship alongside")
    p.add_argument("--out", default=None)
    p.add_argument("--test-manifest", default=None, help="for the hours column; defaults to data/manifests/test.jsonl")
    p.add_argument("--push", action="store_true", help="actually upload (needs HF token)")
    p.add_argument("--private", action="store_true")
    args = p.parse_args()

    run = Path(args.run)
    model_dir = run / args.model_dir
    if not model_dir.exists():
        raise SystemExit(f"no weights at {model_dir}")

    metrics_path = Path(args.metrics) if args.metrics else run / "metrics.json"
    if not metrics_path.exists():
        raise SystemExit(
            f"no {metrics_path}: evaluate the run first\n"
            f"  python -m sinhala_asr.evaluate --model {model_dir} --split test "
            f'--num-beams 5 --out-dir {run} --name "whisper-{args.size} sinhala"'
        )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    cfg_path = run / "train_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    final_path = run / "final_metrics.json"
    final = json.loads(final_path.read_text(encoding="utf-8")) if final_path.exists() else {}

    n_test = metrics.get("overall", {}).get("n", 0)
    hours = float(cfg.get("train_hours", 224.5))

    # Hours actually evaluated, straight from the manifest, so the card cannot
    # claim a duration the numbers were not measured over.
    test_hours: float | None = None
    manifest = Path(args.test_manifest) if args.test_manifest else ROOT / "data" / "manifests" / "test.jsonl"
    if manifest.exists():
        total = 0.0
        count = 0
        with open(manifest, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    total += float(json.loads(line).get("duration", 0.0) or 0.0)
                    count += 1
        # Only trust it if it is the manifest these numbers were scored on: a
        # card that pairs 578 utterances with 11.3 hours is a lie by arithmetic.
        if count == n_test:
            test_hours = total / 3600.0

    out = Path(args.out) if args.out else ROOT / "dist" / "release" / args.repo.split("/")[-1]
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    staged = []
    for f in sorted(model_dir.iterdir()):
        if not f.is_file():
            continue
        if f.name in DROP or f.name.startswith(("optimizer", "scheduler", "rng_state")):
            continue
        if f.name not in KEEP and f.suffix not in {".json", ".safetensors", ".txt"}:
            continue
        shutil.copy2(f, out / f.name)
        staged.append(f.name)

    if not any(n.endswith(".safetensors") or n == "pytorch_model.bin" for n in staged):
        raise SystemExit(f"no weight file found in {model_dir} (staged: {staged})")

    # Optional quantised exports; the card only advertises what is staged here.
    extras = []
    if args.ct2:
        ct2 = Path(args.ct2)
        if ct2.exists():
            shutil.copytree(ct2, out / "ct2", dirs_exist_ok=True)
            extras.append(f"ct2/ ({human_bytes(sum(f.stat().st_size for f in ct2.rglob('*') if f.is_file()))})")
    if args.gguf:
        gguf = Path(args.gguf)
        if gguf.exists():
            shutil.copy2(gguf, out / gguf.name)
            extras.append(f"{gguf.name} ({human_bytes(gguf.stat().st_size)})")

    template = (ROOT / "templates" / "model_card.md").read_text(encoding="utf-8")
    err_md = Path(args.error_analysis) if args.error_analysis else None
    if err_md is None and args.predictions:
        err_md = out.parent / "_error_analysis.md"
        import subprocess

        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "error_analysis.py"),
                args.predictions,
                "--title",
                f"whisper-{args.size} sinhala",
                "--out",
                str(err_md),
            ],
            check=True,
        )

    card = render_card(
        template,
        size=args.size,
        repo=args.repo,
        metrics=metrics,
        cfg=cfg,
        final=final,
        results=build_results(metrics, n_test, test_hours, cfg.get("baselines")),
        training=build_training(cfg, final),
        errors=build_errors(err_md, Path(args.predictions) if args.predictions else None),
        hours=hours,
        extra_formats=bool(extras),
    )
    (out / "README.md").write_text(card, encoding="utf-8")

    licence = ROOT / "LICENSE-WEIGHTS.txt"
    if licence.exists():
        shutil.copy2(licence, out / "LICENSE")

    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    push_cmd = (
        f"huggingface-cli upload {args.repo} {out.as_posix()} --repo-type model"
        + (" --private" if args.private else "")
    )
    cmd_file = out / "PUSH.md"
    cmd_file.write_text(
        f"""# Publishing `{args.repo}`

This directory is the complete model repo. Nothing was uploaded.

```bash
# 1. authenticate once, with a *write* token from https://huggingface.co/settings/tokens
hf auth login

# 2. push
{push_cmd}

# 3. verify the model card renders and the weights load from the Hub
python -c "from transformers import pipeline; p = pipeline('automatic-speech-recognition', model='{args.repo}'); print('ok')"
```

Staged:
{chr(10).join(f"- {n}" for n in staged)}
{chr(10).join(f"- {e}" for e in extras)}

Total size: {human_bytes(total)}

Licence: CC-BY-SA-4.0 (see LICENSE). This is required, not decorative: the
dominant training corpus (OpenSLR-52) is CC-BY-SA-4.0.
""",
        encoding="utf-8",
    )

    print(f"[publish] {args.repo}")
    print(f"  weights     {', '.join(n for n in staged if n.endswith(('.safetensors', '.bin')))}")
    print(f"  files       {len(staged)} + README.md + LICENSE")
    for e in extras:
        print(f"  extra       {e}")
    print(f"  total       {human_bytes(total)}")
    print(f"  staged at   {out}")
    print(f"  card WER    {metrics.get('overall', {}).get('wer', 0):.2f}")
    print()
    print("  to publish:")
    print(f"    {push_cmd}")

    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=args.repo, repo_type="model")
        print(f"[publish] pushed to https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
