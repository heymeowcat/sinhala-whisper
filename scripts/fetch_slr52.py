"""Download and extract OpenSLR-52 (the 224 h Sinhala ASR corpus).

    python scripts/fetch_slr52.py --out data/raw/slr52 --parallel 4

16 zips (~870 MB each, ~14 GB total) plus ``utt_spk_text.tsv``. Everything is
resumable: re-running the script skips finished shards, continues partial zips
with an HTTP Range request, and rotates mirrors on failure. A dropped
connection costs at most one retry.

Layout after extraction::

    data/raw/slr52/
        utt_spk_text.tsv
        asr_sinhala/data/00..0f/<utt_id>.flac
        asr_sinhala_0.done ... asr_sinhala_f.done
"""

from __future__ import annotations

import argparse
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SHARDS = [f"asr_sinhala_{c}" for c in "0123456789abcdef"]

MIRRORS = [
    "https://openslr.trmal.net/resources/52",
    "https://openslr.elda.org/resources/52",
    "https://www.openslr.org/resources/52",
    "https://openslr.magicdatatech.com/resources/52",
]

UA = {"User-Agent": "sinhala-whisper/0.1 (+https://huggingface.co/heymeowcat)"}

# shard name -> bytes written so far, read by the progress reporter
PROGRESS: dict[str, tuple[int, int | None]] = {}
LOCK = threading.Lock()


def human(n: float | None) -> str:
    if n is None:
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def _note(name: str, have: int, total: int | None) -> None:
    with LOCK:
        PROGRESS[name] = (have, total)


def download(url: str, dst: Path, name: str, retries: int = 6) -> None:
    """Fetch ``url`` to ``dst``, resuming a partial file when possible."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        have = dst.stat().st_size if dst.exists() else 0
        headers = dict(UA)
        if have:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            # 30 s covers both connect and a stalled read: a hung socket is the
            # failure mode that matters here, and it must raise, not wait forever.
            with urllib.request.urlopen(req, timeout=30) as resp:
                clen = resp.headers.get("Content-Length")
                total = int(clen) + have if clen else None
                resuming = have > 0 and resp.status == 206
                mode = "ab" if resuming else "wb"
                if not resuming:
                    have = 0
                with open(dst, mode) as fh:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        have += len(chunk)
                        _note(name, have, total)
            if total is None or have >= total:
                _note(name, have, have)
                return
            raise ConnectionError(f"short read: {have} of {total}")
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            if attempt == retries:
                raise SystemExit(f"failed to download {url}: {exc}") from exc
            wait = min(30, 2**attempt)
            print(f"\n  {name}: retry {attempt}/{retries} in {wait}s ({exc})", flush=True)
            time.sleep(wait)


def zip_complete(path: Path) -> bool:
    """True if ``path`` is a readable zip with a full central directory.

    A truncated download is *not* detectable from its length alone (that is how
    a half-finished shard gets mistaken for a finished one), but the central
    directory lives at the end of the file, so opening the archive is enough.
    """
    try:
        with zipfile.ZipFile(path) as zf:
            return zf.testzip() is None
    except (zipfile.BadZipFile, OSError):
        return False


def fetch(name: str, out: Path, mirrors: list[str], validate=None) -> Path:
    dst = out / name
    if dst.exists() and dst.stat().st_size > 1_000_000 and (validate is None or validate(dst)):
        print(f"[have] {name} ({human(dst.stat().st_size)})", flush=True)
        return dst
    if dst.exists() and validate is not None:
        print(f"[part] {name} ({human(dst.stat().st_size)}) - resuming", flush=True)
    last: object = None
    for attempt in (1, 2):
        for base in mirrors:
            try:
                print(f"[get ] {name} <- {base}", flush=True)
                download(f"{base}/{name}", dst, name)
                if validate is None or validate(dst):
                    print(f"[done] {name} ({human(dst.stat().st_size)})", flush=True)
                    return dst
                print(f"[bad ] {name} failed validation, restarting from 0", flush=True)
                dst.unlink(missing_ok=True)
                break
            except SystemExit as exc:  # mirror exhausted its retries
                last = exc
                print(f"[fail] {base}: {exc}", flush=True)
    raise SystemExit(f"all mirrors failed for {name}: {last}")


def extract(zip_path: Path, out: Path) -> None:
    marker = out / (zip_path.stem + ".done")
    if marker.exists():
        print(f"[skip] {zip_path.stem} already extracted", flush=True)
        return
    print(f"[unzip] {zip_path.name}", flush=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out)
    marker.write_text("ok\n", encoding="utf-8")


def _shard_job(job: tuple[str, str, list[str], bool]) -> str:
    stem, out, mirrors, keep_zips = job
    out_path = Path(out)
    if (out_path / f"{stem}.done").exists():
        print(f"[skip] {stem} already downloaded+extracted", flush=True)
        return stem
    zp = fetch(f"{stem}.zip", out_path, mirrors, validate=zip_complete)
    extract(zp, out_path)
    if not keep_zips:
        zp.unlink(missing_ok=True)
    return stem


def _reporter(stop: threading.Event) -> None:
    while not stop.wait(10):
        with LOCK:
            items = list(PROGRESS.items())
        parts = []
        for name, (have, total) in items:
            pct = f"{100.0 * have / total:5.1f}%" if total else "  ?  "
            parts.append(f"{name.replace('asr_sinhala_', 's')} {pct} {human(have)}")
        if parts:
            print("   | " + "  | ".join(parts), flush=True)


def main() -> None:
    from sinhala_asr import configure_stdio

    configure_stdio()
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/raw/slr52")
    p.add_argument("--mirror", default=None, help="pin a single mirror base URL")
    p.add_argument("--keep-zips", action="store_true")
    p.add_argument("--shards", default="all", help="'all' or comma-separated hex, e.g. 0,1,2")
    p.add_argument("--parallel", type=int, default=4, help="simultaneous shard downloads")
    args = p.parse_args()

    mirrors = [args.mirror] if args.mirror else MIRRORS
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fetch("utt_spk_text.tsv", out, mirrors)

    if args.shards.strip().lower() == "all":
        shards = SHARDS
    else:
        shards = [f"asr_sinhala_{c.strip()}" for c in args.shards.split(",") if c.strip()]
        if not shards:
            raise SystemExit("--shards selected nothing")

    work = [(s, str(out), mirrors, args.keep_zips) for s in shards]
    if args.parallel <= 1:
        for w in work:
            _shard_job(w)
    else:
        stop = threading.Event()
        rep = threading.Thread(target=_reporter, args=(stop,), daemon=True)
        rep.start()
        try:
            with ThreadPoolExecutor(max_workers=args.parallel) as ex:
                for stem in ex.map(_shard_job, work):
                    print(f"[ok  ] {stem}", flush=True)
        finally:
            stop.set()

    exts = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus", ".sph"}
    n_files = sum(1 for f in out.rglob("*") if f.suffix.lower() in exts)
    print(f"[done] {out}: {n_files:,} audio files")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    main()
