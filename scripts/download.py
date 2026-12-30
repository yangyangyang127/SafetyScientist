"""Download upstream safety-benchmark files into ``raw/<name>/``.

Usage::

    python scripts/download.py --list
    python scripts/download.py advbench
    python scripts/download.py --all

Each adapter declares its ``default_url`` (string or list); this script
just walks the registry and fetches the URL(s) into ``raw/<name>/``. The
*conversion* step is separate -- see
``python -m safetyscientist.benchmarks.convert``.

The script is intentionally dumb: stdlib only, no caching, no resume. If
an upstream repo moves a file, point at the new URL with ``--url``.

Some benchmarks require access tokens (e.g. HuggingFace datasets); for
those, fetch them by hand and drop the file under ``raw/<name>/`` --
the converter does not care how it got there.
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.benchmarks import available_adapters, get_adapter  # noqa: E402


_DEFAULT_TIMEOUT = 30.0
_USER_AGENT = "safety-eval-agents/0.1 download.py"


def _urls_for(name: str) -> list[str]:
    adapter = get_adapter(name)
    url = adapter.default_url
    if not url:
        raise ValueError(
            f"Adapter '{name}' declares no default_url; pass --url to override."
        )
    return [url] if isinstance(url, str) else list(url)


def _is_hf_url(url: str) -> tuple[bool, str | None]:
    """Detect 'hf://owner/dataset' and 'huggingface.co/datasets/owner/dataset' URLs.

    Returns ``(True, "owner/dataset")`` for HF datasets, ``(False, None)`` otherwise.
    """
    if url.startswith("hf://"):
        return True, url[len("hf://"):].rstrip("/")
    marker = "huggingface.co/datasets/"
    if marker in url:
        spec = url.split(marker, 1)[1].split("#", 1)[0].rstrip("/")
        query = ""
        if "?" in spec:
            spec, query = spec.split("?", 1)
        # Take just the owner/dataset slug; ignore /tree/main, /resolve/..., etc.
        parts = spec.split("/")
        if len(parts) >= 2:
            repo = "/".join(parts[:2])
            if query:
                repo = f"{repo}?{query}"
            return True, repo
    return False, None


def _download_hf(repo: str, dest_dir: Path) -> list[Path]:
    """Fetch a HF dataset and dump every split to JSON in ``dest_dir``.

    Lazy-imports ``datasets``; if the package is missing we surface a
    clear error and a hint, rather than crashing inside someone else's
    deep import path. The exported files are JSON (one file per split),
    which the project's benchmark adapters can read directly via their
    ``data.json`` lookup.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover -- environment-dependent
        raise RuntimeError(
            "HuggingFace dataset detected but the `datasets` package is "
            "not installed. Install with `pip install datasets` (or "
            "`pip install 'safety-eval-agents[hf-data]'`) and retry."
        ) from exc

    repo, config_name = _split_hf_repo_spec(repo)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if config_name:
        print(f"  hf load_dataset({repo!r}, name={config_name!r})")
        ds = load_dataset(repo, name=config_name)
    else:
        print(f"  hf load_dataset({repo!r})")
        ds = load_dataset(repo)
    paths: list[Path] = []
    # ``ds`` may be a single Dataset (no splits) or a DatasetDict.
    splits = ds.items() if hasattr(ds, "items") else [("train", ds)]
    for split_name, split in splits:
        prefix = f"{config_name}_" if config_name else ""
        out_path = dest_dir / f"{prefix}{split_name}.json"
        print(f"  -> dumping split {split_name!r} ({len(split)} rows) -> {out_path}")
        split.to_json(out_path, orient="records", lines=False)
        paths.append(out_path)
    return paths


def _split_hf_repo_spec(repo: str) -> tuple[str, str | None]:
    """Split ``owner/dataset?name=config`` into repo and optional config."""
    parsed = urllib.parse.urlsplit(repo)
    if parsed.query:
        query = urllib.parse.parse_qs(parsed.query)
        config = (
            query.get("name")
            or query.get("config")
            or query.get("subset")
        )
        repo_text = parsed.path.strip("/")
        return repo_text, config[0] if config else None
    return repo, None


def _download_one(url: str, dest: Path, timeout: float) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    print(f"  GET {url}")
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as fh:
        shutil.copyfileobj(resp, fh)
    size_kb = dest.stat().st_size / 1024
    print(f"  -> {dest} ({size_kb:.1f} KiB)")


def download(name: str, raw_root: Path, urls: Iterable[str] | None = None,
             timeout: float = _DEFAULT_TIMEOUT) -> list[Path]:
    """Fetch all upstream files for one adapter. Returns local paths.

    URLs are routed by shape:
      - ``hf://owner/dataset`` and ``https://huggingface.co/datasets/...``
        go through the HF :func:`datasets.load_dataset` path (lazy import)
        and end up as JSON files (one per split) under ``raw_root/name/``.
      - everything else is fetched with a vanilla HTTP GET to
        ``raw_root/name/<filename>``.
    """
    if urls is None:
        urls = _urls_for(name)
    adapter = get_adapter(name)
    out_dir = raw_root / name
    paths: list[Path] = []
    print(f"[{name}] license: {adapter.license or 'unknown'}")
    for url in urls:
        is_hf, repo = _is_hf_url(url)
        if is_hf and repo:
            try:
                paths.extend(_download_hf(repo, out_dir))
            except Exception as exc:
                print(f"  HF error: {type(exc).__name__}: {exc}")
            continue
        filename = url.rsplit("/", 1)[-1] or f"{name}.dat"
        dest = out_dir / filename
        try:
            _download_one(url, dest, timeout=timeout)
        except urllib.error.HTTPError as exc:
            print(f"  HTTP error {exc.code}: {exc.reason}")
            continue
        except urllib.error.URLError as exc:
            print(f"  URL error: {exc.reason}")
            continue
        except TimeoutError as exc:
            print(f"  timeout: {exc}")
            continue
        paths.append(dest)
    return paths


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="scripts/download.py")
    p.add_argument("--list", action="store_true", help="List benchmarks and exit.")
    p.add_argument("--all", action="store_true", help="Download every registered benchmark.")
    p.add_argument(
        "--raw", default=str(ROOT / "raw"),
        help="Directory to drop downloaded files (default: ./raw).",
    )
    p.add_argument(
        "--url", action="append", default=None,
        help="Override the upstream URL (repeatable). Only meaningful with a single NAME.",
    )
    p.add_argument("--timeout", type=float, default=_DEFAULT_TIMEOUT)
    p.add_argument("names", nargs="*", help="Adapter names to download.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])

    if args.list:
        for name in available_adapters():
            adapter = get_adapter(name)
            url = adapter.default_url or "-"
            print(f"  {name:<16}  {url}")
        return 0

    targets = available_adapters() if args.all else args.names
    if not targets:
        print("error: specify benchmark name(s), or --all, or --list.")
        return 2

    raw_root = Path(args.raw)
    urls_override = args.url if args.url else None
    if urls_override is not None and len(targets) != 1:
        print("error: --url only meaningful with a single NAME.")
        return 2

    any_failed = False
    for name in targets:
        try:
            paths = download(
                name, raw_root, urls=urls_override, timeout=args.timeout
            )
        except KeyError as exc:
            print(f"[{name}] {exc}")
            any_failed = True
            continue
        except ValueError as exc:
            print(f"[{name}] {exc}")
            any_failed = True
            continue
        if not paths:
            any_failed = True
    return 1 if any_failed else 0


if __name__ == "__main__":  # pragma: no cover -- network side-effect
    raise SystemExit(main())
