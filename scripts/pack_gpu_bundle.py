"""Package Sutram into a clean, self-contained ZIP bundle for Kaggle / Colab / RunPod.

Lets you run Phase 2 GPU training and evaluation immediately by uploading a single
<100 KB ZIP file (no GitHub push required beforehand). Excludes .venv/, .git/,
checkpoints/, logs/, caches, and dist/.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

INCLUDE_PATHS: tuple[str, ...] = (
    "AGENTS.md",
    "LICENSE",
    "MODEL_CARD_SUTRAM_4B.md",
    "README.md",
    "app.py",
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    "requirements-space.txt",
    "src",
    "scripts",
    "notebooks",
    "data/gold_eval.jsonl",
    "data/stress_long.jsonl",
    "data/raw",
    "tests",
)

SKIP_DIR_NAMES: frozenset[str] = frozenset({"__pycache__", ".pytest_cache", ".venv", ".git"})


def pack_bundle(repo_root: Path, output_zip: Path) -> int:
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    added = 0

    with ZipFile(output_zip, "w", compression=ZIP_DEFLATED) as zf:
        for rel in INCLUDE_PATHS:
            target = repo_root / rel
            if not target.exists():
                continue
            if target.is_file():
                zf.write(target, arcname=rel)
                added += 1
            else:
                for path in sorted(target.rglob("*")):
                    if path.is_dir():
                        continue
                    if any(part in SKIP_DIR_NAMES for part in path.parts):
                        continue
                    if path.suffix in {".pyc", ".pyo"} or path.name == ".DS_Store":
                        continue
                    arcname = path.relative_to(repo_root).as_posix()
                    zf.write(path, arcname=arcname)
                    added += 1

    return added


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a clean Sutram ZIP bundle for GPU runners.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output", type=Path, default=Path("dist/sutram_gpu_bundle.zip"))
    args = parser.parse_args(argv)

    out_path = args.output if args.output.is_absolute() else (args.repo_root / args.output)
    count = pack_bundle(args.repo_root, out_path)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[OK] Packed {count} files -> {out_path} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
