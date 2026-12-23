"""convert_models_fp16.py - quality-checked FP16 conversion of the ONNX models.

Launcher actions "Convert ONNX to FP16" / "Restore FP32 ONNX" run this script
from the application root::

    python app/tools/convert_models_fp16.py             # convert
    python app/tools/convert_models_fp16.py --restore   # put the FP32 originals back
    python app/tools/convert_models_fp16.py --models CodeFormer RetinaFace

What is converted
-----------------
Only models the app already treats as FP16-safe (``fp16_safe_models_list`` and
``recast_fp16_models`` in models_data.py). Those were measured: models such as
FaceLandmarkTUFA98 or ORFormer fail or silently produce garbage in FP16 and are
never touched, however the conversion scores on synthetic data.

How quality is kept
-------------------
* Network inputs/outputs stay FP32 (``keep_io_types``) so the app needs no change.
* Layer norm and GridSample (and, on a retry, softmax/normalisation/reductions)
  stay FP32 inside the graph.
* The FP16 model must reproduce the FP32 model's outputs on synthetic inputs
  (relative L2 error <= 1%, cosine >= 0.9995, no NaN/Inf), run on the CUDA
  provider. A model that does not is left exactly as it was.
* Originals are moved to ``model_assets/fp32-backup/`` (same relative paths) and
  never overwritten, so ``--restore`` brings them back without a download.
"""

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path

# Make `app.*` importable when launched as a plain script from any directory.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.processors.models_data import (  # noqa: E402
    fp16_safe_models_list,
    models_dir,
    models_list,
    recast_fp16_models,
)
from app.processors.utils import trt_rtx_support  # noqa: E402

BACKUP_DIR_NAME = "fp32-backup"
LOG_FILE = "convert_models_fp16.log"


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] - %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def _purge_engine_caches(model_name: str) -> None:
    """Drop cached engines built from the old file so they are rebuilt."""
    trt_rtx_support.clear_cache(model_name)
    cache = Path("tensorrt-engines")
    if cache.is_dir():
        for f in cache.iterdir():
            if f.is_file() and f.name.startswith(f"{model_name}_"):
                try:
                    f.unlink()
                except OSError:
                    pass


def _log_fn(message: str) -> None:
    logging.info(message)


def convert(selected: set | None) -> int:
    policy = list(dict.fromkeys(list(fp16_safe_models_list) + list(recast_fp16_models)))
    paths = {m["model_name"]: Path(m["local_path"]) for m in models_list}
    backup_root = Path(models_dir) / BACKUP_DIR_NAME
    done, kept, skipped = [], [], []
    seen_files: set = set()

    for name in policy:
        if selected and name not in selected:
            continue
        path = paths.get(name)
        if path is None or not path.exists() or path.suffix.lower() != ".onnx":
            skipped.append((name, "model file not found"))
            continue
        if path in seen_files:
            continue
        seen_files.add(path)
        logging.info("-" * 60)
        logging.info(f"Processing {name} ({path.name})")

        out = Path(
            trt_rtx_support.prepare_fp16_model(str(path), name, log=_log_fn)
        )
        if out == path:
            meta = trt_rtx_support._read_meta(trt_rtx_support._fp16_paths(str(path))[1])
            kept.append((name, (meta or {}).get("reason", "kept as is")))
            continue

        rel = path.relative_to(models_dir)
        backup = backup_root / rel
        try:
            if not backup.exists():
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(backup))
            else:  # keep the true original, drop the file being replaced
                path.unlink()
            try:
                os.replace(out, path)
            except Exception:
                shutil.move(str(backup), str(path))  # undo
                raise
            meta_file = Path(trt_rtx_support._fp16_paths(str(path))[1])
            if meta_file.exists():
                meta_file.unlink()
            stale = path.with_name(path.stem + ".trtshape.onnx")
            if stale.exists():
                stale.unlink()
            _purge_engine_caches(name)
            done.append(name)
            logging.info(f"Converted {name}; original saved to {backup}")
        except Exception as exc:
            logging.error(f"Could not replace {name}: {exc}; original left in place.")
            skipped.append((name, str(exc)))

    logging.info("=" * 60)
    logging.info(f"Converted to FP16 : {len(done)}")
    for n in done:
        logging.info(f"   + {n}")
    logging.info(f"Kept (FP32 / already low precision / rejected): {len(kept)}")
    for n, why in kept:
        logging.info(f"   = {n}: {why}")
    for n, why in skipped:
        logging.info(f"   ! {n}: {why}")
    return 0


def restore() -> int:
    backup_root = Path(models_dir) / BACKUP_DIR_NAME
    if not backup_root.is_dir():
        logging.info("No fp32-backup folder: nothing to restore.")
        return 0
    by_path = {Path(m["local_path"]): m["model_name"] for m in models_list}
    restored = 0
    for f in sorted(backup_root.rglob("*.onnx")):
        dest = Path(models_dir) / f.relative_to(backup_root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(f, dest)
        restored += 1
        logging.info(f"Restored {dest.name}")
        name = by_path.get(dest)
        if name:
            _purge_engine_caches(name)
        stale = dest.with_name(dest.stem + ".trtshape.onnx")
        if stale.exists():
            stale.unlink()
    shutil.rmtree(backup_root, ignore_errors=True)
    logging.info(f"Restored {restored} FP32 model(s).")
    return 0


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--models", nargs="*", help="only these model names")
    args = parser.parse_args(argv)
    _setup_logging()
    if not Path(models_dir).is_dir():
        logging.error(f"Model directory not found: {models_dir}")
        return 1
    return restore() if args.restore else convert(set(args.models or []) or None)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
