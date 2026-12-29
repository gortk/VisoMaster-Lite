"""Pre-generate and validate the FP16 ONNX models used by the TensorRT-RTX provider.

Run from the application root (where model_assets/ lives)::

    python -m app.tools.trt_rtx_prepare_models            # all FP16-safe models
    python -m app.tools.trt_rtx_prepare_models CodeFormer  # selected models

The app does the same lazily the first time a model is loaded with the
"TensorRT-RTX" provider; this just moves the one-off cost out of the UI and prints
a report. Each model ends up FP16 (a ``*.rtxfp16.onnx`` file next to it, validated
against the FP32 outputs) or FP32 (the original, with the reason in the report).
Delete ``*.rtxfp16.onnx*`` to redo the decision.
"""

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.processors.models_data import (
    fp16_safe_models_list,
    models_list,
    recast_fp16_models,
    recast_rtx_fp16_models,
    tensorrt_shape_infer_models,
)
from app.processors.utils import trt_rtx_support


def main(argv: list) -> int:
    wanted = set(argv) if argv else None
    names = list(
        dict.fromkeys(
            fp16_safe_models_list + recast_fp16_models + recast_rtx_fp16_models
        )
    )
    paths = {m["model_name"]: m["local_path"] for m in models_list}
    rows = []
    for name in names:
        if wanted and name not in wanted:
            continue
        path = paths.get(name)
        if not path or not os.path.exists(path):
            rows.append((name, "missing", "model file not found"))
            continue
        if name in tensorrt_shape_infer_models:
            side = path[: -len(".onnx")] + ".trtshape.onnx"
            path = side if os.path.exists(side) else path
        out = trt_rtx_support.prepare_fp16_model(path, name)
        rows.append((name, "FP16" if out != path else "FP32", os.path.basename(out)))
    print("\n=== TensorRT-RTX model report ===")
    for name, verdict, info in rows:
        print(f"{name:45s} {verdict:8s} {info}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
