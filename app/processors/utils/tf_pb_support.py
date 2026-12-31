"""TensorFlow frozen graph (.pb) -> ONNX -> checked FP16 ONNX.

Used for the one model of the app that is not shipped as ONNX: the mouth action
detector (``model_assets/mouth_action_detector/model.pb``).

* ``ensure_onnx(pb_path, onnx_path)`` converts the .pb with tf2onnx. TensorFlow and
  tf2onnx are heavy and pin old numpy/protobuf versions, so they are installed in
  their own temporary virtual environment next to the model (never in the app's
  environment) and that environment is deleted after a successful conversion.
  Set ``VISOMASTER_KEEP_TF_ENV=1`` to keep it.
* ``ensure_fp16(onnx_path)`` writes ``<name>.rtxfp16.onnx`` next to the model when
  the FP16 outputs match the FP32 ones (checked on the CUDA provider), and returns
  the file that should be loaded. The decision is stored and reused until the
  source file changes. Set ``VISOMASTER_TRTRTX_FP32=1`` to always use FP32.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from app.processors.utils import trt_rtx_support as _rtx

TF_CANDIDATES = ("tensorflow-cpu==2.18.1", "tensorflow==2.18.1")
_PINS = ("tf2onnx==1.16.1", "numpy<2", "onnx")
_OPSET = 17
_OUTPUTS = ("detected_boxes", "detected_scores", "detected_classes")
# Box/score decoding stays FP32; the convolutions are what FP16 speeds up.
_EXTRA_FP32_OPS = ["Exp", "Sigmoid", "Softmax", "TopK", "NonMaxSuppression", "ArgMax"]
# Highest score and box coordinate differences accepted between FP32 and FP16.
_MAX_SCORE_DIFF = 0.02
_MAX_BOX_DIFF = 0.01
_IGNORED_SCORE = 0.15  # a detection this weak may appear or vanish

_LOCK = threading.Lock()

_CONVERT_SCRIPT = r"""
import os, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
pb, out, opset, wanted = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(",")
import tensorflow as tf
import tf2onnx
gd = tf.compat.v1.GraphDef()
with open(pb, "rb") as fh:
    gd.ParseFromString(fh.read())
names = {n.name for n in gd.node}
inputs = [n.name for n in gd.node if n.op == "Placeholder"]
outputs = [w + ":0" for w in wanted if w in names]
if len(inputs) != 1 or len(outputs) != len(wanted):
    print("ERROR: unexpected graph; inputs=%s outputs=%s" % (inputs, outputs))
    sys.exit(3)
tf2onnx.convert.from_graph_def(
    gd, input_names=[inputs[0] + ":0"], output_names=outputs, opset=opset, output_path=out
)
print("converted", inputs[0], outputs)
"""


# ----------------------------------------------------------------- .pb -> .onnx


def _env_python(env_dir: Path) -> Path:
    sub = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    return env_dir.joinpath(*sub)


def _find_uv() -> Optional[str]:
    found = shutil.which("uv")
    if found:
        return found
    root = Path(__file__).resolve().parents[3]  # the app folder
    exe = "uv.exe" if os.name == "nt" else "uv"
    for base in (root.parent, root):
        candidate = base / "portable-files" / "uv" / exe
        if candidate.is_file():
            return str(candidate)
    return None


def _run(cmd: list, log: Callable[[str], None], timeout: Optional[float] = None) -> None:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, shell=False
    )
    if proc.returncode != 0:
        tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-12:]
        raise RuntimeError(
            f"{os.path.basename(str(cmd[0]))} exited with {proc.returncode}: "
            + " | ".join(tail)
        )


def _create_env(env_dir: Path, uv: Optional[str], log: Callable[[str], None]) -> Path:
    py = _env_python(env_dir)
    if py.is_file():
        return py
    if uv:
        _run([uv, "venv", str(env_dir), "--python", sys.executable], log)
    else:
        _run([sys.executable, "-m", "venv", str(env_dir)], log)
    if not py.is_file():
        raise RuntimeError(f"could not create the conversion environment in {env_dir}")
    return py


def _pip_install(py: Path, uv: Optional[str], args: list, log: Callable[[str], None]) -> None:
    if uv:
        _run([uv, "pip", "install", "--python", str(py), *args], log, timeout=3600)
    else:
        _run([str(py), "-m", "pip", "install", "--disable-pip-version-check", *args], log, timeout=3600)


def ensure_onnx(
    pb_path: str, onnx_path: str, log: Callable[[str], None] = print
) -> str:
    """Make ``onnx_path`` from ``pb_path`` when it is missing or older. Returns it."""
    if os.path.isfile(onnx_path) and (
        not os.path.isfile(pb_path)
        or os.path.getmtime(onnx_path) >= os.path.getmtime(pb_path)
    ):
        return onnx_path
    if not os.path.isfile(pb_path):
        raise FileNotFoundError(pb_path)
    with _LOCK:
        if os.path.isfile(onnx_path) and os.path.getmtime(onnx_path) >= os.path.getmtime(pb_path):
            return onnx_path
        log(f"[INFO] Converting {os.path.basename(pb_path)} to ONNX (first use only)...")
        env_dir = Path(pb_path).parent / ".tf2onnx_env"
        uv = _find_uv()
        tmp_out = onnx_path + ".tmp"
        try:
            py = _create_env(env_dir, uv, log)
            installed = False
            for tf_pkg in TF_CANDIDATES:
                try:
                    log(f"[INFO] Installing {tf_pkg} and tf2onnx in a temporary environment "
                        "(downloads several hundred MB, one time only)...")
                    _pip_install(py, uv, [tf_pkg, *_PINS], log)
                    installed = True
                    break
                except Exception as exc:  # try the next TensorFlow package
                    log(f"[WARN] {tf_pkg} could not be installed: {exc}")
            if not installed:
                raise RuntimeError("TensorFlow could not be installed (offline?)")
            with tempfile.TemporaryDirectory() as tmp:
                script = os.path.join(tmp, "convert_pb.py")
                with open(script, "w", encoding="utf-8") as fh:
                    fh.write(_CONVERT_SCRIPT)
                _run(
                    [str(py), script, pb_path, tmp_out, str(_OPSET), ",".join(_OUTPUTS)],
                    log,
                    timeout=1800,
                )
            import onnx

            onnx.checker.check_model(onnx.load(tmp_out))
            os.replace(tmp_out, onnx_path)
            log(f"[INFO] Created {os.path.basename(onnx_path)} from the TensorFlow model.")
        finally:
            try:
                if os.path.exists(tmp_out):
                    os.remove(tmp_out)
            except OSError:
                pass
        if os.environ.get("VISOMASTER_KEEP_TF_ENV") != "1":
            shutil.rmtree(env_dir, ignore_errors=True)
    return onnx_path


# --------------------------------------------------------------- ONNX -> FP16


def _feeds(session: Any, seed: int) -> dict:
    """Synthetic frames in the model's own range (raw pixels, 0..255)."""
    rng = np.random.default_rng(seed)
    feeds = {}
    for inp in session.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        if seed % 2:
            arr = rng.random(shape) * 255.0
        else:  # smooth gradient with a little noise: closer to a real picture
            grid = np.linspace(0, 255, int(np.prod(shape)), dtype=np.float64)
            arr = grid.reshape(shape) + rng.random(shape) * 8.0
        feeds[inp.name] = np.clip(arr, 0, 255).astype(np.float32)
    return feeds


def _compare_detections(ref: list, cand: list) -> tuple:
    """(ok, detail) for [boxes, scores, classes] of FP32 and FP16."""
    if len(ref) != 3 or len(cand) != 3:
        return False, "unexpected number of outputs"
    for arr in cand:
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            return False, "non-finite output"
    boxes_r, scores_r, _ = (np.asarray(a) for a in ref)
    boxes_c, scores_c, _ = (np.asarray(a) for a in cand)
    scores_r, scores_c = scores_r.ravel(), scores_c.ravel()
    n = min(len(scores_r), len(scores_c))
    longer = scores_r if len(scores_r) > len(scores_c) else scores_c
    if np.any(longer[n:] >= _IGNORED_SCORE):
        return False, f"{len(scores_r)} detections in FP32, {len(scores_c)} in FP16"
    worst_s = float(np.max(np.abs(scores_r[:n] - scores_c[:n]))) if n else 0.0
    worst_b = (
        float(np.max(np.abs(boxes_r.reshape(-1, 4)[:n] - boxes_c.reshape(-1, 4)[:n])))
        if n and boxes_r.size and boxes_c.size
        else 0.0
    )
    ok = worst_s <= _MAX_SCORE_DIFF and worst_b <= _MAX_BOX_DIFF
    return ok, f"score_diff={worst_s:.4f} box_diff={worst_b:.4f} detections={n}"


def _validate(src: str, fp16: str) -> tuple:
    import onnxruntime as ort

    providers = _rtx._validation_providers()
    if not providers:
        return False, "no CUDA execution provider to validate FP16 on"
    so = ort.SessionOptions()
    so.log_severity_level = 3
    ref = cand = None
    try:
        ref = ort.InferenceSession(src, sess_options=so, providers=providers)
        cand = ort.InferenceSession(fp16, sess_options=so, providers=providers)
        details = []
        for seed in (1, 2, 3, 4):
            feeds = _feeds(ref, seed)
            ok, detail = _compare_detections(ref.run(None, feeds), cand.run(None, feeds))
            details.append(detail)
            if not ok:
                return False, detail
        return True, details[-1]
    except Exception as exc:
        return False, f"validation run failed: {exc}"
    finally:
        del ref, cand
        gc.collect()


def ensure_fp16(onnx_path: str, log: Callable[[str], None] = print) -> str:
    """The file to load for ``onnx_path``: its FP16 sidecar when that is good."""
    if os.environ.get("VISOMASTER_TRTRTX_FP32") == "1" or not os.path.isfile(onnx_path):
        return onnx_path
    cached = _rtx.fp16_decision_cached(onnx_path)
    if cached is not None:
        return cached
    import onnx
    from onnxruntime.transformers import float16

    name = os.path.basename(onnx_path)
    sidecar, meta_path = _rtx._fp16_paths(onnx_path)
    meta = {"source": _rtx._source_sig(onnx_path), "model": name, "verdict": "fp32"}

    def finish(verdict: str, reason: str, path: str) -> str:
        meta.update(verdict=verdict, reason=reason, created=time.time())
        try:
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=1)
        except OSError:
            pass
        log(f"[INFO] {name}: {verdict.upper()} ({reason})")
        return path

    if not _rtx._validation_providers():
        log(f"[WARN] {name}: cannot validate FP16 without the CUDA provider; using FP32.")
        return onnx_path  # nothing decided: tried again when CUDA is available
    tmp = sidecar + ".tmp"
    try:
        model = onnx.load(onnx_path)
        if _rtx._fp32_weight_fraction(model) < 0.5:
            return finish("fp32", "already stored in low precision", onnx_path)
        m16 = float16.convert_float_to_float16(
            model,
            keep_io_types=True,
            op_block_list=_rtx._base_block_list() + _EXTRA_FP32_OPS,
        )
        _rtx._fix_duplicate_nodes(m16)
        onnx.save(m16, tmp)
        del model, m16
        gc.collect()
        ok, detail = _validate(onnx_path, tmp)
        if ok:
            os.replace(tmp, sidecar)
            return finish("fp16", detail, sidecar)
        return finish("fp32", f"FP16 rejected ({detail})", onnx_path)
    except Exception as exc:
        log(f"[WARN] {name}: FP16 conversion failed ({exc}); using FP32.")
        return onnx_path
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
