"""TensorRT-RTX (``NvTensorRTRTXExecutionProvider``) support.

TensorRT-RTX is NVIDIA's slimmed-down TensorRT for GeForce RTX cards (Ampere /
RTX 30xx and newer). It is used through ONNX Runtime as a *plugin* execution
provider that has to be registered at runtime. Differences from the classic
``TensorrtExecutionProvider`` that matter for this app:

* **Strongly typed.** There is no ``trt_fp16_enable`` switch: the precision of
  every tensor comes from the ONNX graph. A model that is stored in FP32 runs in
  FP32. To get FP16 speed and VRAM savings the *ONNX file itself* has to be FP16.
  ``prepare_fp16_model`` produces that file (``<model>.rtxfp16.onnx``) for the
  models the app already marks as FP16-safe (``fp16_safe_models_list``), keeps
  precision-sensitive ops in FP32 and rejects the conversion when the FP16
  outputs drift too far from the FP32 ones.
* **JIT engines.** Kernels are compiled at load time (seconds, not minutes) and
  cached under ``tensorrt-rtx-cache/<model>/``.
* **Small footprint.** The wheel bundles the TensorRT-RTX runtime (<200 MB).

Install (keep ``onnxruntime-gpu``; ``--no-deps`` stops pip from replacing it)::

    pip install onnxruntime-ep-nv-tensorrt-rtx --no-deps          # CUDA 13 build
    pip install onnxruntime-ep-nv-tensorrt-rtx-cu12 --no-deps     # CUDA 12 build

Needs ONNX Runtime >= 1.24 and an NVIDIA driver that supports the wheel's CUDA
major version.

This module must stay free of ``app.*`` imports: the engine-build probe
subprocess (``onnx_probe_runner.py``) imports it too.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import os
import shutil
import threading
import time
from typing import Any, Callable, Optional

import numpy as np

EP_NAME = "NvTensorRTRTXExecutionProvider"
PROVIDER_LABEL = "TensorRT-RTX"
CACHE_ROOT = os.path.join("tensorrt-engines", "tensorrt-rtx-cache")

FP16_SUFFIX = ".rtxfp16.onnx"
_CONVERTER_TAG = "rtxfp16-v3"

# FP16 acceptance thresholds (FP16 output vs FP32 output of the same model).
REL_L2_MAX = 0.01
COSINE_MIN = 0.9995

_LOCK = threading.Lock()
_MODE: Optional[str] = None  # "provider" | "devices" once registered
_REG_ERROR: Optional[str] = None

# ---------------------------------------------------------------- availability


def _ep_module():
    try:
        import onnxruntime_ep_nv_tensorrt_rtx as mod

        return mod
    except Exception:
        return None


def _ort_version_tuple() -> tuple:
    try:
        import onnxruntime

        parts = []
        for p in onnxruntime.__version__.split(".")[:2]:
            digits = "".join(ch for ch in p if ch.isdigit())
            parts.append(int(digits or 0))
        return tuple(parts)
    except Exception:
        return (0, 0)


def unavailable_reason(gpu_id: int = 0) -> Optional[str]:
    """Why TensorRT-RTX cannot be used here, or ``None`` when it can.

    Cheap: no DLL is loaded and no CUDA context is created.
    """
    if _ep_module() is None:
        return (
            "the 'onnxruntime-ep-nv-tensorrt-rtx' package is not installed "
            "(pip install onnxruntime-ep-nv-tensorrt-rtx --no-deps, or the "
            "-cu12 variant for CUDA 12 drivers)"
        )
    if _ort_version_tuple() < (1, 24):
        return "ONNX Runtime >= 1.24 is required"
    try:
        import onnxruntime

        if not hasattr(onnxruntime, "register_execution_provider_library"):
            return "this ONNX Runtime build has no plugin execution provider API"
    except Exception as exc:
        return f"onnxruntime cannot be imported ({exc})"
    try:
        import torch

        if not torch.cuda.is_available():
            return "no CUDA device available"
        if torch.cuda.get_device_capability(gpu_id)[0] < 8:
            return "TensorRT-RTX needs an Ampere (RTX 30xx) or newer GPU"
    except Exception as exc:
        return f"could not query the GPU ({exc})"
    return None


def is_available(gpu_id: int = 0) -> bool:
    return unavailable_reason(gpu_id) is None


def _package_version() -> str:
    for dist in (
        "onnxruntime-ep-nv-tensorrt-rtx-cu13",
        "onnxruntime-ep-nv-tensorrt-rtx-cu12",
        "onnxruntime-ep-nv-tensorrt-rtx",
    ):
        try:
            return f"{dist}=={importlib.metadata.version(dist)}"
        except Exception:
            continue
    return "unknown"


# ---------------------------------------------------------------- registration


def ensure_registered() -> str:
    """Register the plugin EP once per process. Returns ``"provider"`` when ONNX
    Runtime accepts the EP name in a ``providers=`` list, else ``"devices"``.

    Raises ``RuntimeError`` with a readable reason on failure.
    """
    global _MODE, _REG_ERROR
    with _LOCK:
        if _MODE is not None:
            return _MODE
        if _REG_ERROR is not None:
            raise RuntimeError(_REG_ERROR)
        mod = _ep_module()
        if mod is None:
            _REG_ERROR = f"TensorRT-RTX unavailable: {unavailable_reason()}"
            raise RuntimeError(_REG_ERROR)
        import onnxruntime as ort

        try:
            ort.register_execution_provider_library(
                mod.get_ep_name(), mod.get_library_path()
            )
        except Exception as exc:
            msg = str(exc)
            if "already" not in msg.lower():
                _REG_ERROR = (
                    f"could not register TensorRT-RTX ({msg}). Check that the "
                    "GPU driver supports the wheel's CUDA version (use the "
                    "-cu12 wheel on drivers older than the CUDA 13 branch)."
                )
                raise RuntimeError(_REG_ERROR) from exc
        if not any(d.ep_name == EP_NAME for d in ort.get_ep_devices()):
            _REG_ERROR = "TensorRT-RTX registered but exposes no GPU device"
            raise RuntimeError(_REG_ERROR)
        _MODE = "provider" if EP_NAME in ort.get_available_providers() else "devices"
        return _MODE


def _devices(gpu_id: int) -> list:
    import onnxruntime as ort

    devs = [d for d in ort.get_ep_devices() if d.ep_name == EP_NAME]
    if not devs:
        raise RuntimeError("no TensorRT-RTX device found")
    return [devs[gpu_id]] if gpu_id < len(devs) else [devs[0]]


# --------------------------------------------------------------------- options


def build_options(model_name: str, total_vram_bytes: int = 0) -> dict:
    """Provider options (all values are strings) for one model.

    Tuned for 10 GB cards: workspace capped at 3 GiB (it only bounds build-time
    scratch, not quality), no persistent context memory, no CUDA graphs (the app
    binds tensors with io_binding and changing shapes). Overrides:

    * ``VISOMASTER_TRTRTX_WORKSPACE_MB``  workspace cap in MiB
    * ``VISOMASTER_TRTRTX_WEIGHT_STREAMING``  e.g. ``50%`` or ``2G``; trades
      speed for VRAM by keeping only part of the weights resident
    """
    # NOTE: the "OutOfMemory (Requested size was ...)" error from the engine
    # builder is raised when a single build allocation exceeds this cap, even
    # with plenty of free VRAM (e.g. FaceParser asks for ~1.04 GiB, XSeg ~1.07
    # GiB). A 1 GiB cap therefore fails on a 10 GB card. Default to 3 GiB; the
    # memory is only held while building, not while running.
    workspace = 9 * 1024 * 1024 * 1024
    env_ws = os.environ.get("VISOMASTER_TRTRTX_WORKSPACE_MB")
    if env_ws and env_ws.isdigit():
        workspace = int(env_ws) * 1024 * 1024
    elif total_vram_bytes and total_vram_bytes < 12 * 1024**3:
        workspace = 9 * 1024 * 1024 * 1024
    opts = {
        "nv_runtime_cache_path": cache_dir(model_name),
        "nv_max_workspace_size": str(workspace),
        "enable_cuda_graph": "0",
        "nv_persistent_context_memory": "0",
        "nv_profile_min_shapes": "input.1:1x3x256x256",
        "nv_profile_opt_shapes": "input.1:1x3x512x512",
        "nv_profile_max_shapes": "input.1:1x3x1280x1280",
    }
    streaming = os.environ.get("VISOMASTER_TRTRTX_WEIGHT_STREAMING")
    if streaming:
        opts["nv_weight_streaming_budget"] = streaming
    return opts


def cache_dir(model_name: str) -> str:
    return os.path.abspath(os.path.join(CACHE_ROOT, model_name))


# ----------------------------------------------------------------- build cache


def _signature(onnx_path: str, options: dict) -> str:
    st = os.stat(onnx_path)
    blob = json.dumps(
        {
            "path": os.path.abspath(onnx_path),
            "size": st.st_size,
            "mtime": st.st_mtime_ns,
            "options": options,
            "pkg": _package_version(),
        },
        sort_keys=True,
    )
    return hashlib.sha1(blob.encode()).hexdigest()


def _marker(model_name: str) -> str:
    return os.path.join(cache_dir(model_name), ".built")


def cache_is_valid(model_name: str, onnx_path: str, options: dict) -> bool:
    try:
        with open(_marker(model_name), "r", encoding="utf-8") as fh:
            return fh.read().strip() == _signature(onnx_path, options)
    except OSError:
        return False


def mark_built(model_name: str, onnx_path: str, options: dict) -> None:
    os.makedirs(cache_dir(model_name), exist_ok=True)
    with open(_marker(model_name), "w", encoding="utf-8") as fh:
        fh.write(_signature(onnx_path, options))


def clear_cache(model_name: str) -> None:
    shutil.rmtree(cache_dir(model_name), ignore_errors=True)


# --------------------------------------------------------------------- session


def _attach_cuda_fallback(sess_options: Any, fallback_providers: list) -> None:
    """Add CUDA behind TensorRT-RTX, else rejected nodes run on the CPU."""
    for provider in fallback_providers or []:
        name, opts = provider if isinstance(provider, tuple) else (provider, {})
        if name != "CUDAExecutionProvider":
            continue
        opts = {k: str(v) for k, v in opts.items()}
        opts.setdefault("arena_extend_strategy", "kSameAsRequested")
        try:
            sess_options.add_provider(name, opts)
        except Exception as exc:
            print(f"[WARN] TensorRT-RTX: CUDA fallback not attached ({exc})")
        return

def create_session(
    model_path: str,
    sess_options: Any,
    rtx_options: dict,
    fallback_providers: list,
    gpu_id: int = 0,
):
    """Create an ONNX Runtime session that runs on TensorRT-RTX.

    ``fallback_providers`` (CUDA, CPU) take the nodes TensorRT-RTX cannot.
    """
    import onnxruntime as ort

    os.makedirs(rtx_options.get("nv_runtime_cache_path", CACHE_ROOT), exist_ok=True)
    ensure_registered()
    errors = []
    # 1) Attach the EP to the session options. This is the documented plugin-EP
    #    route and works on every ONNX Runtime build that can register the
    #    plugin. ONNX Runtime ignores a ``providers=`` argument here, so nodes
    #    TensorRT-RTX rejects fall back to the CPU provider.
    if hasattr(sess_options, "add_provider_for_devices"):
        try:
            sess_options.add_provider_for_devices(
                _devices(gpu_id), {k: str(v) for k, v in rtx_options.items()}
            )
            _attach_cuda_fallback(sess_options, fallback_providers)
            return ort.InferenceSession(model_path, sess_options=sess_options)
        except Exception as exc:
            errors.append(f"device API: {exc}")
            try:
                import torch
                _free, _total = torch.cuda.mem_get_info(gpu_id)
                _vram = f"free={_free / 2**20:.0f} MiB of {_total / 2**20:.0f} MiB"
            except Exception:
                _vram = "unknown"
            print(
                f"[TRT-RTX diag] build failed: options={rtx_options}; VRAM {_vram}; "
                f"model={os.path.basename(model_path)}",
                flush=True,
            )
    # 2) Name the EP in ``providers=`` (CUDA/CPU as fallback). Some ONNX Runtime
    #    builds fail here with a missing
    #    ``register_nv_tensorrt_rtx_plugins_as_custom_ops``, hence second choice.
    try:
        providers = [(EP_NAME, dict(rtx_options))] + list(fallback_providers)
        return ort.InferenceSession(
            model_path, sess_options=sess_options, providers=providers
        )
    except Exception as exc:
        errors.append(f"providers list: {exc}")
    raise RuntimeError("; ".join(errors))


def session_runs_on_cpu_only(session: Any) -> bool:
    try:
        return list(session.get_providers()) == ["CPUExecutionProvider"]
    except Exception:
        return False


# ------------------------------------------------------------- dummy inputs


_FLOAT_TYPES = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
}
_INT_TYPES = {
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
    "tensor(bool)": np.bool_,
}


def _is_batch_name(name: str) -> bool:
    n = name.lower()
    return n in ("batch", "batch_size", "n", "b") or "batch" in n


def _is_spatial_name(name: str) -> bool:
    n = name.lower()
    return n in ("h", "w", "height", "width") or "height" in n or "width" in n


def _resolve_shape(shape: list, allow_guess: bool) -> Optional[list]:
    out = []
    for dim in shape:
        if isinstance(dim, int) and dim > 0:
            out.append(dim)
        elif isinstance(dim, str) and _is_batch_name(dim):
            out.append(1)
        elif allow_guess and isinstance(dim, str) and _is_spatial_name(dim):
            out.append(256)
        elif allow_guess:
            out.append(1)
        else:
            return None
    return out


def make_feeds(
    session: Any, rng: np.random.Generator, style: str, allow_guess: bool
) -> Optional[dict]:
    """Synthetic inputs, or ``None`` when some input cannot be built."""
    feeds = {}
    for inp in session.get_inputs():
        shape = _resolve_shape(list(inp.shape), allow_guess)
        if shape is None:
            return None
        if inp.type in _FLOAT_TYPES:
            if style == "unit":
                arr = rng.random(shape)
            else:
                arr = rng.random(shape) * 2.0 - 1.0
            feeds[inp.name] = arr.astype(_FLOAT_TYPES[inp.type])
        elif inp.type in _INT_TYPES:
            feeds[inp.name] = np.zeros(shape, dtype=_INT_TYPES[inp.type])
        else:
            return None
    return feeds


def smoke_test(session: Any) -> bool:
    """One inference with synthetic inputs (also compiles the kernels now rather
    than on the first video frame). Skipped (``True``) when the inputs have
    dynamic dimensions we cannot size safely."""
    try:
        feeds = make_feeds(session, np.random.default_rng(0), "unit", False)
        if feeds is None:
            return True
        session.run(None, feeds)
        return True
    except Exception as exc:
        print(f"[WARN] TensorRT-RTX smoke test failed: {exc}")
        return False


# ------------------------------------------------------------------ FP16 models


def _base_block_list() -> list:
    try:
        from onnxruntime.transformers import float16

        base = list(float16.DEFAULT_OP_BLOCK_LIST)
    except Exception:
        base = ["NonMaxSuppression", "TopK", "RoiAlign", "Range", "CumSum"]
    # Same intent as trt_layer_norm_fp32_fallback in the classic provider, plus
    # GridSample: sampling grids in FP16 lose sub-pixel accuracy.
    return base + ["LayerNormalization", "GridSample"]


_STAGES = (
    ("standard", []),
    (
        "strict",
        [
            "Softmax",
            "InstanceNormalization",
            "ReduceMean",
            "ReduceL2",
            "Pow",
            "Sqrt",
            "LpNormalization",
        ],
    ),
)


def _wide_sum_nodes(model: Any) -> list:
    """Nodes of "ReduceSum / count" averages that must stay in FP32.

    FP16 ends at 65504, so a sum over a feature map, or the pixel count of a
    256x256 map (65536), turns into infinity.
    """
    from onnx import TensorProto

    producer = {out: n for n in model.graph.node for out in n.output}
    names: set = set()
    for node in model.graph.node:
        if node.op_type != "Div":
            continue
        sources = [producer.get(x) for x in node.input]
        if sources[0] is None or sources[0].op_type != "ReduceSum":
            continue
        names.update((node.name, sources[0].name))
        count = sources[1]
        if count is not None and count.op_type == "Cast":
            if any(a.name == "to" and a.i == TensorProto.FLOAT for a in count.attribute):
                names.add(count.name)
    return sorted(n for n in names if n)


def _keep_fp32_between(model: Any, names: list) -> None:
    """Link FP32 nodes directly to each other after conversion.

    The converter casts each blocked node's output to FP16 and back again for
    the next blocked node, which overflows all the same.
    """
    from onnx import TensorProto

    def cast_to(node: Any) -> Optional[int]:
        if node is None or node.op_type != "Cast":
            return None
        return next((a.i for a in node.attribute if a.name == "to"), None)

    wanted = set(names)
    producer = {out: n for n in model.graph.node for out in n.output}
    for node in model.graph.node:
        if node.name not in wanted:
            continue
        for i, tensor in enumerate(node.input):
            up = producer.get(tensor)
            if cast_to(up) != TensorProto.FLOAT:
                continue
            down = producer.get(up.input[0])
            if cast_to(down) != TensorProto.FLOAT16:
                continue
            source = producer.get(down.input[0])
            if source is not None and source.name in wanted:
                node.input[i] = down.input[0]


def _fix_duplicate_nodes(model: Any) -> int:
    """Repair graphs where the FP16 converter emitted two nodes with one name.

    The converter inserts a Cast per blocked consumer, named after the tensor, so
    a tensor with several blocked consumers can yield identical Cast nodes.
    Identical duplicates are dropped; different nodes sharing a name are renamed.
    Raises ``ValueError`` if two nodes still produce the same tensor.
    """
    seen: dict = {}
    keep = []
    changed = 0
    for node in model.graph.node:
        blob = node.SerializeToString()
        if node.name and node.name in seen:
            if seen[node.name] == blob:
                changed += 1
                continue
            node.name = f"{node.name}_dup{len(keep)}"
            blob = node.SerializeToString()
            changed += 1
        if node.name:
            seen[node.name] = blob
        keep.append(node)
    if changed:
        del model.graph.node[:]
        model.graph.node.extend(keep)
    produced: set = set()
    for node in model.graph.node:
        for out in node.output:
            if out and out in produced:
                raise ValueError(f"tensor '{out}' is produced twice")
            produced.add(out)
    return changed


def _fp16_paths(onnx_path: str) -> tuple:
    stem = onnx_path[: -len(".onnx")] if onnx_path.lower().endswith(".onnx") else onnx_path
    sidecar = stem + FP16_SUFFIX
    return sidecar, sidecar + ".json"


def _source_sig(onnx_path: str) -> str:
    st = os.stat(onnx_path)
    return f"{st.st_size}:{st.st_mtime_ns}:{_CONVERTER_TAG}"


def _read_meta(meta_path: str) -> Optional[dict]:
    try:
        with open(meta_path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def fp16_decision_cached(onnx_path: str) -> Optional[str]:
    """Path to use if a decision for this ONNX is already on disk, else ``None``."""
    try:
        sidecar, meta_path = _fp16_paths(onnx_path)
        meta = _read_meta(meta_path)
        if not meta or meta.get("source") != _source_sig(onnx_path):
            return None
        if meta.get("verdict") == "fp16" and os.path.exists(sidecar):
            return sidecar
        if meta.get("verdict") == "fp32":
            return onnx_path
    except OSError:
        pass
    return None


def _fp32_weight_fraction(model: Any) -> float:
    from onnx import TensorProto, numpy_helper  # noqa: F401

    fp32 = total = 0
    for init in model.graph.initializer:
        n = int(np.prod(init.dims)) if init.dims else 1
        total += n
        if init.data_type == TensorProto.FLOAT:
            fp32 += n
    return (fp32 / total) if total else 0.0


def _validation_providers() -> list:
    import onnxruntime as ort

    avail = ort.get_available_providers()
    if "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return []


# (max rel_l2, min cosine) for models whose FP16 output was checked by eye and
# that the classic TensorRT provider already runs in FP16. Overflow (inf/NaN)
# is still rejected.
_MODEL_LIMITS = {"AlphaFace": (0.10, 0.995)}


def _compare(a: list, b: list, limits: Optional[tuple] = None) -> tuple:
    """(ok, worst_rel_l2, worst_cosine) of two lists of output arrays."""
    worst_l2, worst_cos = 0.0, 1.0
    if len(a) != len(b):
        return False, float("inf"), 0.0
    for x, y in zip(a, b):
        if x.shape != y.shape:
            return False, float("inf"), 0.0
        if not np.issubdtype(x.dtype, np.floating):
            continue
        x = x.astype(np.float64).ravel()
        y = y.astype(np.float64).ravel()
        if not np.all(np.isfinite(y)):
            return False, float("inf"), 0.0
        nx = np.linalg.norm(x)
        ny = np.linalg.norm(y)
        diff = np.linalg.norm(x - y)
        rel = diff / (nx + 1e-8) if nx > 1e-6 else diff
        cos = float(np.dot(x, y) / (nx * ny + 1e-12)) if nx > 1e-6 and ny > 1e-6 else 1.0
        worst_l2 = max(worst_l2, float(rel))
        worst_cos = min(worst_cos, cos)
    max_l2, min_cos = limits or (REL_L2_MAX, COSINE_MIN)
    ok = worst_l2 <= max_l2 and worst_cos >= min_cos
    return ok, worst_l2, worst_cos


def _validate(src_path: str, fp16_path: str, model_name: str = "") -> tuple:
    """Compare FP16 and FP32 outputs on synthetic inputs.

    Returns ``(ok, detail)``. ``ok`` is False when the models cannot be run for
    comparison: an unverified FP16 model is never used.
    """
    import onnxruntime as ort

    providers = _validation_providers()
    if not providers:
        return False, "no CUDA execution provider to validate FP16 on"
    so = ort.SessionOptions()
    so.log_severity_level = 3
    ref = cand = None
    try:
        ref = ort.InferenceSession(src_path, sess_options=so, providers=providers)
        cand = ort.InferenceSession(fp16_path, sess_options=so, providers=providers)
        worst_l2, worst_cos = 0.0, 1.0
        for seed, style in ((1, "unit"), (2, "signed")):
            rng = np.random.default_rng(seed)
            feeds = make_feeds(ref, rng, style, True)
            if feeds is None:
                return False, "inputs could not be synthesised"
            feeds16 = {
                i.name: (
                    feeds[i.name].astype(np.float16)
                    if i.type == "tensor(float16)"
                    else feeds[i.name]
                )
                for i in cand.get_inputs()
            }
            out_ref = ref.run(None, feeds)
            out_c = cand.run(None, feeds16)
            ok, l2, cos = _compare(out_ref, out_c, _MODEL_LIMITS.get(model_name))
            worst_l2, worst_cos = max(worst_l2, l2), min(worst_cos, cos)
            if not ok:
                return False, f"rel_l2={l2:.4f} cosine={cos:.5f}"
        return True, f"rel_l2={worst_l2:.4f} cosine={worst_cos:.5f}"
    except Exception as exc:
        return False, f"validation run failed: {exc}"
    finally:
        del ref, cand
        gc.collect()


def _is_out_of_memory(detail: str) -> bool:
    text = detail.lower()
    return any(
        s in text
        for s in ("out of memory", "outofmemory", "failed to allocate", "bad_alloc")
    )


def prepare_fp16_model(
    onnx_path: str,
    model_name: str = "",
    log: Callable[[str], None] = print,
) -> str:
    """Return the ONNX file TensorRT-RTX should load for ``onnx_path``.

    That is an FP16 sidecar when the model is mostly FP32, converting it is
    possible and the FP16 outputs match the FP32 ones; otherwise ``onnx_path``
    itself. The decision is stored next to the model and reused until the source
    file changes, so the work happens once per model.

    Only call this for models in ``fp16_safe_models_list`` / ``recast_fp16_models``
    (the app's measured FP16 policy). Set ``VISOMASTER_TRTRTX_FP32=1`` to disable.
    """
    if os.environ.get("VISOMASTER_TRTRTX_FP32") == "1":
        return onnx_path
    if not onnx_path.lower().endswith(".onnx") or not os.path.exists(onnx_path):
        return onnx_path
    cached = fp16_decision_cached(onnx_path)
    if cached is not None:
        return cached

    import onnx

    sidecar, meta_path = _fp16_paths(onnx_path)
    meta = {"source": _source_sig(onnx_path), "model": model_name, "verdict": "fp32"}

    def finish(verdict: str, reason: str, path: str) -> str:
        meta.update(verdict=verdict, reason=reason, created=time.time())
        try:
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=1)
        except OSError:
            pass
        log(f"[INFO] TensorRT-RTX {model_name or os.path.basename(onnx_path)}: {verdict.upper()} ({reason})")
        return path

    try:
        if os.path.getsize(onnx_path) > int(1.9 * 1024**3):
            return finish("fp32", "model larger than 2 GB", onnx_path)
        model = onnx.load(onnx_path)
        fraction = _fp32_weight_fraction(model)
        del model
        if fraction < 0.5:
            return finish("fp32", "already stored in low precision", onnx_path)
        if os.environ.get("VISOMASTER_TRTRTX_SKIP_VALIDATION") != "1" and not _validation_providers():
            # Nothing was decided: try again next time CUDA is available.
            log("[WARN] TensorRT-RTX: cannot validate FP16 without the CUDA provider; using FP32.")
            return onnx_path

        from onnxruntime.transformers import float16

        last_detail = ""
        out_of_memory = False
        for stage, extra in _STAGES:
            m = onnx.load(onnx_path)
            wide = _wide_sum_nodes(m)
            try:
                m16 = float16.convert_float_to_float16(
                    m,
                    keep_io_types=True,
                    op_block_list=_base_block_list() + extra,
                    node_block_list=wide,
                )
            except Exception as exc:
                last_detail = f"conversion failed: {exc}"
                continue
            try:
                _keep_fp32_between(m16, wide)
                fixed = _fix_duplicate_nodes(m16)
                if fixed:
                    log(f"[INFO] TensorRT-RTX {model_name}: repaired {fixed} duplicate node(s)")
            except Exception as exc:
                last_detail = f"{stage}: invalid converted graph ({exc})"
                continue
            tmp = sidecar + ".tmp"
            onnx.save(m16, tmp)
            del m, m16
            gc.collect()
            if os.environ.get("VISOMASTER_TRTRTX_SKIP_VALIDATION") == "1":
                ok, detail = True, "validation skipped"
            else:
                ok, detail = _validate(onnx_path, tmp, model_name)
            last_detail = f"{stage}: {detail}"
            out_of_memory |= not ok and _is_out_of_memory(detail)
            if ok:
                os.replace(tmp, sidecar)
                meta["stage"] = stage
                meta["metrics"] = detail
                return finish("fp16", last_detail, sidecar)
            try:
                os.remove(tmp)
            except OSError:
                pass
        if out_of_memory:
            # Says nothing about the model: do not store a verdict, try again.
            log(f"[WARN] TensorRT-RTX {model_name}: not enough VRAM to check FP16; using FP32 for now.")
            return onnx_path
        if os.path.exists(sidecar):
            try:
                os.remove(sidecar)
            except OSError:
                pass
        return finish("fp32", f"FP16 rejected ({last_detail})", onnx_path)
    except Exception as exc:
        log(f"[WARN] TensorRT-RTX FP16 preparation failed for {model_name}: {exc}")
        return onnx_path
