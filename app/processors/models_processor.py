import threading
import os
import subprocess as sp
import gc
import itertools
from functools import partial
import json
import re
import sys
import tempfile
import time
import traceback
from typing import Dict, TYPE_CHECKING, Any, Optional
from packaging import version
import numpy as np

try:
    import onnxruntime
except ImportError as _ort_err:
    print("\n" + "=" * 70)
    print("[FATAL] onnxruntime failed to import.")
    print(f"  Error: {_ort_err}")
    print()
    print("  COMMON FIXES:")
    print("  1. Install Visual C++ Redistributable 2019 (x64) from Microsoft.")
    print("     Download: https://aka.ms/vs/17/release/vc_redist.x64.exe")
    print("  2. Ensure CUDA 12.x runtime DLLs are present (cudart64_12.dll etc.).")
    print(
        "     Install CUDA Toolkit 12.x from https://developer.nvidia.com/cuda-downloads"
    )
    print("  3. On Windows 10 older than 1903: update Windows or install KB4571756.")
    print("  4. Portable install: run 'Check / Update Dependencies' in the Launcher.")
    print("=" * 70 + "\n")
    raise

import torch
import onnx
from torchvision.transforms import v2

from app.processors.utils import faceutil
from app.processors.utils import platform_support
from app.processors.utils import grouped_launch
from app.processors.utils import trt_rtx_support

from PySide6 import QtCore

# TENSORRT IMPORT
try:
    import tensorrt as trt

    TENSORRT_AVAILABLE = True
except ModuleNotFoundError:
    print("[WARN] No TensorRT Found")
    TENSORRT_AVAILABLE = False
    trt = None

from app.processors.models_data import (
    models_dir,
    models_list,
    compound_models_mapping,
    restorer_model_mapping,
    fp16_safe_models_list,
    tensorrt_shape_infer_models,
    recast_model_names,
    recast_fp16_models,
    recast_rtx_fp16_models,
    RECAST_CUDA_ARENA_SAME_AS_REQUESTED,
    RECAST_TRT_WORKSPACE_CAP_BYTES,
    trt_rtx_excluded_models,
    ARCFACE_DST,
    FFHQ_KPS,
    LANDMARKS_SUBSET_IDXS,
)

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow

# --- Global Configuration ---

onnxruntime.set_default_logger_severity(4)
onnxruntime.log_verbosity_level = -1


# --- Isolated Process Worker ---
# The ONNX/TensorRT engine-build probe lives in
# app/processors/onnx_probe_runner.py and is launched as a subprocess with
# piped output (see _run_build_probe), so the build log can be streamed to
# the progress dialog while the build runs.


# Per-face toggles the pipeline only honours while the master "Edit Faces" button is on.
_EDIT_BUTTON_GATED_TOGGLES = frozenset(
    {
        "FaceEditorEnableToggle",
        "FaceMakeupEnableToggle",
        "HairMakeupEnableToggle",
        "EyeBrowsMakeupEnableToggle",
        "LipsMakeupEnableToggle",
    }
)
# Toggles that only run when the face pipeline runs at all, i.e. while the
# "Swap Faces" OR the "Edit Faces" button is on (expression restorer incl. Recast,
# auto mouth, retargeting).
_PIPELINE_GATED_TOGGLES = frozenset(
    {
        "FaceExpressionEnableBothToggle",
        "AutoMouthExpressionEnableToggle",
        "FaceExpressionRetargetingEyesBothEnableToggle",
        "FaceExpressionRetargetingLipsBothEnableToggle",
    }
)

class _FirstRunTimedSession(onnxruntime.InferenceSession):
    """InferenceSession that reports its FIRST inference to an optional hook.

    TensorRT builds (or re-builds a stale) engine lazily on the first run, so
    that is where an "engine cache update" actually blocks the app. The hook
    returns a callable that is invoked with True/False when that run ends.
    """

    _vm_first_run_hook = None
    _vm_first_run_claimed = False
    _vm_claim_lock = threading.Lock()

    def _vm_timed(self, fn, *args, **kwargs):
        hook = self._vm_first_run_hook
        if hook is None or self._vm_first_run_claimed:
            return fn(*args, **kwargs)
        with _FirstRunTimedSession._vm_claim_lock:
            if self._vm_first_run_claimed:
                return fn(*args, **kwargs)
            self._vm_first_run_claimed = True
        try:
            end = hook()
        except Exception:
            end = None
        try:
            result = fn(*args, **kwargs)
        except BaseException:
            if end is not None:
                end(False)
            raise
        if end is not None:
            end(True)
        return result

    def run(self, *args, **kwargs):
        return self._vm_timed(super().run, *args, **kwargs)

    def run_with_iobinding(self, *args, **kwargs):
        return self._vm_timed(super().run_with_iobinding, *args, **kwargs)


class ModelsProcessor(QtCore.QObject):
    """
    Central hub for managing AI models (ONNX, TensorRT, PyTorch).
    Handles:
    - Model Loading/Unloading (Thread-safe)
    - TensorRT Engine compilation and caching
    - Inference wrapper methods for various tasks (detection, swapping, restoration)
    - GPU memory management
    """

    processing_complete = QtCore.Signal()
    model_loaded = QtCore.Signal()  # Signal emitted with Onnx InferenceSession

    # Signal to request the GUI thread to show the build dialog
    # Arguments: (str: window_title, str: label_text)
    show_build_dialog = QtCore.Signal(str, str)
    # Signal to request the GUI thread to hide the build dialog
    hide_build_dialog = QtCore.Signal()

    # TensorRT engine-build popup (see app/ui/widgets/trt_build_dialog.py).
    # Every build is a "job" so overlapping builds cannot close each other's popup.
    # Arguments: (job_id, model_name, max_attempts, show_delay_ms)
    trt_build_started = QtCore.Signal(str, str, int, int)
    # Arguments: (job_id, attempt_number)
    trt_build_attempt = QtCore.Signal(str, int)
    # Arguments: (job_id, status_line)
    trt_build_status = QtCore.Signal(str, str)
    # Arguments: (job_id,) - always emitted, success or not
    trt_build_finished = QtCore.Signal(str)

    def __init__(self, main_window: "MainWindow", device: str = "") -> None:
        """
        Initialises the ModelsProcessor.

        Sets up all model dictionaries, TensorRT options, provider lists,
        and helper state (locks, sync vectors). Sub-processors are managed externally.

        Args:
            main_window: The application's MainWindow, used to access UI controls and signals.
            device: Torch/ONNX device string — ``"cuda"``, ``"mps"`` or ``"cpu"``.
                Defaults to the best backend this machine actually has.
        """
        super().__init__()
        self.main_window = main_window
        self.gpu_id = getattr(main_window, "gpu_id", 0)
        device = device or platform_support.default_torch_device()
        self.provider_name = platform_support.default_execution_provider()

        # NOTE: internal_deep_copied_kv_map / internal_kv_map_source_filename were
        # placeholder attributes for a planned per-session KV-map cache.  They are
        # currently unused (never written after __init__).  If a future feature
        # populates them, ensure a matching cleanup path is added to the force-unload
        # path (force_unload path) so the tensors are freed.
        self.internal_deep_copied_kv_map: Dict[str, Dict[str, torch.Tensor]] | None = (
            None
        )
        self.internal_kv_map_source_filename: str | None = None
        # `device` may arrive bare ("cuda") from a caller or already indexed
        # ("cuda:0") from default_torch_device(); normalise before use.
        # device_type must stay bare: it is handed straight to ONNX Runtime as
        # io_binding(device_type=...), which rejects "cuda:0".
        device_type = device.split(":", 1)[0]
        # Only CUDA has addressable per-index devices; "mps" and "cpu" are bare.
        self.device = (
            f"{device_type}:{self.gpu_id}" if device_type == "cuda" else device_type
        )
        self.device_type = device_type
        if self.gpu_id != 0 and device_type == "cuda":
            torch.cuda.set_device(self.gpu_id)
        self.model_lock = threading.RLock()  # Reentrant lock for model access

        self.cuda_graph_capture_lock = threading.Lock()

        # --- TENSORRT WORKSPACE ---
        MIN_WORKSPACE_SIZE = 1073741824  # 1 GB
        FALLBACK_WORKSPACE_SIZE = 2147483648  # 2 GB

        workspace_size = FALLBACK_WORKSPACE_SIZE

        # Prevent silent C++ driver crashes by ensuring CUDA is requested
        # and physically available before querying device properties.
        if self.device_type == "cuda" and torch.cuda.is_available():
            try:
                # Get total GPU memory in bytes
                total_vram = torch.cuda.get_device_properties(self.gpu_id).total_memory
                # Cap the TensorRT workspace at 20% of total VRAM (2 GB on a 10 GB
                # card). The workspace limits the scratch memory tactics may use, so
                # a lower cap also lowers each engine's runtime memory. Only applies
                # when an engine is (re)built: delete tensorrt-engines/ to rebuild.
                calculated_workspace = int(total_vram * 0.40)
                # Enforce a minimum of 1 GB to avoid compilation failures on very low-end GPUs
                workspace_size = max(calculated_workspace, MIN_WORKSPACE_SIZE)
            except Exception as e:
                print(f"[WARN] Failed to retrieve CUDA properties: {e}")
                workspace_size = FALLBACK_WORKSPACE_SIZE

        # Default TensorRT options
        self.trt_ep_options: Dict[str, Any] = {
            "device_id": self.gpu_id,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": "tensorrt-engines",
            "trt_timing_cache_enable": True,
            "trt_timing_cache_path": "tensorrt-engines",
            "trt_dump_ep_context_model": True,
            "trt_ep_context_file_path": "tensorrt-engines",
            "trt_layer_norm_fp32_fallback": True,
            "trt_max_workspace_size": workspace_size,
            "trt_builder_optimization_level": 5,
        }

        # Default CoreML options (macOS). MLProgram is the modern model format and
        # is required for fp16 compute; ALL lets CoreML place ops on the Neural
        # Engine / GPU / CPU as it sees fit.
        #
        # RequireStaticInputShapes is not optional. Several models here (RetinaFace
        # / det_10g among them) have dynamic dimensions, and CoreML silently
        # produces wrong-shaped outputs for those subgraphs — inference fails with
        # "Invalid shape for output feature". Restricting CoreML to statically
        # shaped subgraphs makes it hand the dynamic ones back to the CPU EP, which
        # is both correct and, for those specific graphs, no slower.
        self.coreml_ep_options: Dict[str, Any] = {
            "ModelFormat": "MLProgram",
            "MLComputeUnits": "ALL",
            "RequireStaticInputShapes": "1",
            "AllowLowPrecisionAccumulationOnGPU": "1",
        }

        # A set to keep track of models that have been loaded but
        # have not had their engine built (lazy build).
        self.models_pending_build: set = set()
        self._build_job_seq = itertools.count(1)

        self._models_loading: set = set()
        # True while the "TensorRT-RTX" provider is selected (see trt_rtx_support).
        # Must match the default: change_execution_provider() does nothing when
        # the requested provider is already the current one.
        self.use_trt_rtx: bool = self.provider_name == "TensorRT-RTX"
        self.providers: list = self._default_providers()
        self.syncvec = torch.empty((1, 1), dtype=torch.float32, device=self.device)
        self.nThreads = 1

        # Initialize models and models_path dictionaries
        self.models: Dict[str, Any] = {}
        self.models_path: Dict[str, str] = {}
        self.models_data: Dict[str, Dict[str, Any]] = {}

        for model_data in models_list:
            model_name, model_path = model_data["model_name"], model_data["local_path"]
            self.models[model_name] = None  # Model Instance placeholder
            self.models_path[model_name] = model_path
            self.models_data[model_name] = {
                "local_path": model_data["local_path"],
                "hash": model_data["hash"],
                "url": model_data.get("url"),
            }

        self.force_unload_in_progress = False

        # --- SMART UNLOAD STATE ---
        self.deferred_unloads: Dict[str, Dict[str, Any]] = {}

        # Initialize Mask Latent
        self.lp_mask_crop_latent = faceutil.create_faded_inner_mask(
            size=(64, 64),
            border_thickness=3,
            fade_thickness=8,
            blur_radius=3,
            device=self.device,
        )
        self.lp_mask_crop_latent = torch.unsqueeze(
            self.lp_mask_crop_latent, 0
        )  # Shape: [1, 64, 64]

        # Initialize Clip
        self.clip_session: list = []

        # --- Face Analysis Constants (ArcFace/Landmarks) ---
        self.arcface_dst: np.ndarray = ARCFACE_DST
        self.FFHQ_kps: np.ndarray = FFHQ_KPS
        self.LandmarksSubsetIdxs: list[int] = LANDMARKS_SUBSET_IDXS
        self.anchors: list = []
        self.emap: list[Any] | np.ndarray = []
        self.face_denoiser: Any = None

        self.normalize = v2.Normalize(
            mean=[0.0, 0.0, 0.0], std=[1 / 1.0, 1 / 1.0, 1 / 1.0]
        )

    @property
    def binding_device_id(self) -> int:
        return self.gpu_id if self.device_type != "cpu" else 0

    def _make_build_job_id(self, kind: str, name: str) -> str:
        return f"{kind}:{name}:{next(self._build_job_seq)}"

    def _run_build_probe(
        self,
        onnx_path: str,
        providers_list: list,
        trt_options: Dict[str, Any],
        session_options_dict: Dict[str, Any],
        model_name: str,
        timeout_seconds: int = 900,
        job_id: Optional[str] = None,
        rtx_config: Optional[Dict[str, Any]] = None,
    ) -> int:
        config = {
            "model_path": onnx_path,
            "providers": providers_list,
            "trt_options": trt_options,
            "session_options": session_options_dict,
        }
        if rtx_config:
            config["rtx"] = rtx_config

        config_path = None
        probe_process = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".json",
                prefix="vm_probe_",
                delete=False,
                encoding="utf-8",
            ) as handle:
                json.dump(config, handle)
                config_path = handle.name

            runner_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "onnx_probe_runner.py"
            )
            probe_process = sp.Popen(
                [sys.executable, "-u", runner_path, config_path],
                stdout=sp.PIPE,
                stderr=sp.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )

            def _pump_output() -> None:
                assert probe_process.stdout is not None
                last_status_emit = 0.0
                for line in probe_process.stdout:
                    text = line.rstrip("\r\n")
                    print(text, flush=True)
                    # Forward the latest build log line to the popup, throttled so
                    # a chatty builder cannot flood the GUI event queue.
                    if job_id and text.strip():
                        now = time.monotonic()
                        if now - last_status_emit >= 0.3:
                            last_status_emit = now
                            self.trt_build_status.emit(job_id, text.strip())

            reader = threading.Thread(target=_pump_output, daemon=True)
            reader.start()

            deadline = time.monotonic() + timeout_seconds
            app = QtCore.QCoreApplication.instance()
            on_gui_thread = (
                app is not None and QtCore.QThread.currentThread() == app.thread()
            )
            while probe_process.poll() is None:
                if time.monotonic() > deadline:
                    print(
                        f"[ERROR] Probe process for {model_name} timed out! Terminating."
                    )
                    self._terminate_probe(probe_process)
                    print(
                        f"[INFO] Cleaning up corrupted TensorRT cache for {model_name} due to timeout..."
                    )
                    self._clean_tensorrt_cache(onnx_path, trt_options)
                    raise RuntimeError("TensorRT Engine build timed out.")
                if on_gui_thread:
                    # Keep the build popup painting/ticking while we wait.
                    QtCore.QCoreApplication.processEvents()
                time.sleep(0.05)

            reader.join(timeout=5)
            return (
                probe_process.returncode
                if probe_process.returncode is not None
                else 1
            )
        finally:
            if probe_process is not None and probe_process.poll() is None:
                self._terminate_probe(probe_process)
            if config_path:
                try:
                    os.remove(config_path)
                except OSError:
                    pass

    # ---- TensorRT-RTX -------------------------------------------------------

    @staticmethod
    def _run_keeping_gui_alive(fn):
        """Run ``fn`` in a worker thread while the GUI thread keeps painting."""
        app = QtCore.QCoreApplication.instance()
        on_gui_thread = (
            app is not None and QtCore.QThread.currentThread() == app.thread()
        )
        if not on_gui_thread:
            return fn()
        outcome: Dict[str, Any] = {}

        def _target() -> None:
            try:
                outcome["value"] = fn()
            except BaseException as err:  # re-raised below on the caller's thread
                outcome["error"] = err

        thread = threading.Thread(target=_target, daemon=True)
        thread.start()
        while thread.is_alive():
            QtCore.QCoreApplication.processEvents()
            time.sleep(0.05)
        thread.join()
        if "error" in outcome:
            raise outcome["error"]
        return outcome.get("value")

    def _prepare_rtx_model(self, model_name: str, onnx_path: str) -> str:
        """ONNX file TensorRT-RTX should load: an FP16 sidecar for models the app
        treats as FP16-safe (TensorRT-RTX is strongly typed, so the FP16 has to be
        in the file), otherwise the file itself."""
        if not (
            model_name in fp16_safe_models_list
            or model_name in recast_fp16_models
            or model_name in recast_rtx_fp16_models
        ):
            return onnx_path
        cached = trt_rtx_support.fp16_decision_cached(onnx_path)
        if cached is not None:
            return cached
        job_id = self._make_build_job_id("rtxfp16", model_name)
        self.trt_build_started.emit(job_id, model_name, 1, 120)
        self.trt_build_status.emit(
            job_id, "Creating and validating the FP16 model for TensorRT-RTX..."
        )
        try:
            return self._run_keeping_gui_alive(
                lambda: trt_rtx_support.prepare_fp16_model(onnx_path, model_name)
            )
        except Exception as err:
            print(f"[WARN] FP16 preparation failed for {model_name}: {err}")
            return onnx_path
        finally:
            self.trt_build_finished.emit(job_id)

    def _open_grouped_rtx_session(
        self, model_name: str, onnx_path: str, rtx_options: dict, providers: list
    ) -> Any:
        """TensorRT-RTX session replayed as a CUDA graph; a plain one if that fails."""

        def _open(options: dict, fallback: list) -> Any:
            session_options = onnxruntime.SessionOptions()
            session_options.log_severity_level = 3
            return trt_rtx_support.create_session(
                onnx_path, session_options, options, fallback, self.gpu_id
            )

        try:
            stream = grouped_launch.own_stream(self.gpu_id)
            handle = str(int(stream.cuda_stream))
            fallback = [
                (p[0], {**p[1], "user_compute_stream": handle})
                if isinstance(p, tuple) and p[0] == "CUDAExecutionProvider"
                else p
                for p in providers
            ]
            session = _open(
                {
                    **rtx_options,
                    "enable_cuda_graph": "1",
                    "nv_persistent_context_memory": "1",
                    "user_compute_stream": handle,
                },
                fallback,
            )
            worker = self.main_window.function_worker
            grouped_launch.group_launches(
                session,
                self.gpu_id,
                int(stream.cuda_stream),
                partial(worker._ort_inference_gate, exclusive=True),
                dict.fromkeys(("batch", "batch_size", "N", "None"), 1),
            )
            session._vm_stream = stream  # lives and dies with the session
            print(f"[INFO] CUDA graph active for {model_name}.")
            return session
        except Exception as error:
            print(f"[WARN] {model_name} runs without a CUDA graph: {error}")
            session = None
            return _open(rtx_options, providers)

    def _ensure_rtx_cache(
        self,
        model_name: str,
        onnx_path: str,
        rtx_options: Dict[str, Any],
        fallback_providers: list,
    ) -> bool:
        """Build the TensorRT-RTX engine cache in an isolated process.

        True when the cache is ready, False when the build failed (the caller then
        runs the model on CUDA instead).
        """
        if trt_rtx_support.cache_is_valid(model_name, onnx_path, rtx_options):
            return True
        max_attempts = 2
        job_id = self._make_build_job_id("rtx", model_name)
        self.trt_build_started.emit(job_id, model_name, max_attempts, 120)
        providers_list = [(trt_rtx_support.EP_NAME, rtx_options)] + list(
            fallback_providers
        )
        try:
            for attempt in range(max_attempts):
                self.trt_build_attempt.emit(job_id, attempt + 1)
                exit_code = self._run_build_probe(
                    onnx_path,
                    providers_list,
                    {"device_id": self.gpu_id},
                    {"intra_op_num_threads": 1},
                    model_name,
                    timeout_seconds=600,
                    job_id=job_id,
                    rtx_config={"options": rtx_options, "gpu_id": self.gpu_id},
                )
                if exit_code == 0:
                    trt_rtx_support.mark_built(model_name, onnx_path, rtx_options)
                    return True
                print(
                    f"[WARN] TensorRT-RTX build attempt {attempt + 1} for "
                    f"{model_name} failed (exit code {exit_code})."
                )
                trt_rtx_support.clear_cache(model_name)
        except Exception:
            traceback.print_exc()
            trt_rtx_support.clear_cache(model_name)
        finally:
            self.trt_build_finished.emit(job_id)
        return False

    def _ensure_trt_ready_onnx(self, model_name: str, onnx_path: str) -> str:
        if model_name not in tensorrt_shape_infer_models:
            return onnx_path
        if not onnx_path.lower().endswith(".onnx"):
            return onnx_path

        sidecar_path = onnx_path[: -len(".onnx")] + ".trtshape.onnx"
        try:
            if os.path.exists(sidecar_path) and (
                os.path.getmtime(sidecar_path) >= os.path.getmtime(onnx_path)
            ):
                return sidecar_path

            print(
                f"[INFO] Preparing TensorRT-ready (shape-inferred) ONNX for {model_name}..."
            )
            from onnxruntime.tools.onnx_model_utils import make_dim_param_fixed
            from onnxruntime.tools.symbolic_shape_infer import (
                SymbolicShapeInference,
            )

            model = onnx.load(onnx_path)
            try:
                make_dim_param_fixed(model.graph, "batch", 1)
            except Exception as dim_err:
                print(f"[WARN] Could not pin batch dim for {model_name}: {dim_err}")
            model = SymbolicShapeInference.infer_shapes(
                model, auto_merge=True, guess_output_rank=True
            )
            onnx.save(model, sidecar_path)
            del model
            gc.collect()
            print(f"[INFO] Wrote shape-inferred ONNX: {os.path.basename(sidecar_path)}")
            return sidecar_path
        except Exception as e:
            print(
                f"[WARN] Shape-inference preprocessing failed for {model_name} ({e}). "
                f"Falling back to the original ONNX."
            )
            traceback.print_exc()
            return onnx_path

    def _check_tensorrt_cache_state(
        self, model_name: str, onnx_path: str
    ) -> str | None:
        """
        Checks if a valid TensorRT cache (ctx and engine file) exists for the given model.

        Returns:
            "LEGACY": if a valid legacy cache (generic TensorrtExecutionProvider_ naming) is found.
            "EXPLICIT": if a valid explicit cache (custom model_name prefix) is found.
            None: if no valid cache is found.
        """
        try:
            cache_dir = "tensorrt-engines"
            base_onnx_name = os.path.splitext(os.path.basename(onnx_path))[0]

            # Support both UI model names (explicit prefix) and base ONNX file names (legacy prefix)
            possible_prefixes = list(dict.fromkeys([model_name, base_onnx_name]))

            for prefix in possible_prefixes:
                ctx_file_name = f"{prefix}_ctx.onnx"
                ctx_file_path = os.path.join(cache_dir, ctx_file_name)

                if os.path.exists(ctx_file_path) and os.path.isfile(ctx_file_path):
                    with open(ctx_file_path, "rb") as f:
                        content = f.read()

                    # Look for the engine name embedded in the context file using regex
                    match = re.search(rb"[A-Za-z0-9_.-]+\.engine", content)
                    if not match:
                        continue  # Keep searching next prefix instead of failing early

                    engine_name = match.group(0).decode("utf-8")
                    engine_subdirectory_name = os.path.basename(cache_dir)

                    # Check root cache directory and subdirectory
                    engine_file_path_root = os.path.join(cache_dir, engine_name)
                    engine_file_path_sub = os.path.join(
                        cache_dir, engine_subdirectory_name, engine_name
                    )

                    if os.path.exists(engine_file_path_root) or os.path.exists(
                        engine_file_path_sub
                    ):
                        if engine_name.startswith("TensorrtExecutionProvider_"):
                            return "LEGACY"
                        return "EXPLICIT"

            return None  # No valid engine found after checking all prefixes

        except Exception as e:
            print(f"[ERROR] Failed TensorRT cache state check for {model_name}: {e}")
            return None

    def _reconcile_trt_precision(
        self,
        model_name: str,
        onnx_path: str,
        fp16: bool,
        trt_options: Dict[str, Any],
    ) -> None:
        """
        Remembers which precision (FP16 / FP32) a model's TensorRT engine was built
        with and drops the cached engine when the precision it must use now differs,
        so a stale engine is never reused. Caches created before this check have no
        record and are assumed to match.
        """
        if not any(
            (p[0] if isinstance(p, tuple) else p) == "TensorrtExecutionProvider"
            for p in self.providers
        ):
            return
        cache_dir = trt_options.get("trt_engine_cache_path", "tensorrt-engines")
        marker_path = os.path.join(cache_dir, f"{model_name}.precision")
        wanted = "fp16" if fp16 else "fp32"
        try:
            os.makedirs(cache_dir, exist_ok=True)
            recorded = None
            if os.path.isfile(marker_path):
                with open(marker_path, "r", encoding="utf-8") as f:
                    recorded = f.read().strip()
            if recorded is not None and recorded != wanted:
                print(
                    f"[INFO] TensorRT precision of {model_name} changed "
                    f"({recorded} -> {wanted}). Rebuilding its engine cache."
                )
                self._clean_tensorrt_cache(
                    onnx_path, {**trt_options, "trt_engine_cache_prefix": model_name}
                )
            if recorded != wanted:
                with open(marker_path, "w", encoding="utf-8") as f:
                    f.write(wanted)
        except OSError as e:
            print(f"[WARN] Could not check TensorRT precision for {model_name}: {e}")

    @staticmethod
    def _ensure_session_not_on_cpu(
        model_name: str, session: Any, requested_providers: list
    ) -> None:
        """
        ONNX Runtime silently falls back to the CPU provider when a GPU provider fails
        to initialise, which then shows up as a mysterious slowdown. When a GPU
        provider was requested but the session only runs on CPU, fail loudly here.
        """
        requested = [
            p[0] if isinstance(p, tuple) else p for p in requested_providers
        ]
        gpu_requested = [p for p in requested if p != "CPUExecutionProvider"]
        if not gpu_requested:
            return
        try:
            active = list(session.get_providers())
        except Exception:
            return
        if any(p in active for p in gpu_requested):
            return
        raise RuntimeError(
            f"Model '{model_name}' fell back to the CPU: none of the requested "
            f"providers {gpu_requested} could be initialised (active: {active}). "
            "Check the GPU driver / CUDA / TensorRT installation, or pick another "
            "execution provider in Settings."
        )

    def _clean_tensorrt_cache(
        self, onnx_path: str, trt_options: Dict[str, Any]
    ) -> None:
        """
        Cleans up potentially corrupted TensorRT cache files for a specific model.
        Safely handles both legacy (generic ORT naming) and explicit prefixed caches.

        Args:
            onnx_path (str): The local path to the ONNX model.
            trt_options (Dict[str, Any]): The TensorRT options dictionary.
        """
        cache_dir = trt_options.get("trt_engine_cache_path", "tensorrt-engines")
        base_onnx_name = os.path.splitext(os.path.basename(onnx_path))[0]

        # Extract the explicit prefix if available
        target_prefix = trt_options.get("trt_engine_cache_prefix")

        possible_prefixes: list[str] = []
        if target_prefix:
            possible_prefixes.append(target_prefix)
        possible_prefixes.append(base_onnx_name)
        possible_prefixes = list(dict.fromkeys(possible_prefixes))

        engine_file_paths_to_check: list[str] = []

        # 1. Read context files across all candidate prefixes to extract referenced engine paths
        for prefix in possible_prefixes:
            ctx_file_name = f"{prefix}_ctx.onnx"
            ctx_file_path = os.path.join(cache_dir, ctx_file_name)

            if os.path.exists(ctx_file_path) and os.path.isfile(ctx_file_path):
                try:
                    with open(ctx_file_path, "rb") as f:
                        content = f.read()

                    # Extract the engine name using the broader regex
                    match = re.search(rb"[A-Za-z0-9_.-]+\.engine", content)
                    if match:
                        engine_name = match.group(0).decode("utf-8")

                        # Failsafe: ORT pathing behavior varies.
                        engine_subdirectory_name = os.path.basename(cache_dir)
                        engine_file_paths_to_check.extend(
                            [
                                os.path.join(cache_dir, engine_name),
                                os.path.join(
                                    cache_dir, engine_subdirectory_name, engine_name
                                ),
                            ]
                        )
                except Exception as e:
                    print(
                        f"[WARN] Could not read context file {ctx_file_path} to find engine name: {e}"
                    )

            # 2. Delete context file safely
            if os.path.exists(ctx_file_path) and os.path.isfile(ctx_file_path):
                try:
                    os.remove(ctx_file_path)
                    print(f"[INFO] Deleted TensorRT context file: {ctx_file_path}")
                except Exception as e:
                    print(
                        f"[WARN] Failed to delete {ctx_file_path} (locked or missing): {e}"
                    )

        # 3. Delete referenced engine files
        for engine_path in set(engine_file_paths_to_check):
            if (
                engine_path
                and os.path.exists(engine_path)
                and os.path.isfile(engine_path)
            ):
                try:
                    os.remove(engine_path)
                    print(f"[INFO] Deleted TensorRT engine file: {engine_path}")
                except Exception as e:
                    print(f"[WARN] Failed to delete engine file {engine_path}: {e}")

        # 4. Clean up auxiliary / profile / timing cache files
        if os.path.exists(cache_dir) and os.path.isdir(cache_dir):
            try:
                for file_name in os.listdir(cache_dir):
                    # Catch model-specific files tracking all prefixes
                    is_model_specific = any(
                        file_name.startswith(p) for p in possible_prefixes
                    ) and (
                        file_name.endswith(".profile")
                        or file_name.endswith(".cache")
                        or file_name.endswith(".timing")
                    )

                    # Catch exact generic names (like a bare "timing.cache")
                    is_generic_timing = file_name == "timing.cache"

                    # Catch ORT's global architecture-based timing caches
                    is_ort_global_timing = file_name.startswith(
                        "TensorrtExecutionProvider_"
                    ) and (
                        file_name.endswith(".timing") or file_name.endswith(".profile")
                    )

                    if is_model_specific or is_generic_timing or is_ort_global_timing:
                        target_path = os.path.join(cache_dir, file_name)
                        if os.path.isfile(target_path):
                            try:
                                os.remove(target_path)
                                print(
                                    f"[INFO] Deleted TensorRT auxiliary file: {target_path}"
                                )
                            except Exception as e:
                                print(
                                    f"[WARN] Failed to delete auxiliary file {target_path}: {e}"
                                )
            except Exception as e:
                print(f"[WARN] Failed to clean auxiliary files in {cache_dir}: {e}")

    def load_model(
        self,
        model_name: str | tuple[str, ...] | list[str],
        session_options: Any = None,
    ) -> Any | None:
        if isinstance(model_name, (tuple, list, set, frozenset)):
            compound_sessions: Dict[str, Any] = {}
            all_successful: bool = True
            for sub_name in model_name:
                sub_session = self.load_model(sub_name, session_options=session_options)
                if sub_session is None:
                    all_successful = False
                compound_sessions[sub_name] = sub_session
            return compound_sessions if all_successful else None

        canonical_name: str = restorer_model_mapping.get(model_name, model_name)

        if canonical_name in compound_models_mapping:
            compound_sessions = {}
            all_successful = True
            for sub_model_name in compound_models_mapping[canonical_name]:
                sub_session = self.load_model(
                    sub_model_name, session_options=session_options
                )
                if sub_session is None:
                    all_successful = False
                    print(
                        f"[WARN] Sub-model '{sub_model_name}' of compound '{canonical_name}' failed to load."
                    )
                compound_sessions[sub_model_name] = sub_session

            if all_successful:
                self.purge_unused_restorers()

            return compound_sessions if all_successful else None

        is_loading_started = False
        try:
            with self.model_lock:
                if self.models.get(canonical_name):
                    return self.models[canonical_name]

                models_loading = getattr(self, "_models_loading", None)
                if models_loading is None:
                    models_loading = set()
                    self._models_loading = models_loading
                if canonical_name in models_loading:
                    print(
                        f"[INFO] Load already in progress for '{canonical_name}'; skipping re-entrant load request."
                    )
                    return self.models.get(canonical_name)
                models_loading.add(canonical_name)

                is_loading_started = True
                if getattr(self, "main_window", None):
                    self.main_window.model_loading_signal.emit()

                model_instance = None
                onnx_path = self.models_path.get(canonical_name)
                if not onnx_path:
                    models_loading.discard(canonical_name)
                    print(
                        f"[ERROR] Model path for '{canonical_name}' not found in models_data."
                    )
                    return None

                onnx_path = self._ensure_trt_ready_onnx(canonical_name, onnx_path)

                build_was_triggered = False

                model_trt_options = dict(self.trt_ep_options)

                # A cached engine built for the other precision would be reused as is
                # (the cache key does not include it): drop it so it is rebuilt.
                self._reconcile_trt_precision(
                    canonical_name,
                    onnx_path,
                    canonical_name in fp16_safe_models_list
                    or canonical_name in recast_fp16_models,
                    model_trt_options,
                )

                cache_state = self._check_tensorrt_cache_state(canonical_name, onnx_path)

                if cache_state == "LEGACY":
                    print(
                        f"[INFO] Legacy TRT cache detected for {canonical_name}. Bypassing explicit prefix."
                    )
                    model_trt_options.pop("trt_engine_cache_prefix", None)
                else:
                    model_trt_options["trt_engine_cache_prefix"] = canonical_name

                if (
                    canonical_name in fp16_safe_models_list
                    or canonical_name in recast_fp16_models
                ):
                    model_trt_options["trt_fp16_enable"] = True
                    print(f"[INFO] FP16 Acceleration ENABLED for {canonical_name}")
                else:
                    model_trt_options["trt_fp16_enable"] = False

                model_providers = []
                for p in self.providers:
                    if isinstance(p, tuple) and p[0] == "TensorrtExecutionProvider":
                        model_providers.append(
                            ("TensorrtExecutionProvider", model_trt_options)
                        )
                    elif p == "TensorrtExecutionProvider":
                        model_providers.append(
                            ("TensorrtExecutionProvider", model_trt_options)
                        )
                    else:
                        model_providers.append(p)

                if canonical_name in recast_model_names:
                    if RECAST_TRT_WORKSPACE_CAP_BYTES:
                        model_trt_options["trt_max_workspace_size"] = min(
                            int(model_trt_options.get("trt_max_workspace_size", 0))
                            or int(RECAST_TRT_WORKSPACE_CAP_BYTES),
                            int(RECAST_TRT_WORKSPACE_CAP_BYTES),
                        )
                    if RECAST_CUDA_ARENA_SAME_AS_REQUESTED:
                        model_providers = [
                            (
                                p[0],
                                {**p[1], "arena_extend_strategy": "kSameAsRequested"},
                            )
                            if isinstance(p, tuple)
                            and p[0] == "CUDAExecutionProvider"
                            and isinstance(p[1], dict)
                            else p
                            for p in model_providers
                        ]

                use_rtx = (
                    self.use_trt_rtx
                    and onnx_path.lower().endswith(".onnx")
                    and canonical_name not in trt_rtx_excluded_models
                )
                rtx_options: Dict[str, Any] = {}
                source_onnx_path = onnx_path
                if use_rtx:
                    onnx_path = self._prepare_rtx_model(canonical_name, onnx_path)
                    try:
                        total_vram = torch.cuda.get_device_properties(
                            self.gpu_id
                        ).total_memory
                    except Exception:
                        total_vram = 0
                    rtx_options = trt_rtx_support.build_options(
                        canonical_name, total_vram
                    )
                    if not self._ensure_rtx_cache(
                        canonical_name, onnx_path, rtx_options, model_providers
                    ):
                        print(
                            f"[WARN] TensorRT-RTX build failed for {canonical_name}; "
                            "running it on the CUDA provider instead."
                        )
                        use_rtx = False
                        onnx_path = source_onnx_path

                is_tensorrt_load = use_rtx or any(
                    (p[0] if isinstance(p, tuple) else p) == "TensorrtExecutionProvider"
                    for p in model_providers
                )

                if onnx_path.lower().endswith(".onnx"):
                    if is_tensorrt_load and not use_rtx:
                        cache_is_valid = cache_state is not None

                        if not cache_is_valid:
                            print(
                                f"[INFO] TensorRT load detected for {canonical_name}. Running isolated probe..."
                            )
                            build_was_triggered = True
                            max_retries = 3
                            build_job_id = self._make_build_job_id(
                                "probe", canonical_name
                            )
                            try:
                                # Popup is shown only now: a real engine build is
                                # about to run. The short delay keeps it from
                                # flashing if the "cache missing" check was a
                                # false alarm and the load is over in a moment.
                                self.trt_build_started.emit(
                                    build_job_id, canonical_name, max_retries, 1200
                                )
                                sess_options_dict = {"intra_op_num_threads": 1}
                                probe_successful = False
                                last_exit_code = None

                                for attempt in range(max_retries):
                                    print(
                                        f"[INFO] Probe attempt {attempt + 1} of {max_retries} for {canonical_name}..."
                                    )
                                    self.trt_build_attempt.emit(
                                        build_job_id, attempt + 1
                                    )
                                    exitcode = self._run_build_probe(
                                        onnx_path,
                                        list(model_providers),
                                        model_trt_options,
                                        sess_options_dict,
                                        canonical_name,
                                        timeout_seconds=900,
                                        job_id=build_job_id,
                                    )
                                    last_exit_code = exitcode

                                    if exitcode == 0:
                                        print(
                                            f"[INFO] Probe successful for {canonical_name}. Cache should be built."
                                        )
                                        probe_successful = True
                                        break
                                    else:
                                        print(
                                            f"[WARN] Probe attempt {attempt + 1} failed with exit code {exitcode}."
                                        )
                                        if attempt < max_retries - 1:
                                            self.trt_build_status.emit(
                                                build_job_id,
                                                f"Attempt {attempt + 1} failed (exit code {exitcode}), retrying...",
                                            )
                                        print(
                                            f"[INFO] Cleaning up potentially corrupted TensorRT cache for {canonical_name}..."
                                        )
                                        self._clean_tensorrt_cache(
                                            onnx_path, model_trt_options
                                        )
                                        if attempt < max_retries - 1:
                                            print("[INFO] Retrying in 2 seconds...")
                                            time.sleep(2.0)

                                if not probe_successful:
                                    raise RuntimeError(
                                        f"[ERROR] ONNX/TensorRT probe process failed after {max_retries} attempts. Last exit code: {last_exit_code}"
                                    )
                            except Exception:
                                print(
                                    f"[ERROR] Isolated probe failed for {canonical_name}."
                                )
                                print(
                                    "[ERROR] The model will not be loaded. This is likely a fatal TensorRT/CUDA error."
                                )
                                traceback.print_exc()
                                self.models[canonical_name] = None
                                models_loading.discard(canonical_name)
                                return None
                            finally:
                                # Close the popup on success, failure or timeout.
                                self.trt_build_finished.emit(build_job_id)

                try:
                    if self.models.get(canonical_name):
                        print(
                            f"[INFO] Skipped loading: {canonical_name} is already loaded in memory (post-probe check)."
                        )
                        return self.models.get(canonical_name)

                    if session_options is None:
                        session_options = onnxruntime.SessionOptions()

                    session_options.log_severity_level = 3

                    # CUDA-only sessions: allocate the model weights straight on the
                    # device instead of inside the arena, which rounds them up and
                    # leaves the extra VRAM unusable. (TensorRT sessions keep their
                    # weights in the engine, so they are left as they are.)
                    _first_gpu_provider = next(
                        (
                            name
                            for name in (
                                p[0] if isinstance(p, tuple) else p
                                for p in model_providers
                            )
                            if name != "CPUExecutionProvider"
                        ),
                        None,
                    )
                    if _first_gpu_provider == "CUDAExecutionProvider":
                        try:
                            session_options.add_session_config_entry(
                                "session.use_device_allocator_for_initializers", "1"
                            )
                        except Exception:
                            pass  # option not supported by this ONNX Runtime build

                    plain_session_cls = onnxruntime.InferenceSession
                    rtx_session_used = False

                    def session_cls(path, sess_options=None, providers=None):
                        """Create the session; TensorRT-RTX first, CUDA as fallback."""
                        nonlocal rtx_session_used
                        if use_rtx:
                            try:
                                inst = trt_rtx_support.create_session(
                                    path,
                                    sess_options,
                                    rtx_options,
                                    providers,
                                    self.gpu_id,
                                )
                                if trt_rtx_support.session_runs_on_cpu_only(inst):
                                    raise RuntimeError("session fell back to the CPU")
                                if not trt_rtx_support.smoke_test(inst):
                                    raise RuntimeError("smoke test failed")
                                rtx_session_used = True
                                return inst
                            except Exception as rtx_err:
                                print(
                                    f"[WARN] TensorRT-RTX session for {canonical_name} "
                                    f"failed ({rtx_err}); using the CUDA provider."
                                )
                                trt_rtx_support.clear_cache(canonical_name)
                                fresh = onnxruntime.SessionOptions()
                                fresh.log_severity_level = 3
                                return plain_session_cls(
                                    source_onnx_path,
                                    sess_options=fresh,
                                    providers=providers,
                                )
                        return plain_session_cls(
                            path, sess_options=sess_options, providers=providers
                        )

                    app = QtCore.QCoreApplication.instance()
                    on_gui_thread = (
                        app is not None
                        and QtCore.QThread.currentThread() == app.thread()
                    )
                    if is_tensorrt_load and on_gui_thread:
                        load_outcome: Dict[str, Any] = {}

                        def _load_session_worker() -> None:
                            try:
                                load_outcome["instance"] = session_cls(
                                    onnx_path,
                                    sess_options=session_options,
                                    providers=model_providers,
                                )
                            except BaseException as load_err:
                                load_outcome["error"] = load_err

                        load_thread = threading.Thread(
                            target=_load_session_worker, daemon=True
                        )
                        load_thread.start()
                        while load_thread.is_alive():
                            QtCore.QCoreApplication.processEvents()
                            time.sleep(0.05)
                        load_thread.join()
                        if "error" in load_outcome:
                            raise load_outcome["error"]
                        model_instance = load_outcome.get("instance")
                    else:
                        model_instance = session_cls(
                            onnx_path,
                            sess_options=session_options,
                            providers=model_providers,
                        )

                    if (
                        rtx_session_used
                        and grouped_launch.ENABLED
                        and canonical_name in grouped_launch.GROUPED_MODELS
                    ):
                        # Built and smoke tested above without a graph; reopen with one.
                        model_instance = None
                        model_instance = self._open_grouped_rtx_session(
                            canonical_name, onnx_path, rtx_options, model_providers
                        )

                    if not rtx_session_used:
                        self._ensure_session_not_on_cpu(
                            canonical_name, model_instance, model_providers
                        )

                    if build_was_triggered:
                        if torch.cuda.is_available():
                            torch.cuda.current_stream().synchronize()

                        if (
                            self._check_tensorrt_cache_state(canonical_name, onnx_path)
                            is None
                        ):
                            print(
                                f"[INFO] Model {canonical_name} requires a lazy build (engine not found after probe)."
                            )
                            self.models_pending_build.add(canonical_name)

                    self.models[canonical_name] = model_instance
                    print(
                        f"[INFO] Loading model: {canonical_name} with provider: {self.provider_name}"
                    )
                    if canonical_name == "Inswapper128":
                        graph = onnx.load(self.models_path[canonical_name]).graph
                        emap_initializer = None
                        for initializer in graph.initializer:
                            if initializer.name == "emap":
                                emap_initializer = initializer
                                break

                        if emap_initializer:
                            self.emap = onnx.numpy_helper.to_array(emap_initializer)
                        else:
                            self.emap = onnx.numpy_helper.to_array(graph.initializer[-1])
                        del graph
                        gc.collect()

                    if canonical_name in restorer_model_mapping.values():
                        self.purge_unused_restorers()

                    return model_instance

                except Exception:
                    print(
                        f"[ERROR] Failed to load model {canonical_name} (even after probe)."
                    )
                    traceback.print_exc()
                    if model_instance is not None:
                        del model_instance
                        gc.collect()
                    self.models[canonical_name] = None
                    return None

                finally:
                    models_loading.discard(canonical_name)
        finally:
            if is_loading_started and getattr(self, "main_window", None):
                self.main_window.model_loaded_signal.emit()

    def check_and_clear_pending_build(self, model_name: str) -> bool:
        """
        Checks if a model is pending its first-run lazy build.
        If it is, it clears the flag and returns True.
        """
        with self.model_lock:
            if model_name in self.models_pending_build:
                print(
                    f"[INFO] Model '{model_name}' is triggering its first-run lazy build."
                )
                # MP-08: use discard for atomic, safe removal (no KeyError)
                self.models_pending_build.discard(model_name)
                return True
        return False

    def delete_models(self):
        """Unloads all ONNX models."""
        model_names_to_unload = list(self.models.keys())
        for model_name in model_names_to_unload:
            self.unload_model(model_name)
        self.clip_session = []

    def unload_model(
        self,
        model_name_to_unload: str | tuple[str, ...] | list[str],
        force_immediate: bool = False,
    ) -> None:
        """
        Unloads a single ONNX model, collection of models, or compound pipeline from memory.
        Canonicalizes UI display names and decomposes compound multi-model architectures.
        """
        # Defensive recursion: unpack sequence collections
        if isinstance(model_name_to_unload, (tuple, list, set, frozenset)):
            for sub_name in model_name_to_unload:
                self.unload_model(sub_name, force_immediate=force_immediate)
            return

        if not self.force_unload_in_progress:
            if self.main_window.control.get("KeepModelsAliveToggle", False):
                return  # Skip unloading

        canonical_name: str = restorer_model_mapping.get(
            model_name_to_unload, model_name_to_unload
        )

        # Decompose compound pipelines into atomic sub-models
        if canonical_name in compound_models_mapping:
            if not force_immediate and not self.force_unload_in_progress:
                vp = getattr(self.main_window, "video_processor", None)
                if vp and getattr(vp, "processing", False):
                    target_frame = getattr(vp, "current_frame_number", 0) + 1
                    with self.model_lock:
                        self.deferred_unloads[canonical_name] = {
                            "type": "onnx",
                            "target_frame": target_frame,
                        }
                    print(
                        f"[INFO] Smart Unload: Deferring compound '{canonical_name}' unload after frame {target_frame}"
                    )
                    return

            for sub_name in compound_models_mapping[canonical_name]:
                self.unload_model(sub_name, force_immediate=force_immediate)
            return

        # Smart Unload: Intercept if video is playing
        if not force_immediate and not self.force_unload_in_progress:
            vp = getattr(self.main_window, "video_processor", None)
            if vp and getattr(vp, "processing", False):
                target_frame = getattr(vp, "current_frame_number", 0) + 1
                with self.model_lock:
                    self.deferred_unloads[canonical_name] = {
                        "type": "onnx",
                        "target_frame": target_frame,
                    }
                print(
                    f"[INFO] Smart Unload: Deferring ONNX '{canonical_name}' unload after frame {target_frame}"
                )
                return

        with self.model_lock:
            unloaded: bool = False

            if canonical_name and canonical_name in self.models:
                model_instance = self.models[canonical_name]

                if model_instance is not None:
                    print(f"[INFO] Unloading ONNX model: {canonical_name}")
                    # Diagnostics: a weak reference tells us whether the session is
                    # really destroyed (and its VRAM freed) after the unload below.
                    try:
                        import weakref

                        _session_ref = weakref.ref(model_instance)
                    except TypeError:
                        _session_ref = None
                    # MP-06: set dict entry to None first, then del the instance
                    self.models[canonical_name] = None
                    # Explicitly delete the object to trigger its __del__ method
                    del model_instance
                    unloaded = True
                    self._pending_unload_check = (canonical_name, _session_ref)
                else:
                    self.models[canonical_name] = None

            if unloaded:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self._report_if_session_still_alive()

    def _report_if_session_still_alive(self) -> None:
        """Logs who still references a session that was just unloaded (if any)."""
        pending = getattr(self, "_pending_unload_check", None)
        self._pending_unload_check = None
        if not pending:
            return
        name, ref = pending
        if ref is None:
            return
        obj = ref()
        if obj is None:
            print(f"[INFO] Unload check: '{name}' session was released.")
            return
        try:
            holders = []
            for r in gc.get_referrers(obj):
                if r is obj or type(r).__name__ == "frame":
                    continue
                desc = type(r).__name__
                if isinstance(r, dict):
                    keys = [str(k) for k in list(r.keys())[:6]]
                    desc += f" keys={keys}"
                holders.append(desc)
            print(
                f"[WARN] Unload check: '{name}' session is STILL ALIVE after unload; "
                f"held by: {holders or 'unknown (native/thread-local reference)'}"
            )
        finally:
            del obj

    def purge_unused_restorers(self) -> None:
        """
        Scans all loaded face restorer models against current UI state and unloads any that
        are not actively selected in Slot 1 or Slot 2 across any face or global configuration.
        """
        all_restorers = set(restorer_model_mapping.values())
        with self.model_lock:
            for canonical_name in all_restorers:
                if not isinstance(canonical_name, str):
                    continue

                if canonical_name in compound_models_mapping:
                    is_loaded = any(
                        self.models.get(sub) is not None
                        for sub in compound_models_mapping[canonical_name]
                    )
                else:
                    is_loaded = self.models.get(canonical_name) is not None

                if is_loaded and not self.is_model_active_in_ui(canonical_name):
                    print(
                        f"[INFO] Restorer '{canonical_name}' is no longer active in UI. Purging from VRAM."
                    )
                    self.unload_model(canonical_name, force_immediate=True)

    def is_model_active_in_ui(
        self, model_name: str | tuple[str, ...] | list[str]
    ) -> bool:
        """
        Live Verification JIT: Checks UI state dynamically before a deferred unload or purge.
        Accurately inspects default_parameters, per-face parameters, and control dicts.
        """
        from app.ui.widgets.models_toggle_data import MODELS_TOGGLE_MAP

        # Defensive recursion: if a collection of model names is passed, check if any is active
        if isinstance(model_name, (tuple, list, set, frozenset)):
            return any(self.is_model_active_in_ui(m) for m in model_name)

        default_params: Dict[str, Any] = {}
        if hasattr(self.main_window, "default_parameters"):
            dp = getattr(self.main_window, "default_parameters")
            if hasattr(dp, "data") and isinstance(dp.data, dict):
                default_params = dict(dp.data)
            elif isinstance(dp, dict):
                default_params = dict(dp)

        try:
            params = dict(getattr(self.main_window, "parameters", {}))
            ctrl = dict(getattr(self.main_window, "control", {}))
        except Exception:
            params = getattr(self.main_window, "parameters", {})
            ctrl = getattr(self.main_window, "control", {})

        live_global: Dict[str, Any] = {
            **default_params,
            **(ctrl if isinstance(ctrl, dict) else {}),
            **(params if isinstance(params, dict) else {}),
        }

        def _is_truthy(val: Any) -> bool:
            if isinstance(val, str):
                return val.lower() in ("true", "1", "yes", "on")
            return bool(val)

        # 1. SPECIAL CASE: FACE RESTORERS (Canonical & Compound Resolution)
        expected_combo: Optional[str] = None

        if model_name in compound_models_mapping:
            expected_combo = model_name
        else:
            for compound_parent, sub_models in compound_models_mapping.items():
                if model_name in sub_models:
                    expected_combo = compound_parent
                    break

        if expected_combo is None:
            for ui_combo, canonical in restorer_model_mapping.items():
                if canonical == model_name or ui_combo == model_name:
                    expected_combo = ui_combo
                    break

        if expected_combo is not None:

            def is_restorer_requested(p: Any) -> bool:
                if not hasattr(p, "get"):
                    return False

                if (
                    _is_truthy(p.get("FaceDetailerEnableToggle", False))
                    and p.get("FaceDetailerRestorerTypeSelection", "GFPGAN-1024")
                    == expected_combo
                ):
                    return True

                # Slot 1 Verification: Toggle enabled AND combo selection matches
                if (
                    _is_truthy(p.get("FaceRestorerEnableToggle", False))
                    and p.get("FaceRestorerTypeSelection") == expected_combo
                ):
                    return True

                # Slot 2 Verification: Toggle enabled AND combo selection matches
                if (
                    _is_truthy(p.get("FaceRestorerEnable2Toggle", False))
                    and p.get("FaceRestorerType2Selection") == expected_combo
                ):
                    return True

                return False

            if is_restorer_requested(live_global):
                return True
            if is_restorer_requested(default_params):
                return True
            if is_restorer_requested(ctrl):
                return True

            # Exhaustive verification for each active face in memory
            if hasattr(params, "values"):
                for face_params in params.values():
                    if isinstance(face_params, dict):
                        if is_restorer_requested(face_params):
                            return True
                    elif hasattr(face_params, "data") and isinstance(
                        face_params.data, dict
                    ):
                        if is_restorer_requested(face_params.data):
                            return True

            return False  # No face requested this restorer, we can safely unload it

        # 2. GENERAL CASE: MODELS TOGGLE MAP
        toggles = MODELS_TOGGLE_MAP.get(model_name)
        if not toggles:
            return True  # Core models without UI toggles are always assumed needed

        # Toggles the frame pipeline only honours while the master "Edit Faces"
        # button is on (see edit_enabled in frame_worker_pipeline). With the
        # button off they must not keep their models in VRAM.
        edit_button_on = True
        swap_button_on = True
        try:
            _btn = getattr(self.main_window, "editFacesButton", None)
            if _btn is not None:
                edit_button_on = bool(_btn.isChecked())
            _sbtn = getattr(self.main_window, "swapfacesButton", None)
            if _sbtn is not None:
                swap_button_on = bool(_sbtn.isChecked())
        except Exception:
            edit_button_on = swap_button_on = True
        pipeline_on = edit_button_on or swap_button_on

        def _toggle_counts(source: Any, toggle: Any) -> bool:
            """True when the toggle is on in ``source`` AND its optional selection
            gate (e.g. Expression Mode == Recast) matches in the same dict."""
            if toggle.key in _EDIT_BUTTON_GATED_TOGGLES and not edit_button_on:
                return False
            if toggle.key in _PIPELINE_GATED_TOGGLES and not pipeline_on:
                return False
            if not hasattr(source, "get") or not _is_truthy(
                source.get(toggle.key, False)
            ):
                return False
            requires_toggle = getattr(toggle, "requires_toggle", None)
            if requires_toggle is not None:
                if not _is_truthy(source.get(requires_toggle, False)):
                    return False
            sel_key = getattr(toggle, "selection_key", None)
            if sel_key is None:
                return True
            current = source.get(sel_key, None)
            if current is None:
                current = default_params.get(sel_key, None)
            current = "" if current is None else str(current).strip()
            equals = getattr(toggle, "selection_equals", None)
            not_equals = getattr(toggle, "selection_not_equals", None)
            if equals is not None and current != equals:
                return False
            if not_equals is not None and current == not_equals:
                return False
            return True

        for toggle in toggles:
            if _toggle_counts(ctrl, toggle):
                return True
            if _toggle_counts(params, toggle):
                return True
            if _toggle_counts(default_params, toggle):
                return True

            if hasattr(params, "values"):
                for face_params in params.values():
                    if _toggle_counts(face_params, toggle):
                        return True

        return False

    def check_deferred_unloads(self, current_displayed_frame: int):
        """
        Checks if any pending model unloads have reached their failsafe trigger.
        Includes a Just-In-Time (JIT) UI state verification.
        """
        if not self.deferred_unloads:
            return

        with self.model_lock:
            to_unload = []
            for model_name, data in self.deferred_unloads.items():
                if current_displayed_frame >= data["target_frame"]:
                    to_unload.append((model_name, data["type"]))

            for model_name, m_type in to_unload:
                # Remove from pending list regardless
                del self.deferred_unloads[model_name]

                # --- JIT LIVE CHECK ---
                if self.is_model_active_in_ui(model_name):
                    print(
                        f"[INFO] Smart Unload JIT: Option re-enabled for '{model_name}'. Cancelling unload."
                    )
                    continue  # Safe! We skip the unload.

                print(
                    f"[INFO] Smart Unload: Trigger reached. Actually releasing '{model_name}'."
                )
                if m_type == "onnx":
                    self.unload_model(model_name, force_immediate=True)
                elif m_type == "kv":
                    self.face_denoiser.unload_kv_extractor(force_immediate=True)

    def execute_all_deferred_unloads(self):
        """
        Forces the immediate unload of all deferred models.
        Ideal for the 'Stop' function (Smart Stop).
        Includes JIT verification to keep re-enabled models.
        """
        with self.model_lock:
            if not self.deferred_unloads:
                return

            print("[INFO] Smart Stop: Executing pending UI unloads...")
            for model_name, data in list(self.deferred_unloads.items()):
                del self.deferred_unloads[model_name]

                # --- LIVE UI VERIFICATION (JIT) ---
                if self.is_model_active_in_ui(model_name):
                    print(
                        f"[INFO] Smart Stop JIT: Option is active for '{model_name}'. Keeping model in VRAM."
                    )
                    continue  # We skip the unload, leaving the model ready for the next run!

                print(f"[INFO] Smart Stop: Releasing '{model_name}'.")
                if data["type"] == "onnx":
                    self.unload_model(model_name, force_immediate=True)
                elif data["type"] == "kv":
                    self.face_denoiser.unload_kv_extractor(force_immediate=True)

    def set_number_of_threads(self, value):
        """Sets the ONNX thread count. TRT engine reloading is no longer needed here."""
        self.nThreads = value

    def get_gpu_memory(self):
        """
        Returns GPU memory usage as ``(used_MB, total_MB)``.

        Reads the driver's numbers in-process (``cudaMemGetInfo``: the same system-wide
        free/total memory nvidia-smi reports, without starting a process on every
        poll). Falls back to nvidia-smi, then to ``torch.cuda`` device properties.
        Returns ``(0, 0)`` when no GPU is detected.
        """
        if torch.cuda.is_available():
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(self.gpu_id)
                total_mb = int(total_bytes // (1024 * 1024))
                free_mb = int(free_bytes // (1024 * 1024))
                if total_mb > 0:
                    return total_mb - free_mb, total_mb
            except Exception:
                pass  # fall through to nvidia-smi
        # MP-13: use a single nvidia-smi call for both total and free memory
        try:
            command = f"nvidia-smi --id={self.gpu_id} --query-gpu=memory.total,memory.free --format=csv,noheader,nounits"
            output = sp.check_output(command.split()).decode("ascii").strip()
            # Output format: "total, free" (one line per GPU)
            first_line = output.split("\n")[0]
            parts = first_line.split(",")
            memory_total_val = int(parts[0].strip())
            memory_free_val = int(parts[1].strip())
            memory_used = memory_total_val - memory_free_val
            return memory_used, memory_total_val
        except Exception:
            # Fallback to torch.cuda if nvidia-smi is unavailable
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(self.gpu_id)
                memory_total_val = props.total_memory // (1024 * 1024)
                memory_free_val = (
                    props.total_memory - torch.cuda.memory_reserved(self.gpu_id)
                ) // (1024 * 1024)
                memory_used = memory_total_val - memory_free_val
                return memory_used, memory_total_val
            return 0, 0

    def _default_providers(self) -> list:
        """ONNX Runtime provider list matching this machine's best provider."""
        match platform_support.default_execution_provider():
            case "TensorRT" | "TensorRT-Engine":
                return [
                    ("TensorrtExecutionProvider", self.trt_ep_options),
                    ("CUDAExecutionProvider", {"device_id": self.gpu_id}),
                    ("CPUExecutionProvider"),
                ]
            # TensorRT-RTX is attached per session (see use_trt_rtx); CUDA/CPU
            # take the nodes it cannot.
            case "TensorRT-RTX" | "CUDA":
                return [
                    ("CUDAExecutionProvider", {"device_id": self.gpu_id}),
                    ("CPUExecutionProvider"),
                ]
            case "CoreML":
                return [
                    ("CoreMLExecutionProvider", self.coreml_ep_options),
                    ("CPUExecutionProvider"),
                ]
            case _:
                return ["CPUExecutionProvider"]

    def update_provider_configuration(self, provider_name: str) -> str:
        """
        Updates the internal device and provider lists.
        Called exclusively by the FunctionWorker after it safely unloads active models.
        """
        self.use_trt_rtx = False
        match provider_name:
            case "TensorRT-RTX":
                reason = trt_rtx_support.unavailable_reason(self.gpu_id)
                if reason:
                    raise RuntimeError(f"TensorRT-RTX is not available: {reason}.")
                trt_rtx_support.ensure_registered()
                # CUDA/CPU take the nodes TensorRT-RTX cannot (and the DFM / helper
                # sessions that create their own session from self.providers).
                providers = [
                    ("CUDAExecutionProvider", {"device_id": self.gpu_id}),
                    ("CPUExecutionProvider"),
                ]
                self.device = f"cuda:{self.gpu_id}"
                self.device_type = "cuda"
                self.use_trt_rtx = True

            case "TensorRT" | "TensorRT-Engine":
                if not TENSORRT_AVAILABLE or trt is None:
                    raise RuntimeError("TensorRT is not installed.")
                providers = [
                    ("TensorrtExecutionProvider", self.trt_ep_options),
                    ("CUDAExecutionProvider", {"device_id": self.gpu_id}),
                    ("CPUExecutionProvider"),
                ]
                self.device = f"cuda:{self.gpu_id}"
                self.device_type = "cuda"
                if (
                    version.parse(trt.__version__) < version.parse("10.2.0")
                    and provider_name == "TensorRT-Engine"
                ):
                    print(
                        "[WARN] TensorRT-Engine provider cannot be used when TensorRT version is lower than 10.2.0."
                    )
                    provider_name = "TensorRT"

            case "CPU":
                providers = ["CPUExecutionProvider"]
                self.device = "cpu"
                self.device_type = "cpu"

            case "CoreML":
                if not platform_support.has_coreml():
                    raise RuntimeError(
                        "CoreML execution provider is not available in this "
                        "onnxruntime build."
                    )
                providers = [
                    ("CoreMLExecutionProvider", self.coreml_ep_options),
                    ("CPUExecutionProvider"),
                ]
                self.device, self.device_type = (
                    platform_support.torch_device_for_provider("CoreML", self.gpu_id)
                )

            case "CUDA":
                # A workspace saved on an NVIDIA machine can carry "CUDA" here.
                # Without this check the device would be set to cuda:N on a host
                # that has no CUDA, and the failure would surface later as an
                # opaque crash on the first tensor allocation.
                if not platform_support.has_cuda():
                    raise RuntimeError(
                        "CUDA execution provider requested but no CUDA device is "
                        "available on this machine."
                    )
                providers = [
                    ("CUDAExecutionProvider", {"device_id": self.gpu_id}),
                    ("CPUExecutionProvider"),
                ]
                self.device = f"cuda:{self.gpu_id}"
                self.device_type = "cuda"

            case _:
                raise ValueError(f"Unknown provider: {provider_name}")

        self.providers = providers
        self.provider_name = provider_name
        return self.provider_name