import traceback
import threading
import queue
import copy
import contextlib
import time
import gc
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, cast

import torch
from skimage import transform as trans

from torchvision.transforms import v2
import torchvision

import numpy as np

from app.processors.utils import faceutil
from app.processors.utils import grouped_launch
from app.processors.utils import platform_support
from app.processors.utils import gpu_profile as _gp
from app.processors.utils.iso_noise_estimator import estimate_iso_noise

from app.helpers.miscellaneous import (
    compute_auto_kps_offsets,
    find_best_target_match,
    get_scaling_transforms,
)
from app.processors.workers.frame_worker_vr import VRProcessor
from app.processors.workers.frame_worker_standard import StandardProcessor
from app.processors.workers.frame_worker_pipeline import PipelineProcessor
from app.helpers.typing_helper import ParametersTypes

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow

torchvision.disable_beta_transforms_warning()


class FrameWorker(threading.Thread):
    """
    Worker thread responsible for processing a single video frame or image.
    Can operate in two modes:
    1. Pool Worker: Persistently runs, fetching tasks from a queue.
    2. Single Frame Worker: Runs once for a specific frame (e.g., UI preview).

    Handles the entire pipeline: Detection -> Swapping -> Enhancement -> Post-processing.
    """

    # Q-IMP-01: interpolation mode constants for face alignment
    _BICUBIC_INTERP: str = "bicubic"
    _BILINEAR_INTERP: str = "bilinear"

    # Q-QUAL-01: EMA alpha for keypoint smoothing
    _KPS_EMA_ALPHA: float = 0.35

    # Q-IMP-04: minimum face bounding-box side length (pixels) to process
    _MIN_FACE_PIXELS: int = 20
    preview_generation: int

    def __init__(
        self,
        main_window: "MainWindow",
        # Pool worker args (frame_queue is a task queue)
        frame_queue: queue.Queue | None = None,
        worker_id: int = -1,
        worker_stream: torch.cuda.Stream | None = None,
        # Single-frame worker args
        frame: np.ndarray | None = None,
        frame_number: int = -1,
        is_single_frame: bool = False,
    ) -> None:
        """
        Initialises a FrameWorker thread.

        The worker operates in one of two modes:
          - **Pool mode** (frame_queue is not None, worker_id >= 0): runs continuously,
            pulling (frame_number, frame, params, control) tasks from the shared queue.
          - **Single-frame mode** (frame_queue is None): processes one frame supplied at
            construction time and then exits.

        Args:
            main_window:    Application MainWindow — provides access to models, parameters,
                            target faces, and control settings.
            frame_queue:    Shared task queue for pool-mode workers; ``None`` in single-frame mode.
            worker_id:      Integer identifier used to name the thread; ``-1`` in single-frame mode.
            worker_stream:  Explicitly injected CUDA stream for VRAM pooling and task scheduling.
            frame:          Pre-read frame (RGB ndarray) for single-frame mode; ``None`` in pool mode.
            frame_number:   Frame index corresponding to *frame*; ``-1`` in pool mode.
            is_single_frame: ``True`` when this is a one-shot single-frame worker.
        """
        super().__init__()
        # This event will be used to signal the thread to stop
        self.stop_event = threading.Event()

        # Instantiate the decoupled VR Processor
        self.vr_processor = VRProcessor(self)

        # Instantiate the decoupled Standard Processor
        self.standard_processor = StandardProcessor(self)

        # Instantiate the decoupled Pipeline Processor (Swap_Core)
        self.pipeline_processor = PipelineProcessor(self)

        # Scaling transforms (initialized in set_scaling_transforms)
        self.t512: v2.Resize | None = None
        self.t384: v2.Resize | None = None
        self.t256: v2.Resize | None = None
        self.t128: v2.Resize | None = None
        self.interpolation_get_cropped_face_kps: v2.InterpolationMode | None = None
        self.interpolation_original_face_128_384: v2.InterpolationMode | None = None
        self.interpolation_original_face_512: v2.InterpolationMode | None = None
        self.interpolation_Untransform: v2.InterpolationMode | None = None
        self.interpolation_scaleback: v2.InterpolationMode | None = None
        self.t256_face: v2.Resize | None = None
        self.interpolation_expression_faceeditor_back: v2.InterpolationMode | None = (
            None
        )
        self.interpolation_block_shift: v2.InterpolationMode | None = None

        # FW-PERF-5: promote frequently-used inline Resize objects to instance
        # attributes so they are not reconstructed on every swap_core call
        self.t512_mask: v2.Resize | None = None
        self.t128_mask: v2.Resize | None = None
        self.t256_near: v2.Resize | None = None

        # FW-MEM-02: resize-object cache — bounded LRU to avoid accumulating
        # v2.Resize instances for every unique (H, W, interp) combination seen
        # across variable-resolution inputs.
        self._resize_cache: OrderedDict[tuple, v2.Resize] = OrderedDict()
        self._RESIZE_CACHE_MAX: int = 16

        # --- Architecture References ---
        self.main_window = main_window
        self.models_processor = main_window.models_processor
        self.video_processor = main_window.video_processor
        self.function_worker = main_window.function_worker

        # Mode-specific args
        self.frame_queue = frame_queue  # This is now the TASK queue
        self.worker_id = worker_id

        # Single-frame data
        self.frame = frame  # Will be None in pool mode until a task is dequeued
        self.frame_number = (
            frame_number  # Will be -1 in pool mode until a task is dequeued
        )
        self.is_single_frame = is_single_frame
        self.preview_generation = 0

        # Determine mode & Thread Name
        self.is_pool_worker = (frame_queue is not None) and (worker_id != -1)

        if self.is_pool_worker:
            self.name = f"FrameWorker-Pool-{worker_id}"
        else:
            self.name = f"FrameWorker-Single-{frame_number}"

        self.parameters: dict[
            str, ParametersTypes
        ] = {}  # Will be populated from main_window.parameters or task

        self.last_processed_frame_number: int = -1
        self.last_detected_faces: list[dict[str, Any]] = []

        self.is_view_face_compare: bool = False
        self.is_view_face_mask: bool = False
        self.lock = threading.Lock()
        self._tracker_lock = threading.Lock()  # BT-06: guard self.tracker access

        # FW-ROBUST-05: initialize feeder state dict so worker-thread reads never see NameError
        self.local_control_state_from_feeder: dict[str, Any] = {}

        # Dirty-check cache for set_scaling_transforms (FW-PERF-07)
        self._last_scaling_control: dict[str, Any] | None = None

        # Q-QUAL-01: EMA-smoothed keypoints to reduce detection-interval flicker
        self._smoothed_kps: dict[int, np.ndarray] = {}

        # Precalculater bboxes and kps from the video_processor in chronological order
        self.precomputed_bboxes: list[np.ndarray] | None = None
        self.precomputed_kpss_5: list[np.ndarray] | None = None
        self.precomputed_kpss: list[np.ndarray] | None = None
        self.precomputed_kpss_203: list[np.ndarray] | None = None

        # --- ISOLATED CUDA STREAM (VRAM OPTIMIZED) ---
        # The WorkerPoolManager now explicitly passes the shared stream
        self.worker_stream = worker_stream

        if (
            torch.cuda.is_available()
            and self.is_pool_worker
            and self.worker_stream is None
        ):
            # Failsafe fallback just in case the orchestrator failed to pass one
            self.worker_stream = torch.cuda.Stream()

    def set_scaling_transforms(self, control_params: dict[str, Any]) -> None:
        """Initializes the torchvision transforms based on user interpolation settings."""
        (
            self.t512,
            self.t384,
            self.t256,
            self.t128,
            self.interpolation_get_cropped_face_kps,
            self.interpolation_original_face_128_384,
            self.interpolation_original_face_512,
            self.interpolation_Untransform,
            self.interpolation_scaleback,
            self.t256_face,
            self.interpolation_expression_faceeditor_back,
            self.interpolation_block_shift,
        ) = get_scaling_transforms(control_params)

        # Pass relevant transforms to FrameEdits helper via the thread-safe facade
        self.function_worker.set_frame_edits_transforms(
            self.t256_face, self.interpolation_expression_faceeditor_back
        )

        # FW-PERF-5: initialize promoted inline transforms once here
        # Removed antialias=True from mask transforms to prevent ringing artifacts
        # and sub-pixel haloing when multiplied against the swapped face.
        self.t512_mask = v2.Resize(
            (512, 512), interpolation=v2.InterpolationMode.BILINEAR, antialias=False
        )
        self.t128_mask = v2.Resize(
            (128, 128), interpolation=v2.InterpolationMode.BILINEAR, antialias=False
        )
        self.t256_near = v2.Resize(
            (256, 256), interpolation=v2.InterpolationMode.NEAREST, antialias=False
        )

    def swap_core(self, *args, **kwargs):
        """Delegates heavy rendering inference to the PipelineProcessor."""
        return self.pipeline_processor.swap_core(*args, **kwargs)

    def _apply_auto_mouth(self, *args, **kwargs):
        """Delegates mouth occlusion analysis to the PipelineProcessor."""
        return self.pipeline_processor._apply_auto_mouth(*args, **kwargs)

    def get_border_mask(self, *args, **kwargs):
        """Delegates border mask generation to the PipelineProcessor."""
        return self.pipeline_processor.get_border_mask(*args, **kwargs)

    def run(self) -> None:
        """
        Main thread execution loop.
        - In Pool Mode: Loops, gets tasks from self.frame_queue, calls process_and_emit_task().
        - In Single-Frame Mode: Calls process_and_emit_task() just once.
        """
        if grouped_launch.ENABLED:
            grouped_launch.ignore_recordings()
        if self.is_pool_worker:
            # --- Pool Worker Mode ---

            # FW-MYPY-FIX: Assert the queue exists for static typing and runtime safety.
            # If the worker is a pool worker, the orchestrator MUST provide a queue.
            assert self.frame_queue is not None, (
                "Pool worker initialized without a frame_queue."
            )

            # VRAM check throttling state
            vram_check_counter: int = 0
            was_vram_throttled: bool = False

            while not self.stop_event.is_set():
                task = None  # Ensure task is defined for 'finally'
                # True once get() returned an item (a task OR the poison pill): every
                # item taken from the queue must be matched by exactly one task_done().
                got_item = False
                try:
                    # Block until a task is available or a poison pill is received
                    # Use a timeout to periodically check the stop_event
                    task = self.frame_queue.get(timeout=1.0)
                    got_item = True

                    if task is None:
                        # Poison pill received: Exit the loop
                        print(f"[INFO] {self.name} received poison pill. Exiting.")
                        break  # 'finally' will call task_done()

                    if self.stop_event.is_set():
                        # Stopped while waiting, discard task
                        break  # 'finally' will call task_done()

                    # Unpack the task which includes frame, specific parameters AND precomputed detections
                    (
                        self.frame_number,
                        self.frame,
                        local_params_from_feeder,
                        local_control_from_feeder,
                        self.precomputed_bboxes,
                        self.precomputed_kpss_5,
                        self.precomputed_kpss,
                        self.precomputed_kpss_203,
                    ) = task

                    # Store them locally in the worker
                    self.parameters = local_params_from_feeder
                    self.local_control_state_from_feeder = local_control_from_feeder

                    # --- Prevent Unified Memory Thrashing (VRAM Paging) ---
                    # Throttled VRAM Probe: Query driver every 8th frame or if recently throttled
                    vram_check_counter += 1
                    should_check_vram: bool = (
                        vram_check_counter % 8 == 0
                    ) or was_vram_throttled

                    if (
                        should_check_vram
                        and torch.cuda.is_available()
                        and torch.cuda.is_initialized()
                    ):
                        device_id = torch.cuda.current_device()
                        free_vram_os, total_vram = torch.cuda.mem_get_info(device_id)

                        # CACHING ALLOCATOR TRAP: OS reports VRAM as "used" even if PyTorch is just
                        # caching it for reuse. We MUST add PyTorch's cached memory back to the true free count.
                        pytorch_cached_free = torch.cuda.memory_reserved(
                            device_id
                        ) - torch.cuda.memory_allocated(device_id)
                        actual_free_vram = free_vram_os + pytorch_cached_free

                        # Dynamic operational headroom: 3% of total VRAM or at least 384 MB
                        min_required_vram: int = max(int(total_vram * 0.03), 402653184)

                        if actual_free_vram < min_required_vram:
                            was_vram_throttled = True

                            # Active reclamation: force GC sweep and return PyTorch cache blocks to driver
                            gc.collect()
                            torch.cuda.empty_cache()
                            # ...and the unused ORT arena memory, on the next run of each session
                            self.function_worker.request_ort_arena_shrink()

                            # Re-sample actual free VRAM post-purge
                            free_vram_os, _ = torch.cuda.mem_get_info(device_id)
                            pytorch_cached_free = torch.cuda.memory_reserved(
                                device_id
                            ) - torch.cuda.memory_allocated(device_id)
                            actual_free_vram = free_vram_os + pytorch_cached_free

                            # Bounded retry backoff (maximum 5 attempts, ~250ms total ceiling)
                            max_retries: int = 5
                            retry_count: int = 0
                            backoff_delay: float = 0.02

                            while (
                                actual_free_vram < min_required_vram
                                and retry_count < max_retries
                            ):
                                if self.stop_event.is_set():
                                    break
                                time.sleep(backoff_delay)
                                retry_count += 1
                                backoff_delay = min(0.08, backoff_delay * 1.5)

                                free_vram_os, _ = torch.cuda.mem_get_info(device_id)
                                pytorch_cached_free = torch.cuda.memory_reserved(
                                    device_id
                                ) - torch.cuda.memory_allocated(device_id)
                                actual_free_vram = free_vram_os + pytorch_cached_free

                            if actual_free_vram < min_required_vram:
                                print(
                                    f"[WARN] {self.name}: Free VRAM low after active purge "
                                    f"({actual_free_vram / (1024**2):.1f} MB free, "
                                    f"threshold: {min_required_vram / (1024**2):.1f} MB). "
                                    f"Proceeding without blocking pipeline."
                                )
                        else:
                            was_vram_throttled = False

                    if not self.stop_event.is_set():
                        # Process the frame
                        self.process_and_emit_task()

                except queue.Empty:
                    # Timeout occurred, just loop again to check stop_event
                    continue
                except Exception as e:
                    # An error happened *during* processing
                    print(
                        f"[ERROR] Error in {self.name} (frame {self.frame_number}): {e}"
                    )
                    traceback.print_exc()
                    if self._is_gpu_out_of_memory(e):
                        self._recover_from_gpu_oom()

                finally:
                    if got_item and self.frame_queue is not None:
                        try:
                            self.frame_queue.task_done()
                        except ValueError:
                            pass
                    task = None
                    local_params_from_feeder = None
                    local_control_from_feeder = None
                    self.frame = None
                    self.precomputed_bboxes = None
                    self.precomputed_kpss_5 = None
                    self.precomputed_kpss = None
                    self.precomputed_kpss_203 = None
                    self.parameters = {}
                    self.local_control_state_from_feeder = {}

            # --- Break Circular References & Clear Caches ---
            # We explicitly wipe the heavy PyTorch VRAM caches when the thread dies to ensure
            # immediate memory release back to the OS.
            if hasattr(self, "pipeline_processor"):
                if hasattr(self.pipeline_processor, "_drift_cache"):
                    self.pipeline_processor._drift_cache.clear()
                if hasattr(self.pipeline_processor, "_gabor_kernels_cache"):
                    self.pipeline_processor._gabor_kernels_cache.clear()
                if hasattr(self.pipeline_processor, "_gabor_kernels_expanded_cache"):
                    self.pipeline_processor._gabor_kernels_expanded_cache.clear()
                self.pipeline_processor._kernel_lap = None
                self.pipeline_processor._kernel_sobel_x = None
                self.pipeline_processor._kernel_sobel_y = None

        else:
            # --- Single-Frame Mode ---
            if self.stop_event.is_set():
                print(f"[WARN] {self.name} cancelled before start.")
                return
            try:
                # Single-Frame worker MUST use the *current* global state
                # to reflect immediate UI changes.
                with self.main_window.models_processor.model_lock:
                    local_parameters_copy = copy.deepcopy(self.main_window.parameters)
                    local_control_copy = copy.deepcopy(self.main_window.control)

                # Ensure parameter dicts exist (failsafe for new faces)
                active_target_face_ids = list(self.main_window.target_faces.keys())
                for face_id_key in active_target_face_ids:
                    if str(face_id_key) not in local_parameters_copy:
                        local_parameters_copy[str(face_id_key)] = (
                            self.main_window.default_parameters.copy()
                        )

                # Store locally
                self.parameters = local_parameters_copy
                self.local_control_state_from_feeder = local_control_copy

                # Run once
                self.process_and_emit_task()
            except Exception as e:
                print(f"[ERROR] Error in {self.name}: {e}")
                traceback.print_exc()

    def process_and_emit_task(self) -> None:
        """
        Processes self.frame using the configured parameters and emits the result signal.
        Does NOT interact with the task queue.
        """
        if self.frame is None:
            print(f"[WARN] {self.name} received an empty frame. Skipping.")
            return

        # Snapshot original RGB frame BEFORE the try block so the except handler
        # always has a valid fallback regardless of where the exception is thrown.
        _fallback_frame_rgb = self.frame
        try:
            # Setup the dedicated asynchronous context for HPC parallel processing
            stream_context = (
                torch.cuda.stream(self.worker_stream)
                if self.worker_stream
                else contextlib.nullcontext()
            )

            with stream_context:
                local_control_state = self.local_control_state_from_feeder

                # FW-RACE-04: use local variables instead of instance-level assignments
                # to prevent cross-frame data races in the pool worker.
                is_view_face_compare = self.main_window.faceCompareCheckBox.isChecked()
                is_view_face_mask = self.main_window.faceMaskCheckBox.isChecked()
                # Keep instance attrs consistent so downstream helpers that still reference
                # them (e.g. swap_core) see the same values.
                self.is_view_face_compare = is_view_face_compare
                self.is_view_face_mask = is_view_face_mask

                # FW-RACE-02: snapshot Qt button states into the feeder dict so worker
                # threads never call .isChecked() concurrently on the same Qt object.
                local_control_state["swap_enabled"] = (
                    self.main_window.swapfacesButton.isChecked()
                )
                local_control_state["edit_enabled"] = (
                    self.main_window.editFacesButton.isChecked()
                )

                # Determine if processing is needed
                needs_processing = (
                    local_control_state.get("swap_enabled", True)
                    or local_control_state.get("edit_enabled", True)
                    or local_control_state.get("FrameEnhancerEnableToggle", False)
                    or local_control_state.get(
                        "ModeEnableToggle", False
                    )  # Always processes in this mode
                    or is_view_face_compare
                    or is_view_face_mask
                )

                if needs_processing:
                    # Ensure input frame is C-contiguous for PyTorch/OpenCV compatibility
                    if not self.frame.flags["C_CONTIGUOUS"]:
                        self.frame = np.ascontiguousarray(self.frame)

                    # Process Frame (returns BGR, uint8)
                    if _gp.ENABLED:
                        _gp.frame_begin()
                        _gp_t_frame = _gp.perf()
                    processed_frame_bgr_np_uint8 = self.process_frame(
                        local_control_state, self.stop_event
                    )
                    if _gp.ENABLED:
                        _gp.frame_end(_gp.perf() - _gp_t_frame)

                    # Ensure output is C-contiguous for Qt display
                    self.frame = np.ascontiguousarray(processed_frame_bgr_np_uint8)
                else:
                    # If no processing, just convert RGB to BGR for display
                    self.frame = self.frame[..., ::-1]
                    self.frame = np.ascontiguousarray(self.frame)

                # Sync thread before returning to cpu.
                # Non-spinning wait: this fires once per frame, so the event
                # wake-up cost is noise against the frame itself.
                if self.worker_stream:
                    platform_support.blocking_stream_sync(self.worker_stream)

            # Check stop event again
            if self.stop_event.is_set():
                print(f"[WARN] {self.name} cancelled during process_frame.")
                return

            if not self.is_single_frame:
                self.video_processor.frame_processed_signal.emit(
                    self.frame_number, self.frame
                )
            else:  # Single frame processing (image or paused video)
                self.video_processor.single_frame_processed_signal.emit(
                    getattr(self, "preview_generation", 0),
                    self.frame_number,
                    self.frame,
                    None,
                )

        except Exception as e:
            # FW-CUDA-LOG: Distinguish CUDA / TensorRT errors so they are loud and
            # actionable, since they typically mean the entire CUDA context is
            # corrupted and continuing to process will produce more cryptic crashes
            # downstream. The visible message points users at the launcher's
            # Update / Maintenance page where they can switch the provider.
            _err_msg = str(e)
            _is_cuda_error = (
                "CUDA" in _err_msg
                or "cuda" in _err_msg.lower()
                or "TensorRT" in _err_msg
                or "tensorrt" in _err_msg.lower()
                or e.__class__.__name__ == "AcceleratorError"
            )
            if _is_cuda_error:
                print(
                    f"[FATAL] CUDA error in {self.name} (frame {self.frame_number}): {e}"
                )
                print(
                    "[FATAL] CUDA context may be corrupted. If this persists, open "
                    "Launcher → Update / Maintenance → switch provider (TensorRT ↔ CUDA) "
                    "or rebuild the TensorRT engines."
                )
                try:
                    self.video_processor.fatal_processing_error_signal.emit(
                        f"{self.name} frame {self.frame_number}: {e}"
                    )
                except Exception:
                    pass
            else:
                print(f"[ERROR] Error in {self.name} (frame {self.frame_number}): {e}")
            traceback.print_exc()
            # Emit the original (unprocessed) frame as a fallback so the recording
            # metronome is never blocked waiting for a frame that will never arrive.
            # Only do this for pool/video mode AND webcam mode — single-frame has its
            # own error recovery path.
            if (
                not self.stop_event.is_set()
                and not self.is_single_frame
                and isinstance(_fallback_frame_rgb, np.ndarray)
            ):
                try:
                    fallback_bgr = np.ascontiguousarray(_fallback_frame_rgb[..., ::-1])
                    self.video_processor.frame_processed_signal.emit(
                        self.frame_number, fallback_bgr
                    )
                except Exception as fb_err:
                    print(
                        f"[WARN] Fallback emit also failed for frame "
                        f"{self.frame_number}: {fb_err}"
                    )

    @staticmethod
    def _bbox_from_kps5(kps_5: np.ndarray) -> np.ndarray:
        """Rough square face box around 5 keypoints (only used when no detector box is known)."""
        kps = np.asarray(kps_5, dtype=np.float32)[:5]
        eye_dist = float(np.linalg.norm(kps[1] - kps[0]))
        axis_len = float(
            np.linalg.norm((kps[3] + kps[4]) / 2.0 - (kps[0] + kps[1]) / 2.0)
        )
        half = max(eye_dist, axis_len) * 1.1
        cx, cy = kps.mean(axis=0)
        return np.array([cx - half, cy - half, cx + half, cy + half], dtype=np.float32)

    def _compute_auto_kps_offsets(
        self,
        img: torch.Tensor,
        bbox: np.ndarray | None,
        kps_5: np.ndarray | None,
        kps_203: np.ndarray | None,
        parameters: Any,
        control: dict[str, Any],
        face_id: Any = None,
    ) -> tuple[float, float, float] | None:
        """
        "Automatic Keypoints Scale": analyses the face and returns the optimum
        (Keypoints X, Keypoints Y, Keypoints Scale) slider values, or None when the
        feature is off or the analysis is not trustworthy for this face.

        The detector's 5 keypoints are compared against 5 reference points taken from
        the 203-point landmark model (eye centres, nose tip, mouth corners). The
        scale/shift that best aligns the two sets is what the sliders would need to be
        set to, see ``compute_auto_kps_offsets``.

        Must be called with the *unadjusted* detector keypoints.
        """
        if not (
            parameters.get("FaceAdjEnableToggle", False)
            and parameters.get("KpsAutoScaleEnableToggle", False)
        ):
            return None
        if kps_5 is None or len(kps_5) < 5:
            return None

        offsets = self._analyse_auto_kps(img, bbox, kps_5, kps_203, control)
        offsets = self._stabilise_auto_kps(face_id, offsets, control)
        self._publish_auto_kps(face_id, offsets)
        return offsets

    # --- Automatic Keypoints Scale: temporal stabilisation -------------------------
    # The raw per-frame fit is noisy (mouth corners move while speaking, the 203-point
    # reference can briefly disagree with the detector) and, when the analysis failed,
    # the correction used to snap to zero for that frame. Both show up as the face
    # changing size from one frame to the next. A short causal median over the last
    # few frames rejects single-frame outliers and bridges failed frames.
    _AUTO_KPS_WINDOW = 5  # current frame + previous frames considered
    _AUTO_KPS_MIN_SAMPLES = 3  # samples needed before the median is used
    _AUTO_KPS_MAX_GAP = 8  # a larger jump in frame number (seek/rewind) resets
    _auto_kps_hist: dict[str, dict[int, tuple[float, float, float]]] = {}
    _auto_kps_lock = threading.Lock()

    def _stabilise_auto_kps(
        self,
        face_id: Any,
        raw: tuple[float, float, float] | None,
        control: dict[str, Any],
    ) -> tuple[float, float, float] | None:
        # Single-frame previews have no neighbours, and VR180 processes two crops per
        # frame under the same face id: keep the plain per-frame behaviour there.
        if self.is_single_frame or control.get("VR180ModeEnableToggle", False):
            return raw

        frame = int(self.frame_number)
        key = str(face_id)
        window = self._AUTO_KPS_WINDOW
        with self._auto_kps_lock:
            hist = self._auto_kps_hist.setdefault(key, {})
            if hist and (
                frame > max(hist) + self._AUTO_KPS_MAX_GAP
                or frame < max(hist) - self._AUTO_KPS_MAX_GAP
            ):
                hist.clear()  # seek, rewind or new clip: start fresh
            if raw is not None:
                hist[frame] = raw
            for old_frame in [f for f in hist if f < max(hist) - 4 * window]:
                del hist[old_frame]
            samples = [
                hist[f] for f in range(frame - window + 1, frame + 1) if f in hist
            ]

        if not samples:
            return raw
        arr = np.asarray(samples, dtype=np.float64)
        if len(samples) >= self._AUTO_KPS_MIN_SAMPLES:
            out = np.median(arr, axis=0)
        else:
            out = arr.mean(axis=0)
        return float(out[0]), float(out[1]), float(out[2])

    def _publish_auto_kps(
        self, face_id: Any, offsets: tuple[float, float, float] | None
    ) -> None:
        """Mirror the automatic values into the Keypoints sliders (GUI thread, via signal)."""
        if face_id is None:
            return
        try:
            x, y, s = offsets if offsets is not None else (0.0, 0.0, 0.0)
            self.main_window.kps_auto_values_signal.emit(
                str(face_id), int(round(x)), int(round(y)), int(round(s))
            )
        except Exception:
            pass  # display only; never affect processing

    def _analyse_auto_kps(
        self,
        img: torch.Tensor,
        bbox: np.ndarray | None,
        kps_5: np.ndarray,
        kps_203: np.ndarray | None,
        control: dict[str, Any],
    ) -> tuple[float, float, float] | None:
        try:
            use_mean_eyes = bool(control.get("LandmarkMeanEyesToggle", False))
            ref_5 = None

            # Reuse the 203 landmarks if they were already extracted for this face.
            if kps_203 is not None:
                k203 = np.asarray(kps_203, dtype=np.float32)
                if k203.shape == (203, 2) and np.isfinite(k203).all() and np.any(k203):
                    ref_5 = faceutil.convert_face_landmark_203_to_5(
                        k203, use_mean_eyes=use_mean_eyes
                    )

            # Otherwise analyse the image now.
            if ref_5 is None:
                face_bbox = (
                    np.asarray(bbox, dtype=np.float32)
                    if bbox is not None
                    else self._bbox_from_kps5(kps_5)
                )
                lm_5, _, _ = self.function_worker.run_detect_landmark(
                    img,
                    face_bbox,
                    np.asarray(kps_5, dtype=np.float32),
                    detect_mode="203",
                    score=0.5,
                    use_mean_eyes=use_mean_eyes,
                    from_points=True,
                )
                if lm_5 is None or len(lm_5) < 5:
                    return None
                ref_5 = np.asarray(lm_5, dtype=np.float32)

            return compute_auto_kps_offsets(kps_5, ref_5)
        except Exception as e:  # never let an analysis failure break the swap
            if not getattr(self, "_auto_kps_warned", False):
                self._auto_kps_warned = True
                print(f"[WARN] Automatic Keypoints Scale analysis failed: {e}")
            return None

    # --- GPU out-of-memory recovery -----------------------------------------------
    _OOM_MARKERS = (
        "out of memory",
        "failed to allocate",
        "cuda failure 2",
        "cudaerrormemoryallocation",
        "cublas_status_alloc_failed",
        "cudnn_status_alloc_failed",
        "error allocating",
        "bad_alloc",
    )
    _OOM_COOLDOWN_SECONDS = 10.0
    _oom_lock = threading.Lock()
    _last_oom_recovery = 0.0

    @classmethod
    def _is_gpu_out_of_memory(cls, exc: BaseException) -> bool:
        out_of_memory_error = getattr(torch.cuda, "OutOfMemoryError", None)
        if out_of_memory_error is not None and isinstance(exc, out_of_memory_error):
            return True
        text = str(exc).lower()
        return any(marker in text for marker in cls._OOM_MARKERS)

    def _recover_from_gpu_oom(self) -> None:
        """
        A frame ran out of GPU memory: hand cached memory back to the driver (PyTorch
        cache and unused ONNX Runtime arenas) so the next frames can run, and tell the
        user once in a while. Runs at most once per cooldown, however many worker
        threads fail at the same time.
        """
        cls = type(self)
        with cls._oom_lock:
            now = time.monotonic()
            if now - cls._last_oom_recovery < cls._OOM_COOLDOWN_SECONDS:
                return
            cls._last_oom_recovery = now
        print(f"[WARN] {self.name}: GPU out of memory. Reclaiming VRAM...")
        try:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.function_worker.request_ort_arena_shrink()
        except Exception as cleanup_error:
            print(f"[WARN] VRAM reclamation after OOM failed: {cleanup_error}")
        try:
            self.main_window.vram_oom_signal.emit()
        except Exception:
            pass

    # --- Automatic ISO Noise ------------------------------------------------------
    # The noise of the target image is measured on a region around the face (see
    # iso_noise_estimator) and reproduced on the swap. Noise hardly changes from one
    # frame to the next, so a measurement is reused for a few frames and blended with
    # the previous one to keep the result steady.
    _ISO_AUTO_REGION_SIDE = 384  # px, region around the face (not resized)
    _ISO_AUTO_FALLBACK_SIDE = 640  # px, used when the first region is too textured
    _ISO_AUTO_REFRESH_FRAMES = 8  # re-measure after this many frames
    _ISO_AUTO_CONTINUITY_FRAMES = 60  # blend with the previous value within this range
    _ISO_AUTO_SMOOTHING = 0.35  # weight of a new measurement when blending
    _ISO_AUTO_MAX_STATES = 64

    def _compute_auto_iso_noise(
        self,
        img: torch.Tensor,
        kps_5: np.ndarray | None,
        parameters: Any,
        face_id: Any = None,
    ) -> tuple[float, float, float] | None:
        """
        "Automatic ISO Noise": returns the (amount, color noise %, grain size) that
        make the simulated noise match the noise of the target image, or None when
        the feature is off. If the noise cannot be measured the last good value is
        kept, or no noise is added at all.

        Must be called with the unmodified target frame (RGB, CHW).
        """
        if not parameters.get("ISONoiseAutoEnableToggle", False):
            return None
        values = self._auto_iso_values(img, kps_5, face_id)
        self._publish_auto_iso(face_id, values)
        return values

    def _auto_iso_values(
        self, img: torch.Tensor, kps_5: np.ndarray | None, face_id: Any
    ) -> tuple[float, float, float]:
        state = getattr(self.main_window, "_iso_auto_state", None)
        lock = getattr(self.main_window, "_iso_auto_lock", None)
        if state is None or lock is None:
            return self._analyse_auto_iso(img, kps_5) or (0.0, 0.0, 0.0)

        media = getattr(
            getattr(self.main_window, "video_processor", None), "media_path", None
        )
        key = (str(face_id), str(media))
        frame = int(self.frame_number) if self.frame_number is not None else 0

        with lock:
            entry = state.get(key)
        if entry is not None and abs(frame - entry[0]) < self._ISO_AUTO_REFRESH_FRAMES:
            return entry[1]

        fresh = self._analyse_auto_iso(img, kps_5)
        with lock:
            previous = state.get(key)
            if fresh is None:
                return previous[1] if previous is not None else (0.0, 0.0, 0.0)
            values = fresh
            if (
                previous is not None
                and abs(frame - previous[0]) <= self._ISO_AUTO_CONTINUITY_FRAMES
            ):
                w = self._ISO_AUTO_SMOOTHING
                values = tuple(
                    w * new + (1.0 - w) * old for new, old in zip(fresh, previous[1])
                )  # type: ignore[assignment]
            state[key] = (frame, values)  # type: ignore[assignment]
            while len(state) > self._ISO_AUTO_MAX_STATES:
                state.pop(next(iter(state)))
        return values  # type: ignore[return-value]

    def _analyse_auto_iso(
        self, img: torch.Tensor, kps_5: np.ndarray | None
    ) -> tuple[float, float, float] | None:
        try:
            h, w = int(img.shape[-2]), int(img.shape[-1])
            cx, cy, face_side = w / 2.0, h / 2.0, float(min(h, w))
            if kps_5 is not None and len(kps_5) >= 5:
                box = self._bbox_from_kps5(kps_5)
                cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
                face_side = max(float(box[2] - box[0]), float(box[3] - box[1]))

            sides = (
                float(np.clip(face_side * 3.0, 96.0, self._ISO_AUTO_REGION_SIDE)),
                float(self._ISO_AUTO_FALLBACK_SIDE),
            )
            for side in sides:
                side_px = int(min(side, h, w))
                x0 = int(np.clip(cx - side_px / 2.0, 0, w - side_px))
                y0 = int(np.clip(cy - side_px / 2.0, 0, h - side_px))
                region = img[:, y0 : y0 + side_px, x0 : x0 + side_px]
                if region.dtype != torch.uint8:
                    region = region.clamp(0, 255).to(torch.uint8)
                rgb = platform_support.copy_to_cpu(region.permute(1, 2, 0)).numpy()
                result = estimate_iso_noise(rgb)
                if result is not None:
                    return (
                        round(result[0], 2),
                        float(round(result[1])),
                        round(result[2], 2),
                    )
            return None
        except Exception as e:  # never let an analysis failure break the swap
            if not getattr(self, "_auto_iso_warned", False):
                self._auto_iso_warned = True
                print(f"[WARN] Automatic ISO Noise analysis failed: {e}")
            return None

    def _publish_auto_restorer_blend(
        self, face_id: Any, slot: int, percent: float
    ) -> None:
        """Mirror the blend chosen by Auto Blend Softening into the Blend slider."""
        if face_id is None:
            return
        try:
            self.main_window.restorer_auto_blend_signal.emit(
                str(face_id), int(slot), int(round(percent))
            )
        except Exception:
            pass  # display only; never affect processing

    def _publish_auto_restorer_sharpness(
        self, face_id: Any, slot: int, value: int
    ) -> None:
        """Mirror the automatic Adjust Sharpness value into its slider."""
        if face_id is None:
            return
        try:
            # The slider only spans -60..60; the processing itself uses the full value.
            shown = max(-60, min(60, int(value)))
            self.main_window.restorer_auto_sharp_signal.emit(
                str(face_id), int(slot), shown
            )
        except Exception:
            pass  # display only; never affect processing

    def _publish_auto_iso(
        self, face_id: Any, values: tuple[float, float, float]
    ) -> None:
        """Mirror the automatic values into the ISO noise sliders (GUI thread, via signal)."""
        if face_id is None:
            return
        try:
            amount, chroma, grain = values
            self.main_window.iso_auto_values_signal.emit(
                str(face_id), float(amount), float(chroma), float(grain)
            )
        except Exception:
            pass  # display only; never affect processing

    def _find_best_target_match(
        self,
        detected_embedding_np,
        control_global,
        target_faces_snapshot: dict | None = None,
        is_sequentially_tracked: bool = False,
    ):
        """Finds the best matching source face for a detected target face.

        Args:
            detected_embedding_np: ArcFace embedding of the detected face.
            control_global: Global control dict.
            target_faces_snapshot: Optional pre-snapshotted copy of target_faces dict
                taken under self.lock.  If None, falls back to reading the live dict
                (single-frame / legacy callers).
        """
        # FW-RACE-01: use the snapshot when available; otherwise fall back to live dict.
        if target_faces_snapshot is not None:
            faces_to_iterate = dict(target_faces_snapshot)
        else:
            with self.lock:
                faces_to_iterate = dict(self.main_window.target_faces)

        # FW-RACE-05: snapshot default_parameters under lock once
        with self.lock:
            default_params_dict = dict(self.main_window.default_parameters.data)

        current_params = self.parameters

        return find_best_target_match(
            detected_embedding_np,
            self.function_worker,
            faces_to_iterate,
            current_params,
            cast(dict, default_params_dict),
            str(control_global["RecognitionModelSelection"]),
        )

    def process_frame(self, control: dict, stop_event: threading.Event):
        """
        Routing method:
        - Checks inputs.
        - Sets up transforms.
        - Dispatches to either VR180 or Standard processing logic.
        - Applies common global enhancers.
        """
        # Check 1: At the very beginning
        if stop_event.is_set():
            assert self.frame is not None
            return self.frame[..., ::-1]  # Return original BGR frame

        # Keep last frame number for reference (this is the single-frame path read; pool
        # workers update last_processed_frame_number under lock in _process_frame_standard)
        self.last_processed_frame_number = self.frame_number

        # FW-PERF-07: dirty-check — only rebuild scaling transforms when interpolation
        # settings actually change (the underlying get_scaling_transforms has its own
        # module-level cache but calling set_scaling_transforms also rebuilds the mask
        # transform objects, so we guard it too).
        _scaling_keys = {
            k: control.get(k)
            for k in (
                "get_cropped_face_kpsTypeSelection",
                "original_face_128_384TypeSelection",
                "original_face_512TypeSelection",
                "UntransformTypeSelection",
                "ScalebackFrameTypeSelection",
                "expression_faceeditor_t256TypeSelection",
                "expression_faceeditor_backTypeSelection",
                "block_shiftTypeSelection",
                "AntialiasTypeSelection",
            )
        }
        if self._last_scaling_control != _scaling_keys:
            self.set_scaling_transforms(control)
            self._last_scaling_control = _scaling_keys
        img_numpy_rgb_uint8 = self.frame
        assert img_numpy_rgb_uint8 is not None, "frame must be set before processing"

        # Prepare the base tensor.
        # Upload the frame as-is (HWC) and do the HWC -> CHW transpose on the GPU instead of
        # materialising a transposed copy on the CPU first. The resulting CHW tensor is
        # bit-identical to the previous path.
        if _gp.ENABLED:
            _gp_t_up = _gp.perf()
        processed_tensor_rgb_uint8 = (
            torch.from_numpy(np.ascontiguousarray(img_numpy_rgb_uint8))
            .to(self.models_processor.device)
            .permute(2, 0, 1)
            .contiguous()
        )
        if _gp.ENABLED:
            _gp.add("upload", _gp.perf() - _gp_t_up)

        # --- ROUTING LOGIC ---
        if control.get("VR180ModeEnableToggle", False):
            # Delegate entirely to the VR Worker
            processed_tensor_rgb_uint8 = self.vr_processor.process_frame_vr180(
                processed_tensor_rgb_uint8, img_numpy_rgb_uint8, control, stop_event
            )
        else:
            # Delegate entirely to the Standard Worker
            processed_tensor_rgb_uint8 = self.standard_processor.process_standard_frame(
                processed_tensor_rgb_uint8, control, stop_event
            )

        # --- Common Post-Processing (Enhancers, etc.) ---
        compare_mode_active = self.is_view_face_mask or self.is_view_face_compare

        if control.get("FrameEnhancerEnableToggle", False) and not compare_mode_active:
            # Check 5: Before final heavy operation
            if stop_event.is_set():
                assert img_numpy_rgb_uint8 is not None
                return img_numpy_rgb_uint8[..., ::-1]

            processed_tensor_rgb_uint8 = self.function_worker.enhance_core(
                processed_tensor_rgb_uint8, control=control
            )

        if _gp.ENABLED:
            _gp_t_down = _gp.perf()

        if processed_tensor_rgb_uint8.dtype == torch.uint8 and (
            processed_tensor_rgb_uint8.dim() == 3
        ):
            # Fast path (data movement only, identical values): flip RGB -> BGR and go
            # CHW -> HWC on the GPU, so the single device->host copy already yields a
            # C-contiguous BGR uint8 array. This replaces a strided CPU copy, an astype()
            # copy, an ascontiguousarray() copy and the negative-stride BGR view.
            final_bgr_np_uint8 = (
                processed_tensor_rgb_uint8.flip(0)
                .permute(1, 2, 0)
                .contiguous()
                .cpu()
                .numpy()
            )
            if _gp.ENABLED:
                _gp.add("download", _gp.perf() - _gp_t_down)
            return final_bgr_np_uint8

        # Fallback for any non-uint8 tensor: original behaviour.
        final_img_np_rgb_uint8 = (
            processed_tensor_rgb_uint8.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        )
        if not final_img_np_rgb_uint8.flags["C_CONTIGUOUS"]:
            final_img_np_rgb_uint8 = np.ascontiguousarray(final_img_np_rgb_uint8)

        if _gp.ENABLED:
            _gp.add("download", _gp.perf() - _gp_t_down)
        return final_img_np_rgb_uint8[..., ::-1]

    def get_face_similarity_tform(
        self, swapper_model: str, kps_5: np.ndarray
    ) -> trans.SimilarityTransform:
        """
        Computes the similarity transform that maps the detected 5-point keypoints
        to the canonical face template for the given *swapper_model*.

        Different swapper architectures use different alignment templates
        (ArcFace 128 crop, pose-aware ArcFace map crop, or FFHQ-aligned crop).

        Args:
            swapper_model: The name of the active swapper (e.g. ``"Inswapper128"``).
            kps_5:         Detected 5-point keypoints, shape [5, 2].

        Returns:
            Fitted ``skimage.transform.SimilarityTransform``.

        Raises:
            ValueError: If the transform estimation fails (degenerate face geometry).
        """
        uses_pose_aware_template = swapper_model == "AlphaFace"
        if not uses_pose_aware_template:
            dst = faceutil.get_arcface_template(image_size=512, mode="arcface128")
            dst = np.squeeze(dst)
            # Use instance initialization + .estimate() for older skimage versions
            if hasattr(trans.SimilarityTransform, "from_estimate"):
                tform = trans.SimilarityTransform.from_estimate(kps_5, dst)
                if np.any(np.isnan(tform.params)) or np.any(np.isinf(tform.params)):
                    raise ValueError(
                        "Similarity transform estimation produced NaN/Inf (degenerate face geometry)"
                    )
            else:
                tform = trans.SimilarityTransform()
                # FW-ROBUST-11: check return value of tform.estimate()
                if not tform.estimate(kps_5, dst):
                    raise ValueError("Similarity transform estimation failed for face")
        else:
            # Pose-aware template (AlphaFace)
            tform = trans.SimilarityTransform()
            dst = faceutil.get_arcface_template(image_size=512, mode="arcfacemap")
            if swapper_model == "AlphaFace":
                # AlphaFace only matches the five yaw templates. The two trailing
                # pitch templates can select a noticeably different crop scale for
                # near-profile faces, which pops between frames.
                dst = dst[:5]
                # Scale the 112-based templates to match the 128-based Inswapper crop.
                # This zooms the crop out.
                dst = dst * (112.0 / 128.0)
                # Re-center the face horizontally by shifting X coordinates
                dst[:, :, 0] += (512.0 / 128.0) * 8.0

            M, _ = faceutil.estimate_norm_arcface_template(kps_5, src=dst)
            if M is None or np.any(np.isnan(M)) or np.any(np.isinf(M)):
                raise ValueError(
                    f"{swapper_model} transform estimation failed "
                    "(degenerate face geometry)"
                )
            tform.params[0:2] = M
        return tform

    @torch.no_grad()
    def get_transformed_and_scaled_faces(
        self, tform, img, interp_mode: str = "bilinear", only_256: bool = False
    ):
        """
        Applies the similarity transform to extract aligned face crops at four resolutions.
        OPTIMIZED: GPU warping directly from transformation matrix using Kornia.

        Args:
            tform:       Fitted ``SimilarityTransform`` from ``get_face_similarity_tform``.
            img:         Full-frame CHW uint8 tensor.
            interp_mode: Interpolation mode for warp_affine (e.g. "bilinear" or "bicubic").
            only_256:    Skip the 384px and 128px resizes and alias those slots onto
                         the 512px/256px crops. Inswapper128 is the only swapper that
                         reads those two crops, so this is safe for any other model
                         (currently used by AlphaFace).

        Returns:
            Tuple ``(face_512, face_384, face_256, face_128)``, all CHW uint8 tensors.
        """
        # Cast to float32 for Kornia's grid_sample compatibility on CUDA. Only the
        # part of the frame this 512px crop samples from is cast and read; a
        # full-frame float32 copy costs ~100 MB per face at 4K.
        img_b = img.unsqueeze(0) if img.dim() == 3 else img

        original_face_512 = faceutil.warp_affine_roi(
            img_b,
            cast(np.ndarray, tform.params)[0:2],
            (512, 512),
            mode=interp_mode,
        ).squeeze(0)

        # Convert back to original dtype (uint8) before passing to torchvision resizers
        if img.dtype == torch.uint8:
            # Bicubic warps overshoot; casting out-of-range floats to uint8 wraps
            # around (solarization), so saturate first.
            original_face_512 = original_face_512.clamp_(0, 255).round_()
        original_face_512 = original_face_512.to(img.dtype)

        assert self.t256 is not None, (
            "t256 must be initialized via set_scaling_transforms"
        )
        original_face_256 = self.t256(original_face_512)
        if only_256:
            return (
                original_face_512,
                original_face_512,
                original_face_256,
                original_face_256,
            )

        assert self.t384 is not None, (
            "t384 must be initialized via set_scaling_transforms"
        )
        assert self.t128 is not None, (
            "t128 must be initialized via set_scaling_transforms"
        )
        original_face_384 = self.t384(original_face_512)
        original_face_128 = self.t128(original_face_256)
        return (
            original_face_512,
            original_face_384,
            original_face_256,
            original_face_128,
        )

