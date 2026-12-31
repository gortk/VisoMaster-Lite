import torch
import threading
import weakref
from collections import OrderedDict
from torchvision.transforms import v2
from app.processors.utils import faceutil
from app.processors.models_data import hyperswap_models, models_dir
import numpy as np
from numpy.linalg import norm as l2norm
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.processors.models_processor import ModelsProcessor
    from app.processors.workers.function_worker import FunctionWorker


class FaceSwappers:
    def __init__(
        self,
        models_processor: "ModelsProcessor",
        function_worker: "FunctionWorker",
    ) -> None:
        self.models_processor = models_processor
        self.function_worker = function_worker

        # Support dual-swapper pipelines without ping-pong eviction
        self._active_swapper_models: OrderedDict[str, bool] = OrderedDict()
        self._MAX_ACTIVE_SWAPPERS: int = 2

        self.current_arcface_model: str | None = None
        # FS-PERF-02: cache input/output names per InferenceSession.
        #
        # Keyed by the session object itself, not id(session). Sessions are
        # unloaded whenever the swapper or provider changes, and CPython reuses
        # the freed address for the next allocation — so an id() key could hand a
        # newly loaded model the previous model's IO names. A weak-keyed map drops
        # entries as soon as the session is collected, so a stale name can never
        # be read back.
        self._session_io_name_cache: weakref.WeakKeyDictionary = (
            weakref.WeakKeyDictionary()
        )
        self._io_cache_lock = threading.Lock()
        self.resize_112 = v2.Resize(
            (112, 112), interpolation=v2.InterpolationMode.BILINEAR, antialias=False
        )
        self.swapper_models: list[str] = [
            "Inswapper128",
            "AlphaFace",
            *hyperswap_models,
        ]
        self.arcface_models: list[str] = [
            "Inswapper128ArcFace",
        ]
        # AlphaFace ships its own ArcFace->ID projection matrix; loaded on first use.
        self._alphaface_emap: np.ndarray | None = None

    @property
    def current_swapper_model(self) -> str | None:
        """Backward-compatible property returning the most recently active swapper."""
        with self.models_processor.model_lock:
            if self._active_swapper_models:
                return next(reversed(self._active_swapper_models))
            return None

    @current_swapper_model.setter
    def current_swapper_model(self, value: str | None) -> None:
        with self.models_processor.model_lock:
            if value is not None:
                self._active_swapper_models[value] = True
                self._active_swapper_models.move_to_end(value)

    def unload_models(self) -> None:
        with self.models_processor.model_lock:
            self._active_swapper_models.clear()
            for model_name in self.swapper_models:
                self.models_processor.unload_model(model_name)
            for model_name in self.arcface_models:
                self.models_processor.unload_model(model_name)

    def _manage_model(self, new_model_name: str) -> None:
        # FS-RACE-01: protect read-modify-write of active swappers with lock
        with self.models_processor.model_lock:
            if new_model_name in self._active_swapper_models:
                self._active_swapper_models.move_to_end(new_model_name)
                return

            # Keep up to 2 active swapper models in VRAM for seamless dual swapping
            while len(self._active_swapper_models) >= self._MAX_ACTIVE_SWAPPERS:
                oldest_model, _ = self._active_swapper_models.popitem(last=False)
                if oldest_model != new_model_name:
                    self.models_processor.unload_model(oldest_model)

    def _load_swapper_model(self, model_name: str) -> Any:
        """Handles loading and swapping of swapper models."""
        self._manage_model(model_name)
        model = self.models_processor.models.get(model_name)
        if not model:
            model = self.models_processor.load_model(model_name)
        # FS-BUG-07: only commit state after load is confirmed non-None
        if model is not None:
            with self.models_processor.model_lock:
                self._active_swapper_models[model_name] = True
                self._active_swapper_models.move_to_end(model_name)
        return model

    def _run_model_with_lazy_build_check(
        self, model_name: str, ort_session, io_binding
    ):
        """
        Runs the ONNX session with IOBinding, handling TensorRT lazy build dialogs.
        This centralizes the try/finally logic for showing/hiding the build progress dialog
        and includes the critical synchronization step for CUDA or other devices.

        Args:
            model_name (str): The name of the model being run.
            ort_session: The ONNX Runtime session instance.
            io_binding: The pre-configured IOBinding object.
        """
        is_lazy_build = self.models_processor.check_and_clear_pending_build(model_name)
        if is_lazy_build:
            self.models_processor.show_build_dialog.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\nThis may take several minutes.",
            )

        try:
            self.function_worker.run_ort_with_iobinding(ort_session, io_binding)
        finally:
            if is_lazy_build:
                self.models_processor.hide_build_dialog.emit()

    @torch.no_grad()
    def run_recognize_direct(
        self, img, kps, similarity_type="Auto", arcface_model="Inswapper128ArcFace"
    ):
        # FS-RACE-01: protect read-modify-write of current_arcface_model with lock
        with self.models_processor.model_lock:
            if (
                self.current_arcface_model
                and self.current_arcface_model != arcface_model
            ):
                self.models_processor.unload_model(self.current_arcface_model)
            self.current_arcface_model = arcface_model

        ort_session = self.models_processor.models.get(arcface_model)
        if not ort_session:
            ort_session = self.models_processor.load_model(arcface_model)

        if not ort_session:
            print(
                f"[WARN] ArcFace model '{arcface_model}' failed to load. Skipping recognition."
            )
            return None, None

        embedding, cropped_image = self.recognize(
            arcface_model, img, kps, similarity_type=similarity_type
        )

        return embedding, cropped_image

    @torch.no_grad()
    def run_recognize(
        self, img, kps, similarity_type="Auto", face_swapper_model="Inswapper128"
    ):
        arcface_model = self.function_worker.get_arcface_model(face_swapper_model)
        return self.run_recognize_direct(img, kps, similarity_type, arcface_model)

    @torch.no_grad()
    def recognize(self, arcface_model, img, face_kps, similarity_type=None):
        """
        Generates the face embedding using the specified ArcFace model and alignment strategy.
        Automatically handles pose-awareness, ignoring user UI choice to prevent corrupted embeddings.
        """
        ort_session = self.models_processor.models.get(arcface_model)
        if not ort_session:
            return None, None

        # --- FORCED DYNAMIC "AUTO" MODE (STATELESS) ---
        # We ignore 'similarity_type' from UI to protect ArcFace from bad alignments (like Pearl).
        yaw, pitch = faceutil.calc_face_yaw_pitch(face_kps)

        if abs(yaw) > 30.0 or abs(pitch) > 30.0:
            actual_mode = "Optimal"
        else:
            actual_mode = "Opal"

        # --- ALIGNMENT STRATEGIES (Delegated to faceutil) ---
        if actual_mode == "Optimal":
            # Pose-aware 7-templates alignment (arcfacemap) for side faces
            img, _ = faceutil.warp_face_by_face_landmark_5(
                img,
                face_kps,
                image_size=112,
                mode="arcfacemap",
                interpolation=v2.InterpolationMode.BILINEAR,
            )
        else:
            # Standard frontal alignment (arcface112) for front faces
            img, _ = faceutil.warp_face_by_face_landmark_5(
                img,
                face_kps,
                image_size=112,
                mode="arcface112",
                interpolation=v2.InterpolationMode.BILINEAR,
            )

        # --- NORMALIZATION & PRE-PROCESSING ---
        cropped_image = img.permute(1, 2, 0).clone()  # Store for display/debug (H,W,3)

        if img.dtype == torch.uint8:
            img = img.float()

        # CLONE: Prevent race conditions if Kornia passed a reference
        img = img.clone()

        # OPTIMIZED: In-Place math operations (.sub_ and .div_)
        if arcface_model == "Inswapper128ArcFace":
            if img.max() <= 1.0:
                img = img * 255.0
            img.sub_(127.5).div_(127.5)

        else:
            img.div_(127.5).sub_(1.0)

        # --- INFERENCE ---
        img = torch.unsqueeze(img, 0).contiguous()

        with self._io_cache_lock:
            if ort_session not in self._session_io_name_cache:
                self._session_io_name_cache[ort_session] = {
                    "input": ort_session.get_inputs()[0].name,
                    "outputs": [o.name for o in ort_session.get_outputs()],
                }
            input_name = self._session_io_name_cache[ort_session]["input"]
            output_names = self._session_io_name_cache[ort_session]["outputs"]

        io_binding = ort_session.io_binding()
        io_binding.bind_input(
            name=input_name,
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=img.size(),
            buffer_ptr=img.data_ptr(),
        )

        for name in output_names:
            io_binding.bind_output(
                name,
                self.models_processor.device_type,
                self.models_processor.binding_device_id,
            )

        self._run_model_with_lazy_build_check(arcface_model, ort_session, io_binding)

        return np.array(io_binding.copy_outputs_to_cpu()).flatten(), cropped_image

    def _calc_emap_latent(self, source_embedding: np.ndarray) -> np.ndarray:
        """FS-PERF-05: shared emap-based latent computation extracted from
        calc_inswapper_latent."""
        n_e = source_embedding / l2norm(source_embedding)
        latent = n_e.reshape((1, -1))
        latent = np.dot(latent, self.models_processor.emap)
        latent /= np.linalg.norm(latent)
        return latent

    def _ensure_emap(self) -> bool:
        """Ensures emap is loaded; returns True if available, False otherwise."""
        if (
            not hasattr(self.models_processor, "emap")
            or not isinstance(self.models_processor.emap, np.ndarray)
            or self.models_processor.emap.size == 0
        ):
            self.models_processor.load_model("Inswapper128")

        return (
            hasattr(self.models_processor, "emap")
            and isinstance(self.models_processor.emap, np.ndarray)
            and self.models_processor.emap.size > 0
        )

    def calc_inswapper_latent(self, source_embedding: np.ndarray) -> np.ndarray | None:
        if not self._ensure_emap():
            print("[ERROR] Emap could not be loaded for latent calculation.")
            # FS-ROBUST-01: return None so callers can detect and handle the failure
            return None

        return self._calc_emap_latent(source_embedding)

    def calc_swapper_latent_alphaface(
        self, source_embedding: np.ndarray
    ) -> np.ndarray | None:
        """Projects the shared W600K ArcFace embedding into AlphaFace ID space.

        AlphaFace does not embed its projection matrix in the ONNX graph the way
        Inswapper does, so the matrix ships as a repo asset instead of being read
        back from the model. Returns ``None`` on any failure so the caller can
        skip the swap instead of feeding the model garbage.
        """
        if self._alphaface_emap is None:
            emap_path = models_dir / "alphaface" / "emp.npy"
            try:
                emap = np.load(emap_path).astype(np.float32)
            except (OSError, ValueError) as exc:
                print(f"[ERROR] Could not load AlphaFace identity projection: {exc}")
                return None
            if emap.shape != (512, 512):
                print(
                    "[ERROR] AlphaFace identity projection must have shape (512, 512)."
                )
                return None
            self._alphaface_emap = emap

        embedding = np.asarray(source_embedding, dtype=np.float32).reshape(1, -1)
        if embedding.shape[1] != 512:
            print("[ERROR] AlphaFace requires a 512-dimensional ArcFace embedding.")
            return None
        latent = np.dot(embedding, self._alphaface_emap)
        latent_norm = np.linalg.norm(latent)
        if not np.isfinite(latent_norm) or latent_norm <= 1e-12:
            print("[ERROR] AlphaFace produced an invalid identity projection.")
            return None
        return latent / latent_norm

    @torch.no_grad()
    def run_swapper_alphaface(
        self, image: torch.Tensor, embedding: torch.Tensor, output: torch.Tensor
    ) -> None:
        model_name = "AlphaFace"

        model = self._load_swapper_model(model_name)
        if not model:
            # The caller falls back to the unswapped crop when the buffer stays
            # empty, so zero it rather than leaving uninitialised VRAM.
            output.zero_()
            print(
                "[ERROR] AlphaFace model not loaded. Run 'python download_models.py' "
                "to install model_assets/alphaface/alphaface_swapper_fused_norm.onnx."
            )
            return

        image = image.contiguous()
        embedding = embedding.contiguous()
        output = output.contiguous()

        io_binding = model.io_binding()
        io_binding.clear_binding_inputs()
        io_binding.clear_binding_outputs()
        io_binding.bind_input(
            name="target",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 256, 256),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_input(
            name="source_embedding",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 512),
            buffer_ptr=embedding.data_ptr(),
        )
        io_binding.bind_output(
            name="output",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 256, 256),
            buffer_ptr=output.data_ptr(),
        )

        self._run_model_with_lazy_build_check(model_name, model, io_binding)

    @torch.no_grad()
    def run_swapper_alphaface_batched(
        self, images: torch.Tensor, embedding: torch.Tensor, output: torch.Tensor
    ) -> None:
        """Batched AlphaFace inference for sub-pixel 512px phase-shift resolution mode.

        Optimized zero-copy tile execution using a persistent IOBinding instance
        and direct GPU pointer offsets across contiguous sub-pixel phase slices.
        """
        model_name: str = "AlphaFace"
        model = self._load_swapper_model(model_name)
        if not model:
            output.zero_()
            print("[ERROR] AlphaFace model not loaded for batched execution.")
            return

        if not images.is_contiguous():
            images = images.contiguous()
        if not embedding.is_contiguous():
            embedding = embedding.contiguous()
        if not output.is_contiguous():
            output = output.contiguous()

        batch_size: int = images.shape[0]
        device_type: str = self.models_processor.device_type
        device_id: int = self.models_processor.binding_device_id

        io_binding = model.io_binding()

        for idx in range(batch_size):
            img_tile: torch.Tensor = images[idx : idx + 1]
            out_tile: torch.Tensor = output[idx : idx + 1]

            io_binding.clear_binding_inputs()
            io_binding.clear_binding_outputs()

            io_binding.bind_input(
                name="target",
                device_type=device_type,
                device_id=device_id,
                element_type=np.float32,
                shape=(1, 3, 256, 256),
                buffer_ptr=img_tile.data_ptr(),
            )
            io_binding.bind_input(
                name="source_embedding",
                device_type=device_type,
                device_id=device_id,
                element_type=np.float32,
                shape=(1, 512),
                buffer_ptr=embedding.data_ptr(),
            )
            io_binding.bind_output(
                name="output",
                device_type=device_type,
                device_id=device_id,
                element_type=np.float32,
                shape=(1, 3, 256, 256),
                buffer_ptr=out_tile.data_ptr(),
            )

            self._run_model_with_lazy_build_check(model_name, model, io_binding)

    def calc_swapper_latent_hyperswap(
        self, source_embedding: np.ndarray
    ) -> np.ndarray | None:
        """HyperSwap takes the L2-normalised ArcFace embedding directly (no emap)."""
        latent = np.asarray(source_embedding, dtype=np.float32).reshape(1, -1)
        norm = np.linalg.norm(latent)
        if latent.shape[1] != 512 or not np.isfinite(norm) or norm <= 1e-12:
            print("[ERROR] HyperSwap requires a valid 512-dimensional ArcFace embedding.")
            return None
        return latent / norm

    @torch.no_grad()
    def run_swapper_hyperswap(
        self,
        model_name: str,
        images: torch.Tensor,
        embedding: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Runs HyperSwap on N x 3 x 256 x 256 tiles in [0, 1].

        The model works in [-1, 1] and also predicts a face mask; pixels outside
        that mask are taken from the input tile. ``output`` is zeroed on failure.
        """
        model = self._load_swapper_model(model_name)
        if not model:
            output.zero_()
            print(
                f"[ERROR] {model_name} not loaded. Run 'python download_models.py'."
            )
            return

        embedding = embedding.contiguous()
        device_type = self.models_processor.device_type
        device_id = self.models_processor.binding_device_id
        io_binding = model.io_binding()

        for idx in range(images.shape[0]):
            tile = images[idx : idx + 1]
            model_input = tile.mul(2.0).sub_(1.0).contiguous()
            raw = torch.zeros_like(model_input)
            mask = torch.zeros_like(model_input[:, :1]).contiguous()

            io_binding.clear_binding_inputs()
            io_binding.clear_binding_outputs()
            for name, tensor in (("source", embedding), ("target", model_input)):
                io_binding.bind_input(
                    name=name,
                    device_type=device_type,
                    device_id=device_id,
                    element_type=np.float32,
                    shape=tuple(tensor.shape),
                    buffer_ptr=tensor.data_ptr(),
                )
            for name, tensor in (("output", raw), ("mask", mask)):
                io_binding.bind_output(
                    name=name,
                    device_type=device_type,
                    device_id=device_id,
                    element_type=np.float32,
                    shape=tuple(tensor.shape),
                    buffer_ptr=tensor.data_ptr(),
                )
            self._run_model_with_lazy_build_check(model_name, model, io_binding)

            swapped = raw.mul(0.5).add_(0.5).clamp_(0.0, 1.0)
            output[idx : idx + 1] = torch.lerp(tile, swapped, mask.clamp_(0.0, 1.0))

    @torch.no_grad()
    def run_inswapper(
        self, image: torch.Tensor, embedding: torch.Tensor, output: torch.Tensor
    ) -> None:
        model_name = "Inswapper128"

        # ORT-based inference
        model = self._load_swapper_model(model_name)
        if not model:
            print("[ERROR] Inswapper128 model not loaded.")
            return

        # FORCE CONTIGUOUS: Essential safety check.
        # Ensures that the memory pointer passed to TensorRT is valid and linear.
        if not image.is_contiguous():
            image = image.contiguous()
        if not embedding.is_contiguous():
            embedding = embedding.contiguous()
        if not output.is_contiguous():
            output = output.contiguous()

        io_binding = model.io_binding()

        # Clear previous bindings to avoid pointer caching issues
        io_binding.clear_binding_inputs()
        io_binding.clear_binding_outputs()

        io_binding.bind_input(
            name="target",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 128, 128),
            buffer_ptr=image.data_ptr(),
        )
        io_binding.bind_input(
            name="source",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 512),
            buffer_ptr=embedding.data_ptr(),
        )
        io_binding.bind_output(
            name="output",
            device_type=self.models_processor.device_type,
            device_id=self.models_processor.binding_device_id,
            element_type=np.float32,
            shape=(1, 3, 128, 128),
            buffer_ptr=output.data_ptr(),
        )

        # Run the model with lazy build handling
        self._run_model_with_lazy_build_check(model_name, model, io_binding)

    @torch.no_grad()
    def run_inswapper_batched(
        self, images: torch.Tensor, embedding: torch.Tensor, output: torch.Tensor
    ) -> None:
        """Batched InSwapper inference for pixel-shift resolution mode.

        Optimized zero-copy tile execution using a persistent IOBinding instance
        and direct GPU pointer offsets into contiguous memory blocks.
        """
        model_name: str = "Inswapper128"
        model = self._load_swapper_model(model_name)
        if not model:
            print("[ERROR] Inswapper128 model not loaded.")
            return

        # Ensure memory contiguity once outside the tile loop
        if not images.is_contiguous():
            images = images.contiguous()
        if not embedding.is_contiguous():
            embedding = embedding.contiguous()
        if not output.is_contiguous():
            output = output.contiguous()

        batch_size: int = images.shape[0]
        device_type: str = self.models_processor.device_type
        device_id: int = self.models_processor.binding_device_id

        # Reuse a single IOBinding instance across tiles
        io_binding = model.io_binding()

        for idx in range(batch_size):
            img_tile: torch.Tensor = images[idx : idx + 1]
            out_tile: torch.Tensor = output[idx : idx + 1]

            io_binding.clear_binding_inputs()
            io_binding.clear_binding_outputs()

            io_binding.bind_input(
                name="target",
                device_type=device_type,
                device_id=device_id,
                element_type=np.float32,
                shape=(1, 3, 128, 128),
                buffer_ptr=img_tile.data_ptr(),
            )
            io_binding.bind_input(
                name="source",
                device_type=device_type,
                device_id=device_id,
                element_type=np.float32,
                shape=(1, 512),
                buffer_ptr=embedding.data_ptr(),
            )
            io_binding.bind_output(
                name="output",
                device_type=device_type,
                device_id=device_id,
                element_type=np.float32,
                shape=(1, 3, 128, 128),
                buffer_ptr=out_tile.data_ptr(),
            )

            self._run_model_with_lazy_build_check(model_name, model, io_binding)
