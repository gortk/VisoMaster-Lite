from typing import TYPE_CHECKING
import os
from pathlib import Path
import traceback

import numpy as np
import torch
from torchvision.transforms import v2
from PIL import Image

from PySide6 import QtWidgets
import qdarktheme

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow
from app.processors.utils import platform_support
from app.ui.widgets.actions import common_actions as common_widget_actions

#'''
#    Define functions here that has to be executed when value of a control widget (In the settings tab) is changed.
#    The first two parameters should be the MainWindow object and the new value of the control
#'''


def handle_face_detector_tracking_reset(main_window: "MainWindow", value: bool) -> None:
    """Resets the tracker instance when tracking is toggled or media changes."""
    main_window.function_worker.reset_face_tracker()
    # When ByteTrack is disabled, reset its child toggle so it doesn't stay True
    # while hidden (parentToggle mechanism only hides the widget, it doesn't reset the value).
    if not value:
        main_window.control["ShowByteTrackBBoxToggle"] = False
        widget = main_window.parameter_widgets.get("ShowByteTrackBBoxToggle")
        if widget is not None:
            widget.blockSignals(True)
            widget.setChecked(False)
            widget.blockSignals(False)
    common_widget_actions.refresh_frame(main_window)


def clear_gpu_memory(main_window: "MainWindow"):
    main_window.video_processor.stop_processing()
    main_window.swapfacesButton.setChecked(False)
    main_window.editFacesButton.setChecked(False)

    def _worker():
        main_window.function_worker.clear_gpu_memory()
        from app.processors.mouth_action_detector import MouthActionDetector
        MouthActionDetector.unload()

        control = main_window.control
        denoiser_on = (
            control.get("DenoiserUNetEnableBeforeRestorersToggle", False)
            or control.get("DenoiserAfterFirstRestorerToggle", False)
            or control.get("DenoiserAfterRestorersToggle", False)
        )
        if denoiser_on and hasattr(main_window, "target_faces") and main_window.target_faces:
            for target_face in list(main_window.target_faces.values()):
                if hasattr(target_face, "calculate_assigned_input_embedding"):
                    target_face.calculate_assigned_input_embedding()
        return True

    def _finish(_result):
        selected_id = getattr(main_window, "selected_target_face_id", None)
        if selected_id:
            active_face = main_window.target_faces.get(selected_id)
            if active_face and hasattr(active_face, "assigned_kv_map"):
                main_window.current_kv_tensors_map = active_face.assigned_kv_map
        common_widget_actions.update_gpu_memory_progressbar(main_window)
        main_window.videoSeekSlider.update()
        common_widget_actions.refresh_frame(main_window)

    def _err(exc):
        print(f"[ERROR] clear_gpu_memory: {exc}")
        traceback.print_exc()

    main_window.ui_task_runner.submit(_worker, on_done=_finish, on_err=_err)


def change_execution_provider(
    main_window: "MainWindow",
    new_provider: str | None = None,
    on_done=None,
) -> None:
    """Switch the execution provider. ``on_done`` (optional) is called without
    arguments once the switch finished, or immediately when nothing had to change."""

    supported = platform_support.available_execution_providers()
    fallback = platform_support.default_execution_provider()

    if new_provider is None:
        new_provider = str(
            main_window.control.get("ProvidersPrioritySelection", fallback)
        )

    # TensorRT and TensorRT-Engine resolve to the same provider internally
    # (see ModelsProcessor.update_provider_configuration). Treat them as equal
    # so a workspace saved with one does not trigger a full pipeline teardown
    # when the app is running on the other.
    def _normalize(name: str) -> str:
        return "TensorRT" if name in ("TensorRT", "TensorRT-Engine") else name

    if _normalize(new_provider) == _normalize(
        main_window.models_processor.provider_name
    ):
        if on_done is not None:
            on_done()
        return

    if new_provider not in supported:
        print(
            f"[WARN] Execution provider '{new_provider}' is not available on this "
            f"machine. Falling back to '{fallback}'."
        )
        new_provider = fallback
        main_window.control["ProvidersPrioritySelection"] = new_provider
        provider_widget = main_window.parameter_widgets.get(
            "ProvidersPrioritySelection"
        )
        if provider_widget and hasattr(provider_widget, "setCurrentText"):
            provider_widget.setCurrentText(new_provider)

    provider_widget = main_window.parameter_widgets.get("ProvidersPrioritySelection")
    if provider_widget is not None:
        provider_widget.setEnabled(False)

    # GUI thread: stop playback BEFORE dispatching the worker.
    # stop_processing() starts/stops QTimers and touches widgets, so it must
    # not run on the worker.
    try:
        main_window.video_processor.stop_processing()
    except Exception as e:
        print(f"[WARN] stop_processing before provider change: {e}")

    def _worker():
        main_window.function_worker.switch_providers_priority(new_provider)
        return new_provider

    def _finish(_result):
        if provider_widget is not None:
            try:
                provider_widget.setEnabled(True)
            except RuntimeError:
                pass
        clear_gpu_memory(main_window)
        if on_done is not None:
            on_done()

    def _err(exc):
        print(f"[ERROR] change_execution_provider: {exc}")
        traceback.print_exc()
        if provider_widget is not None:
            try:
                provider_widget.setEnabled(True)
            except RuntimeError:
                pass
        if on_done is not None:
            on_done()

    main_window.ui_task_runner.submit(_worker, on_done=_finish, on_err=_err)


def change_threads_number(main_window: "MainWindow", new_threads_number: int) -> None:
    main_window.video_processor.set_number_of_threads(new_threads_number)
    platform_support.empty_cache()
    common_widget_actions.update_gpu_memory_progressbar(main_window)


def change_theme(main_window: "MainWindow", new_theme):
    def get_style_data(filename, theme="dark", custom_colors=None):
        custom_colors = custom_colors or {"primary": "#5b4bd6"}
        styles_dir = Path(__file__).resolve().parent.parent.parent / "styles"
        with open(styles_dir / filename, "r") as f:  # pylint: disable=unspecified-encoding
            _style = f.read()
            _style = (
                qdarktheme.load_stylesheet(theme=theme, custom_colors=custom_colors)
                + "\n"
                + _style
            )
        return _style

    app = QtWidgets.QApplication.instance()

    _style = ""
    if new_theme == "Glass Studio":
        _style = get_style_data(
            "glass_studio.qss",
            "dark",
            {"primary": "#d0bcff"},
        )
    elif new_theme == "Dark":
        _style = get_style_data(
            "dark_styles.qss",
            "dark",
        )
    elif new_theme == "Light":
        _style = get_style_data(
            "light_styles.qss",
            "light",
        )
    elif new_theme == "Dark-Blue":
        _style = get_style_data(
            "dark_blue.qss",
            "dark",
        )
    elif new_theme == "True-Dark":
        _style = get_style_data("true_dark.qss", "dark")
    elif new_theme == "OLED-Black":
        _style = get_style_data("oled_black.qss", "dark")
    elif new_theme == "Windows11-Dark":
        _style = get_style_data(
            "windows11_dark.qss",
            "dark",
            {"primary": "#4cc2ff"},
        )
    elif new_theme == "Solarized-Dark":
        _style = get_style_data("solarized_dark.qss", "dark")
    elif new_theme == "Solarized-Light":
        _style = get_style_data("solarized_light.qss", "light")
    elif new_theme == "Dracula":
        _style = get_style_data("dracula.qss", "dark")
    elif new_theme == "Nord":
        _style = get_style_data("nord.qss", "dark")
    elif new_theme == "Gruvbox":
        _style = get_style_data("gruvbox.qss", "dark")
    elif new_theme == "Monokai":
        _style = get_style_data("monokai.qss", "dark")

    app.setStyleSheet(_style)
    main_window._vram_high_style_active = None
    common_widget_actions.update_gpu_memory_progressbar(main_window)
    main_window.update()


def enable_virtualcam(main_window: "MainWindow", backend):
    # Only attempt to enable if the main toggle is actually checked
    if main_window.control.get("SendVirtCamFramesEnableToggle", False):
        print("[INFO] Backend: ", backend)
        main_window.video_processor.enable_virtualcam(backend=backend)


def handle_denoiser_state_change(
    main_window: "MainWindow",
    new_value_of_toggle_that_just_changed: bool,
    control_name_that_changed: str,
) -> None:
    """
    Manages unloading of denoiser models (UNet, VAEs, KV Extractor) based on the
    overall state of all denoiser UI toggles. Models are lazy-loaded by the inference
    pipeline and unloaded here when ALL passes are disabled.
    """

    # 1. Get the current state of all relevant toggles from the UI's control dictionary.
    old_before_enabled = main_window.control.get(
        "DenoiserUNetEnableBeforeRestorersToggle", False
    )
    old_after_first_enabled = main_window.control.get(
        "DenoiserAfterFirstRestorerToggle", False
    )
    old_after_enabled = main_window.control.get("DenoiserAfterRestorersToggle", False)
    old_exclusive_path_enabled = main_window.control.get(
        "UseReferenceExclusivePathToggle", False
    )

    # 2. Determine the *new* state of all toggles by applying the incoming change.
    is_now_before_enabled = (
        new_value_of_toggle_that_just_changed
        if control_name_that_changed == "DenoiserUNetEnableBeforeRestorersToggle"
        else old_before_enabled
    )
    is_now_after_first_enabled = (
        new_value_of_toggle_that_just_changed
        if control_name_that_changed == "DenoiserAfterFirstRestorerToggle"
        else old_after_first_enabled
    )
    is_now_after_enabled = (
        new_value_of_toggle_that_just_changed
        if control_name_that_changed == "DenoiserAfterRestorersToggle"
        else old_after_enabled
    )

    # state of the exclusive path toggle is now determined
    is_now_exclusive_path_enabled = (
        new_value_of_toggle_that_just_changed
        if control_name_that_changed == "UseReferenceExclusivePathToggle"
        else old_exclusive_path_enabled
    )

    # 3. Determine if ANY denoiser pass will be active after this change.
    any_denoiser_will_be_active = (
        is_now_before_enabled or is_now_after_first_enabled or is_now_after_enabled
    )

    # 4. Handle Unloads based on the correct final state.
    if any_denoiser_will_be_active:
        print(
            "[INFO] At least one denoiser pass is active. Models will be lazy-loaded on demand."
        )
        # We do NOT eagerly load the UNet/VAEs here.
        # FaceDenoiser.apply_denoiser_unet() handles JIT loading securely.

        if not is_now_exclusive_path_enabled:
            print(
                "[INFO] Exclusive path is inactive. Ensuring KV Extractor is unloaded."
            )
            main_window.function_worker.unload_denoiser_kv_extractor()
        # Prewarm the KV extractor off the GUI thread so the first face
        # assignment does not freeze the UI loading two PyTorch checkpoints.
        def _prewarm_kv_extractor():
            try:
                main_window.function_worker.face_denoiser.ensure_kv_extractor_loaded()
            except Exception as e:
                print(f"[WARN] KV Extractor prewarm failed: {e}")

        main_window.ui_task_runner.submit(_prewarm_kv_extractor)
    else:
        # If NO denoiser pass will be active, aggressively free VRAM.
        print(
            "[INFO] All denoiser passes are inactive. Unloading all denoiser-related models."
        )
        main_window.function_worker.unload_denoiser_models()
        main_window.function_worker.unload_denoiser_kv_extractor()

    # 5. Update UI visibility for the specific pass that was just toggled.
    pass_suffix_to_update = None
    if control_name_that_changed == "DenoiserUNetEnableBeforeRestorersToggle":
        pass_suffix_to_update = "Before"
    elif control_name_that_changed == "DenoiserAfterFirstRestorerToggle":
        pass_suffix_to_update = "AfterFirst"
    elif control_name_that_changed == "DenoiserAfterRestorersToggle":
        pass_suffix_to_update = "After"

    if pass_suffix_to_update:
        mode_combo_name = f"DenoiserModeSelection{pass_suffix_to_update}"
        mode_combo_widget = main_window.parameter_widgets.get(mode_combo_name)
        if mode_combo_widget:
            current_mode_text = mode_combo_widget.currentText()
            main_window.update_denoiser_controls_visibility_for_pass(
                pass_suffix_to_update, current_mode_text
            )

    common_widget_actions.update_gpu_memory_progressbar(main_window)
    # Frame refresh is handled by common_actions.update_control after this function returns.


def handle_average_kv_toggle_change(
    main_window: "MainWindow", new_value: bool, control_name: str
) -> None:
    """
    Dynamically handles the Average K/V toggle state change.

    Why: Synchronizes the main UI control dictionary before triggering VRAM tensor recalculations.
    If we do not explicitly set the control value here, the downstream `calculate_assigned_input_embedding`
    will read the out-of-sync previous state, causing inverted logic (ON triggers Concatenation, OFF triggers Averaging).
    """
    main_window.control[control_name] = new_value
    cache = getattr(main_window, "_kv_merge_cache", None)
    if cache is not None:
        cache.clear()
    if hasattr(main_window, "target_faces") and main_window.target_faces:
        for target_face in main_window.target_faces.values():
            # Clear the downstream combined VRAM maps
            if hasattr(target_face, "assigned_kv_map"):
                target_face.assigned_kv_map = None
            if hasattr(target_face, "aged_kv_map"):
                target_face.aged_kv_map = None

            # Re-run the lightweight tensor merge (mean/cat) using the fresh toggle state
            if hasattr(target_face, "calculate_assigned_input_embedding"):
                target_face.calculate_assigned_input_embedding()

    # 3. UPDATE ACTIVE CONTEXT POINTER
    selected_id = getattr(main_window, "selected_target_face_id", None)
    if selected_id and hasattr(main_window, "target_faces"):
        active_face = main_window.target_faces.get(selected_id)
        if active_face and hasattr(active_face, "assigned_kv_map"):
            main_window.current_kv_tensors_map = active_face.assigned_kv_map

    # 4. DISPATCH UI THREAD RENDER
    common_widget_actions.refresh_frame(main_window)


def handle_face_mask_state_change(
    main_window: "MainWindow", new_value: bool, control_name: str
):
    """Loads or unloads a specific face mask model based on its toggle state."""
    model_map = {
        "OccluderEnableToggle": "Occluder",
        "DFLXSegEnableToggle": "XSeg3"
        if main_window.current_widget_parameters.get("XSegModelSelection") == "XSeg 3"
        else "XSeg",
        "FaceParserEnableToggle": "FaceParser",
        "HairCleanupEnableToggle": "FaceParser",
    }
    model_to_change = model_map.get(control_name)
    if not model_to_change:
        return

    if new_value:
        main_window.models_processor.load_model(model_to_change)
    else:
        if not main_window.models_processor.is_model_active_in_ui(model_to_change):
            main_window.models_processor.unload_model(model_to_change)

    common_widget_actions.update_gpu_memory_progressbar(main_window)


def handle_xseg_model_selection_change(
    main_window: "MainWindow", new_value: str, control_name: str
):
    """Swaps the loaded XSeg model when the selection changes."""
    new_name, old_name = (
        ("XSeg3", "XSeg") if new_value == "XSeg 3" else ("XSeg", "XSeg3")
    )
    models_processor = main_window.models_processor
    if not models_processor.is_model_active_in_ui(old_name):
        models_processor.unload_model(old_name)
    if main_window.current_widget_parameters.get("DFLXSegEnableToggle", False):
        models_processor.load_model(new_name)
    common_widget_actions.update_gpu_memory_progressbar(main_window)


def handle_restorer_state_change(
    main_window: "MainWindow", new_value: bool, control_name: str
) -> None:
    """Loads or unloads a specific face restorer model based on its toggle state."""
    params = main_window.current_widget_parameters
    model_map = main_window.function_worker.face_restorers.model_map
    face_restorers_manager = main_window.function_worker.face_restorers

    model_type_key = None
    active_model_attr = None
    other_active_model_attr = None

    if control_name == "FaceRestorerEnableToggle":
        model_type_key = "FaceRestorerTypeSelection"
        active_model_attr = "active_model_slot1"
        other_active_model_attr = "active_model_slot2"
    elif control_name == "FaceRestorerEnable2Toggle":
        model_type_key = "FaceRestorerType2Selection"
        active_model_attr = "active_model_slot2"
        other_active_model_attr = "active_model_slot1"

    if not model_type_key:
        return

    model_type = params.get(model_type_key)
    model_to_change = model_map.get(model_type)

    if model_to_change:
        if new_value:
            other_model = (
                getattr(face_restorers_manager, other_active_model_attr, None)
                if other_active_model_attr
                else None
            )
            if model_to_change == other_model:
                print(
                    f"[WARN] Model '{model_to_change}' is already loaded by the other restorer slot. Skipping redundant load."
                )
            else:
                main_window.models_processor.load_model(model_to_change)

            if active_model_attr:
                setattr(
                    face_restorers_manager,
                    active_model_attr,
                    model_to_change,
                )
        else:
            other_model = (
                getattr(face_restorers_manager, other_active_model_attr, None)
                if other_active_model_attr
                else None
            )
            if (
                model_to_change != other_model
                and not face_restorers_manager.is_model_used_by_extra_slots(
                    model_to_change
                )
            ):
                main_window.models_processor.unload_model(model_to_change)
            else:
                print(
                    f"[WARN] Model '{model_to_change}' is still in use by the other restorer slot. Skipping unload."
                )
            if active_model_attr:
                setattr(face_restorers_manager, active_model_attr, None)

    common_widget_actions.update_gpu_memory_progressbar(main_window)


def handle_model_selection_change(
    main_window: "MainWindow", new_model_type: str, control_name: str
) -> None:
    """Unloads the old model and loads the new one when a selection dropdown changes."""
    params = main_window.current_widget_parameters
    model_map = main_window.function_worker.face_restorers.model_map
    face_restorers_manager = main_window.function_worker.face_restorers

    is_enabled = False
    active_model_attr = None
    old_model_name = None
    other_active_model_attr = None

    if control_name == "FaceRestorerTypeSelection":
        is_enabled = params.get("FaceRestorerEnableToggle", False)
        active_model_attr = "active_model_slot1"
        old_model_name = face_restorers_manager.active_model_slot1
        other_active_model_attr = "active_model_slot2"
    elif control_name == "FaceRestorerType2Selection":
        is_enabled = params.get("FaceRestorerEnable2Toggle", False)
        active_model_attr = "active_model_slot2"
        old_model_name = face_restorers_manager.active_model_slot2
        other_active_model_attr = "active_model_slot1"

    new_model_name = model_map.get(new_model_type)

    other_model = (
        getattr(face_restorers_manager, other_active_model_attr, None)
        if other_active_model_attr
        else None
    )

    if (
        old_model_name
        and old_model_name != new_model_name
        and old_model_name != other_model
        and not face_restorers_manager.is_model_used_by_extra_slots(old_model_name)
    ):
        main_window.models_processor.unload_model(old_model_name)

    if is_enabled and new_model_name:
        if new_model_name != other_model:
            main_window.models_processor.load_model(new_model_name)
        else:
            print(
                f"[WARN] Model '{new_model_name}' is already loaded by the other restorer slot. Skipping redundant load."
            )

        if active_model_attr:
            setattr(
                face_restorers_manager,
                active_model_attr,
                new_model_name,
            )
    elif active_model_attr:
        setattr(face_restorers_manager, active_model_attr, None)

    common_widget_actions.update_gpu_memory_progressbar(main_window)


def handle_face_detailer_change(main_window: "MainWindow", new_value, control_name: str):
    """Release the detailer slot when disabled or its model selection changes."""
    from app.processors.face_detailer import DETAILER_RESTORER_SLOT_ID

    # update_control invokes callbacks before storing the new value. Model liveness
    # checks must see the new selection before deciding which sessions to release.
    main_window.control[control_name] = new_value
    main_window.function_worker.face_restorers.release_extra_slot(
        DETAILER_RESTORER_SLOT_ID
    )
    main_window.models_processor.purge_unused_restorers()
    common_widget_actions.update_gpu_memory_progressbar(main_window)


def handle_landmark_state_change(
    main_window: "MainWindow", new_value: bool, control_name: str
) -> None:
    """Loads/Unloads landmark models when the main toggle is changed."""
    models_processor = main_window.models_processor
    function_worker = main_window.function_worker
    landmark_detectors = function_worker.face_landmark_detectors

    if not new_value:
        # Toggle is OFF: Unload all landmark models EXCEPT essential ones (like 203)
        print(
            "[INFO] Landmark detection disabled. Unloading non-essential landmark models."
        )
        landmark_detectors.unload_models(keep_essential=True)

        # Clear the state variable, *unless* the current model is the essential one
        MODEL_203_NAME = "FaceLandmark203"
        if landmark_detectors.current_landmark_model_name != MODEL_203_NAME:
            landmark_detectors.current_landmark_model_name = None
    else:
        # Toggle is ON: Load the currently selected model from the dropdown
        from app.processors.models_data import landmark_model_mapping

        current_selection = main_window.control.get(
            "LandmarkDetectModelSelection", "203"
        )
        model_to_load = landmark_model_mapping.get(str(current_selection))

        if model_to_load:
            print(
                f"[INFO] Landmark detection enabled. Loading selected model: {model_to_load}"
            )
            models_processor.load_model(model_to_load)
            with landmark_detectors._cache_lock:
                landmark_detectors.active_landmark_models.add(model_to_load)
            landmark_detectors.current_landmark_model_name = model_to_load
    common_widget_actions.update_gpu_memory_progressbar(main_window)

def handle_landmark_model_selection_change(
    main_window: "MainWindow", new_detect_mode: str, control_name: str
) -> None:
    """Unloads the old landmark model and loads the new one."""
    from app.processors.models_data import landmark_model_mapping

    is_enabled = main_window.control.get("LandmarkDetectToggle", False)
    new_model_name = landmark_model_mapping.get(new_detect_mode)

    if not new_model_name:
        return  # Invalid selection

    models_processor = main_window.models_processor
    function_worker = main_window.function_worker
    landmark_detectors = function_worker.face_landmark_detectors

    old_model_name = landmark_detectors.current_landmark_model_name

    # Special case: Model 203 is used by Face Editor/Expression Restorer
    MODEL_203_NAME = "FaceLandmark203"

    # Unload the old model, IF it's different, AND it's not model 203
    if (
        old_model_name
        and old_model_name != new_model_name
        and old_model_name != MODEL_203_NAME
    ):
        print(f"[INFO] Unloading previously selected landmark model: {old_model_name}")
        models_processor.unload_model(old_model_name)
        # We also need to remove it from the active_landmark_models set
        with landmark_detectors._cache_lock:
            landmark_detectors.active_landmark_models.discard(old_model_name)

    # If the main toggle is enabled, load the new model
    if is_enabled:
        print(f"[INFO] Loading selected landmark model: {new_model_name}")
        models_processor.load_model(new_model_name)
        with landmark_detectors._cache_lock:
            landmark_detectors.active_landmark_models.add(new_model_name)

    # Update the state variable to remember the new model
    landmark_detectors.current_landmark_model_name = new_model_name
    common_widget_actions.update_gpu_memory_progressbar(main_window)

def handle_frame_enhancer_state_change(
    main_window: "MainWindow", new_value: bool, control_name: str
) -> None:
    """Loads or unloads the currently selected frame enhancer model."""
    frame_enhancers = main_window.function_worker.frame_enhancers

    if new_value:
        # Get the currently selected enhancer type from the UI controls
        enhancer_type = main_window.control.get("FrameEnhancerTypeSelection")
        if enhancer_type:
            model_to_load = frame_enhancers.model_map.get(enhancer_type)
            if model_to_load:
                # Load only the selected model
                main_window.models_processor.load_model(model_to_load)
                frame_enhancers.current_enhancer_model = model_to_load
    else:
        # Unload the currently active model
        frame_enhancers.unload_models()
    common_widget_actions.update_gpu_memory_progressbar(main_window)

def handle_enhancer_model_selection_change(
    main_window: "MainWindow", new_enhancer_type: str, control_name: str
) -> None:
    """Unloads the old enhancer model and loads the new one when the selection changes."""
    frame_enhancers = main_window.function_worker.frame_enhancers
    is_enabled = main_window.control.get("FrameEnhancerEnableToggle", False)

    # Get the actual ONNX model name from the user-friendly type
    new_model_name = frame_enhancers.model_map.get(new_enhancer_type)
    old_model_name = frame_enhancers.current_enhancer_model

    # Unload the old model if it's different from the new one
    if old_model_name and old_model_name != new_model_name:
        main_window.models_processor.unload_model(old_model_name)

    # If the enhancer is enabled, load the new model
    if is_enabled and new_model_name:
        main_window.models_processor.load_model(new_model_name)
        frame_enhancers.current_enhancer_model = new_model_name
    else:
        # If disabled, just ensure the current model is cleared
        frame_enhancers.current_enhancer_model = new_model_name
    common_widget_actions.update_gpu_memory_progressbar(main_window)

def _check_and_manage_face_editor_models(main_window: "MainWindow") -> None:
    """Frees LivePortrait / PerformRecast models that nothing needs any more.

    Each back-end is released independently, using the live UI state (which
    honours the Edit Faces button). The old all-or-nothing check kept the
    Face Editor models in VRAM whenever the Expression Restorer was on, even
    with Edit Faces switched off.
    """
    _purge_inactive_expression_backend(main_window)


def handle_face_editor_button_click(main_window: "MainWindow"):
    """Called when the 'Edit Faces' button is clicked."""
    # This function is called by the button click signal.
    # We just need to check the overall state.
    _check_and_manage_face_editor_models(main_window)


def handle_face_editor_enable_toggle_change(
    main_window: "MainWindow", new_value: bool, control_name: str
):
    """Called when the 'FaceEditorEnableToggle' parameter changes.

    Turning this off (independent of the editFacesButton click) can drop
    LivePortrait to fully inactive; re-run the shared check so the models
    get unloaded in that case instead of only on the button click.
    """
    _check_and_manage_face_editor_models(main_window)


def handle_face_expression_toggle_change(
    main_window: "MainWindow", new_value: bool, control_name: str
):
    """Called when the 'FaceExpressionEnableBothToggle' parameter changes."""
    # This function is called by the parameter change.
    # We just need to check the overall state.
    _check_and_manage_face_editor_models(main_window)


def _purge_inactive_expression_backend(main_window: "MainWindow") -> None:
    """Releases the models of the Expression Restorer back-end no face uses anymore.

    The restorer has two back-ends chosen per face: LivePortrait (Simple/Advanced)
    and PerformRecast (Recast). After switching modes the other back-end's models
    would otherwise stay in VRAM for the rest of the session. A back-end is only
    released when none of its models is still needed by any face or by another
    feature (LivePortrait is also used by Face Editor, Auto Mouth and makeups).
    """
    if getattr(main_window, "_face_editor_unload_in_flight", False):
        return
    if getattr(main_window, "_expression_backend_unload_in_flight", False):
        return

    models_processor = main_window.models_processor
    function_worker = main_window.function_worker

    recast_names = list(function_worker.perform_recast.model_group)
    lp_names = [
        name
        for names in function_worker.face_editors.editor_models.values()
        for name in names
    ]

    recast_loaded = any(models_processor.models.get(n) is not None for n in recast_names)
    lp_loaded = any(models_processor.models.get(n) is not None for n in lp_names)

    drop_recast = recast_loaded and not any(
        models_processor.is_model_active_in_ui(n) for n in recast_names
    )
    drop_lp = lp_loaded and not any(
        models_processor.is_model_active_in_ui(n) for n in lp_names
    )
    print(
        "[INFO] Editor-model check: "
        f"swap={main_window.swapfacesButton.isChecked()} "
        f"edit={main_window.editFacesButton.isChecked()} "
        f"recast_loaded={recast_loaded} (drop={drop_recast}) "
        f"lp_loaded={lp_loaded} (drop={drop_lp}) "
        f"keep_alive={main_window.control.get('KeepModelsAliveToggle', False)} "
        f"playing={getattr(main_window.video_processor, 'processing', False)}"
    )
    if not (drop_recast or drop_lp):
        return

    main_window._expression_backend_unload_in_flight = True

    def _worker():
        if drop_lp:
            function_worker.unload_face_editor_models()
        if drop_recast:
            function_worker.unload_perform_recast_models()
        return True

    def _finish(_result):
        main_window._expression_backend_unload_in_flight = False
        common_widget_actions.update_gpu_memory_progressbar(main_window)

    def _err(exc):
        main_window._expression_backend_unload_in_flight = False
        print(f"[ERROR] unload expression back-end models: {exc}")

        traceback.print_exc()
        common_widget_actions.update_gpu_memory_progressbar(main_window)

    main_window.ui_task_runner.submit(_worker, on_done=_finish, on_err=_err)


def handle_face_expression_mode_change(
    main_window: "MainWindow", new_value: str, control_name: str
):
    """Called when 'FaceExpressionModeSelection' changes (Simple/Advanced <-> Recast).

    Keeps the existing overall-state check and additionally frees the models of the
    back-end that is no longer selected on any face.
    """
    _check_and_manage_face_editor_models(main_window)
    _purge_inactive_expression_backend(main_window)


def _set_parameter_toggle_state(
    main_window: "MainWindow", parameter_name: str, value: bool
) -> bool:
    widget = main_window.parameter_widgets.get(parameter_name)
    if widget is None or widget.isChecked() == value:
        return False

    widget.blockSignals(True)
    widget.setChecked(value)
    widget.blockSignals(False)

    common_widget_actions.update_parameter(
        main_window,
        parameter_name,
        value,
        enable_refresh_frame=False,
    )
    common_widget_actions.show_hide_related_widgets(
        main_window,
        widget,
        parameter_name,
    )
    return True


def handle_face_expression_eye_blend_toggle(
    main_window: "MainWindow", new_value: bool, control_name: str
) -> None:
    """
    Keeps the Relative Lids + Retargeted Gaze eye mode in a valid state.

    - Enabling the combined eye mode auto-enables Relative Position and
      Retargeting Eyes.
    - Disabling either dependency auto-disables the combined eye mode.
    """
    stable_toggle = "FaceExpressionStableGazeEyesToggle"
    relative_toggle = "FaceExpressionRelativeEyesToggle"
    retarget_toggle = "FaceExpressionRetargetingEyesBothEnableToggle"
    changed_dependency_state = False

    if control_name == stable_toggle and new_value:
        changed_dependency_state |= _set_parameter_toggle_state(
            main_window, relative_toggle, True
        )
        changed_dependency_state |= _set_parameter_toggle_state(
            main_window, retarget_toggle, True
        )
    elif control_name in {relative_toggle, retarget_toggle} and not new_value:
        changed_dependency_state |= _set_parameter_toggle_state(
            main_window, stable_toggle, False
        )

    if changed_dependency_state:
        common_widget_actions.refresh_frame(main_window)


def apply_face_reaging(main_window: "MainWindow", *_args) -> None:
    if not main_window.swapfacesButton.isChecked():
        return

    target_face = main_window.cur_selected_target_face_button
    if target_face is None:
        return

    face_id = target_face.face_id
    params = main_window.parameters.get(face_id, {})

    if not params.get("FaceReagingEnableToggle", False):
        return

    if not target_face.assigned_input_faces:
        print("[WARN] apply_face_reaging: No input face assigned to the selected target face.")
        return

    source_age = int(params.get("FaceReagingSourceAgeSlider", 25))
    target_age_val = int(params.get("FaceReagingTargetAgeSlider", 70))

    first_input_id = list(target_face.assigned_input_faces.keys())[0]
    input_face_button = main_window.input_faces.get(first_input_id)
    if input_face_button is None:
        print("[WARN] apply_face_reaging: Input face button not found.")
        return

    cropped_face_bgr = input_face_button.cropped_face
    if cropped_face_bgr is None or cropped_face_bgr.size == 0:
        print("[WARN] apply_face_reaging: Input face has no cropped image.")
        return

    def _worker():
        from app.processors.models_data import arcface_mapping_model_dict

        models_processor = main_window.models_processor
        function_worker = main_window.function_worker

        face_rgb_np = np.ascontiguousarray(cropped_face_bgr[..., ::-1])
        face_chw = torch.from_numpy(face_rgb_np).permute(2, 0, 1)
        if face_chw.shape[1] != 512 or face_chw.shape[2] != 512:
            face_chw = v2.Resize((512, 512), antialias=False)(face_chw)

        aged_chw = function_worker.apply_reaging(face_chw, source_age, target_age_val)
        aged_chw_dev = aged_chw.to(models_processor.device)

        h, w = aged_chw.shape[1], aged_chw.shape[2]
        approx_kps_5 = np.array([
            [w * 0.3, h * 0.40],
            [w * 0.7, h * 0.40],
            [w * 0.5, h * 0.55],
            [w * 0.35, h * 0.70],
            [w * 0.65, h * 0.70],
        ], dtype=np.float32)

        _valid_arcface_models = set(arcface_mapping_model_dict.values())
        _assigned = target_face.assigned_input_embedding
        models_to_compute = (
            (set(_assigned.keys()) & _valid_arcface_models) if _assigned else set()
        )
        if not models_to_compute:
            models_to_compute = _valid_arcface_models

        aged_embeddings = {}
        for arcface_model in models_to_compute:
            try:
                embedding, _ = function_worker.run_recognize_direct(
                    aged_chw_dev, approx_kps_5, "Auto", arcface_model
                )
                if embedding is not None and embedding.size > 0:
                    aged_embeddings[arcface_model] = embedding
            except Exception as e_emb:
                print(f"[WARN] apply_face_reaging: embedding for '{arcface_model}' failed: {e_emb}")

        aged_kv_map = None
        control = main_window.control
        denoiser_on = (
            control.get("DenoiserUNetEnableBeforeRestorersToggle", False)
            or control.get("DenoiserAfterFirstRestorerToggle", False)
            or control.get("DenoiserAfterRestorersToggle", False)
        )
        if denoiser_on:
            try:
                aged_hwc = aged_chw.permute(1, 2, 0).cpu().numpy()
                pil_img = Image.fromarray(aged_hwc)
                with function_worker.denoiser_kv_extraction_lock:
                    aged_kv_map = function_worker.get_kv_map_for_face(pil_img)
            except Exception as e_kv:
                print(f"[ERROR] apply_face_reaging: KV map extraction failed: {e_kv}")
                traceback.print_exc()
                aged_kv_map = None

        return aged_embeddings, aged_kv_map

    def _finish(result):
        aged_embeddings, aged_kv_map = result
        target_face.aged_input_embedding = aged_embeddings
        target_face.aged_kv_map = aged_kv_map
        print(
            f"[INFO] apply_face_reaging: Applied (source={source_age}, target={target_age_val}) "
            f"for face {face_id}. Embeddings computed for: {list(aged_embeddings.keys())}"
        )
        common_widget_actions.refresh_frame(main_window)

    def _err(exc):
        print(f"[ERROR] apply_face_reaging: {exc}")
        traceback.print_exc()

    main_window.ui_task_runner.submit(_worker, on_done=_finish, on_err=_err)


def update_video_slider_step(main_window: "MainWindow", new_step) -> None:
    """Updates the video slider step size dynamically from the settings slider."""
    if hasattr(main_window, "videoSeekSlider"):
        step_val = int(new_step)
        main_window.videoSeekSlider.setSingleStep(step_val)
        main_window.videoSeekSlider.setPageStep(step_val)


def handle_face_reaging_toggle_change(
    main_window: "MainWindow", new_value: bool
) -> None:
    """Clear aged embedding/KV map when Face Re-Aging toggle is disabled.

    When the toggle is turned off the original (non-aged) embedding and KV map
    should be used immediately, so we wipe the cached aged data and refresh.
    """
    if new_value:
        # Toggle just enabled — user still needs to press Apply, nothing to clear.
        return
    target_face = main_window.cur_selected_target_face_button
    if target_face is None:
        return
    target_face.aged_input_embedding = {}
    target_face.aged_kv_map = None
    common_widget_actions.refresh_frame(main_window)


def handle_auto_mouth_toggle(main_window: "MainWindow", new_value: bool) -> None:
    """Called when AutoMouthExpressionEnableToggle changes.

    When enabled, prints a one-time status message.  The actual detection model
    is loaded lazily on the first processed frame.  When disabled, the detector
    (and its VRAM/RAM footprint) is released immediately rather than waiting for
    a full VRAM clear.
    """
    from app.processors.mouth_action_detector import MouthActionDetector

    if not new_value:
        MouthActionDetector.unload()
        print("[INFO] Auto Mouth Expression disabled. Mouth action detector unloaded.")
        common_widget_actions.update_gpu_memory_progressbar(main_window)
        return

    detector = MouthActionDetector.ensure_loaded_async(main_window)
    if detector.available:
        print("[INFO] Auto Mouth Expression enabled. Mouth action detector ready.")
    else:
        print(
            "[INFO] Auto Mouth Expression enabled. "
            "Loading mouth action detector in background..."
        )


_KPS_AUTO_SLIDERS = ("KpsXSlider", "KpsYSlider", "KpsScaleSlider")


def show_kps_auto_values(
    main_window: "MainWindow", face_id: str, x: int, y: int, scale: int
) -> None:
    """Display the automatically computed Keypoints X/Y/Scale in the (greyed-out) sliders.

    Runs on the GUI thread (queued signal from the frame workers). Only the display is
    changed: the stored manual parameter values are left untouched, so they come back
    when the automatic mode is switched off.
    """
    if str(face_id) != str(main_window.selected_target_face_id):
        return
    toggle = main_window.parameter_widgets.get("KpsAutoScaleEnableToggle")
    if toggle is None or not toggle.isChecked():
        return

    for slider_name, value in zip(_KPS_AUTO_SLIDERS, (x, y, scale)):
        slider = main_window.parameter_widgets.get(slider_name)
        if slider is not None and slider.value() != value:
            slider.setValue(value)


def sync_kps_auto_scale_state(main_window: "MainWindow") -> None:
    """Re-apply the grey-out state of the Keypoints sliders from the toggle's current value.

    Toggle exec functions only run when a value *changes*, so they are skipped when a
    saved session, workspace, preset or another target face is loaded with the toggle
    already on. Call this after widget values are loaded to cover those cases.
    """
    toggle = main_window.parameter_widgets.get("KpsAutoScaleEnableToggle")
    if toggle is None:
        return
    try:
        _apply_kps_auto_scale_state(
            main_window, bool(toggle.isChecked()), restore_manual_values=False
        )
    except Exception as e:
        print(f"[WARN] Could not sync Automatic Keypoints Scale state: {e}")


def handle_kps_auto_scale_toggle(main_window: "MainWindow", new_value: bool) -> None:
    """Grey out the manual Keypoints X/Y/Scale sliders while the automatic mode drives them.

    The 203-point landmark model used for the analysis is loaded lazily on the first
    processed frame, so nothing needs to be preloaded here.
    """
    _apply_kps_auto_scale_state(main_window, new_value, restore_manual_values=True)


def _apply_kps_auto_scale_state(
    main_window: "MainWindow", new_value: bool, restore_manual_values: bool
) -> None:
    _set_auto_sliders_state(
        main_window, _KPS_AUTO_SLIDERS, new_value, restore_manual_values
    )


def _set_auto_sliders_state(
    main_window: "MainWindow",
    slider_names: tuple[str, ...],
    new_value: bool,
    restore_manual_values: bool,
) -> None:
    """Enable/grey out the manual sliders that an automatic mode drives."""
    manual_enabled = not bool(new_value)

    face_id = main_window.selected_target_face_id
    stored = main_window.parameters.get(face_id) if face_id else None
    if not stored:
        stored = main_window.current_widget_parameters or {}

    for slider_name in slider_names:
        slider = main_window.parameter_widgets.get(slider_name)
        if slider is None:
            continue

        if manual_enabled and restore_manual_values:
            # Automatic mode switched off: show the user's own manual values again.
            scale = getattr(slider, "scale_factor", 1)
            default = slider.default_value / scale
            value = stored.get(slider_name, default)
            slider.setValue(value if scale != 1 else int(value))

        slider.setEnabled(manual_enabled)
        for attr in (
            "row_widget",
            "label_widget",
            "reset_default_button",
            "line_edit",
        ):
            sub_widget = getattr(slider, attr, None)
            if sub_widget:
                sub_widget.setEnabled(manual_enabled)


_ISO_AUTO_SLIDERS = (
    "ColorNoiseDecimalSlider",
    "ISONoiseChromaSlider",
    "ISONoiseGrainDecimalSlider",
)


def _show_value_only(slider, value) -> None:
    """Move a slider and its text box without touching the stored parameter.

    Signals are blocked so the change is not treated as the user editing the value
    (which would overwrite the manual setting and trigger another frame refresh).
    """
    line_edit = getattr(slider, "line_edit", None)
    slider.blockSignals(True)
    if line_edit is not None:
        line_edit.blockSignals(True)
    try:
        slider.setValue(value)
    finally:
        slider.blockSignals(False)
        if line_edit is not None:
            line_edit.blockSignals(False)


def show_iso_auto_values(
    main_window: "MainWindow",
    face_id: str,
    amount: float,
    chroma: float,
    grain: float,
) -> None:
    """Display the automatically measured ISO noise values in the (greyed-out) sliders.

    Runs on the GUI thread (queued signal from the frame workers). Display only: the
    manual values stay stored and come back when the automatic mode is switched off.
    """
    if str(face_id) != str(main_window.selected_target_face_id):
        return
    toggle = main_window.parameter_widgets.get("ISONoiseAutoEnableToggle")
    if toggle is None or not toggle.isChecked():
        return

    for slider_name, value in zip(_ISO_AUTO_SLIDERS, (amount, chroma, grain)):
        slider = main_window.parameter_widgets.get(slider_name)
        if slider is None:
            continue
        if slider_name == "ISONoiseChromaSlider":
            value = int(round(value))
        if abs(float(slider.value()) - float(value)) > 1e-6:
            _show_value_only(slider, value)


def sync_iso_auto_state(main_window: "MainWindow") -> None:
    """Re-apply the grey-out state of the ISO noise sliders from the toggle's value.

    Needed after loading a workspace, preset or target face with the toggle already
    on, because toggle exec functions only run when the value changes.
    """
    toggle = main_window.parameter_widgets.get("ISONoiseAutoEnableToggle")
    if toggle is None:
        return
    try:
        _set_auto_sliders_state(
            main_window, _ISO_AUTO_SLIDERS, bool(toggle.isChecked()), False
        )
    except Exception as e:
        print(f"[WARN] Could not sync Automatic ISO Noise state: {e}")


# restorer slot -> (Auto Blend Softening toggle, Blend slider it replaces,
#                   Automatic Sharpness toggle, Adjust Sharpness slider it replaces)
_RESTORER_AUTO_BLEND = {
    1: (
        "FaceRestorerAutoEnableToggle",
        "FaceRestorerBlendSlider",
        "FaceRestorerAutoSharpAutoEnableToggle",
        "FaceRestorerAutoSharpAdjustSlider",
    ),
    2: (
        "FaceRestorerAutoEnable2Toggle",
        "FaceRestorerBlend2Slider",
        "FaceRestorerAutoSharpAuto2EnableToggle",
        "FaceRestorerAutoSharpAdjust2Slider",
    ),
}


def _restorer_auto_flags(
    main_window: "MainWindow",
    slot: int,
    blend_override: bool | None = None,
    sharp_override: bool | None = None,
) -> tuple[bool, bool]:
    """(Auto Blend Softening on, Automatic Sharpness on) for a restorer slot.

    A toggle's own handler passes its new value as an override, because the widget
    state may not be settled yet when the exec function runs.
    """
    blend_name, _, sharp_name, _ = _RESTORER_AUTO_BLEND[int(slot)]

    def flag(name: str, override: bool | None) -> bool:
        if override is not None:
            return bool(override)
        widget = main_window.parameter_widgets.get(name)
        return bool(widget.isChecked()) if widget is not None else False

    return flag(blend_name, blend_override), flag(sharp_name, sharp_override)


def _apply_restorer_auto_state(
    main_window: "MainWindow",
    slot: int,
    restore_manual_values: bool,
    blend_override: bool | None = None,
    sharp_override: bool | None = None,
) -> None:
    """Grey out the Blend / Adjust Sharpness sliders that the automatic modes drive."""
    auto_blend, auto_sharp = _restorer_auto_flags(
        main_window, slot, blend_override, sharp_override
    )
    _, blend_slider, _, sharp_slider = _RESTORER_AUTO_BLEND[int(slot)]
    _set_auto_sliders_state(
        main_window, (blend_slider,), auto_blend, restore_manual_values
    )
    _set_auto_sliders_state(
        main_window, (sharp_slider,), auto_blend and auto_sharp, restore_manual_values
    )


def show_restorer_auto_blend(
    main_window: "MainWindow", face_id: str, slot: int, percent: int
) -> None:
    """Display the blend chosen by Auto Blend Softening in the (greyed-out) Blend slider.

    Runs on the GUI thread (queued signal from the frame workers). Display only: the
    manual blend stays stored and comes back when Auto Blend Softening is switched off.
    """
    if str(face_id) != str(main_window.selected_target_face_id):
        return
    names = _RESTORER_AUTO_BLEND.get(int(slot))
    if names is None:
        return
    toggle = main_window.parameter_widgets.get(names[0])
    slider = main_window.parameter_widgets.get(names[1])
    if toggle is None or slider is None or not toggle.isChecked():
        return
    if int(slider.value()) != int(percent):
        _show_value_only(slider, int(percent))


def show_restorer_auto_sharpness(
    main_window: "MainWindow", face_id: str, slot: int, value: int
) -> None:
    """Display the automatic Adjust Sharpness value in the (greyed-out) slider.

    Runs on the GUI thread (queued signal from the frame workers). Display only: the
    manual value stays stored and comes back when Automatic Sharpness is switched off.
    """
    if str(face_id) != str(main_window.selected_target_face_id):
        return
    names = _RESTORER_AUTO_BLEND.get(int(slot))
    if names is None:
        return
    blend_toggle = main_window.parameter_widgets.get(names[0])
    sharp_toggle = main_window.parameter_widgets.get(names[2])
    slider = main_window.parameter_widgets.get(names[3])
    if (
        blend_toggle is None
        or sharp_toggle is None
        or slider is None
        or not blend_toggle.isChecked()
        or not sharp_toggle.isChecked()
    ):
        return
    if int(slider.value()) != int(value):
        _show_value_only(slider, int(value))


def handle_restorer_auto_blend_toggle(
    main_window: "MainWindow", new_value: bool, slot: int
) -> None:
    """Auto Blend Softening toggled: update the Blend and Adjust Sharpness sliders."""
    if int(slot) in _RESTORER_AUTO_BLEND:
        _apply_restorer_auto_state(
            main_window, slot, True, blend_override=bool(new_value)
        )


def handle_restorer_auto_sharp_toggle(
    main_window: "MainWindow", new_value: bool, slot: int
) -> None:
    """Automatic Sharpness toggled: update the Adjust Sharpness slider."""
    if int(slot) in _RESTORER_AUTO_BLEND:
        _apply_restorer_auto_state(
            main_window, slot, True, sharp_override=bool(new_value)
        )


def sync_restorer_auto_blend_state(main_window: "MainWindow") -> None:
    """Re-apply the grey-out state of the restorer sliders from the toggles' values.

    Needed after loading a workspace, preset or target face with a toggle already on,
    because toggle exec functions only run when the value changes.
    """
    for slot in _RESTORER_AUTO_BLEND:
        try:
            _apply_restorer_auto_state(main_window, slot, False)
        except Exception as e:
            print(f"[WARN] Could not sync Auto Blend Softening state: {e}")


def handle_eye_symmetry_toggle(main_window: "MainWindow", new_value: bool) -> None:
    """Eye Symmetry Fix switched off: unload the 478 landmark network if nothing else uses it."""
    if new_value:
        return
    _unload_eye_landmarks_if_unused(main_window)


def handle_iris_color_toggle(main_window: "MainWindow", new_value: bool) -> None:
    """Change Iris Color switched off: unload the 478 landmark network if nothing else uses it."""
    if new_value:
        return
    _unload_eye_landmarks_if_unused(main_window)


def _unload_eye_landmarks_if_unused(main_window: "MainWindow") -> None:
    params = getattr(main_window, "current_widget_parameters", None) or {}
    if params.get("EyeSymmetryEnableToggle", False) or params.get(
        "IrisColorEnableToggle", False
    ):
        return
    still_selected = bool(
        main_window.control.get("LandmarkDetectToggle", False)
        and str(main_window.control.get("LandmarkDetectModelSelection", "203")) == "478"
    )
    if still_selected:
        return
    try:
        main_window.models_processor.unload_model("FaceLandmark478")
        detectors = main_window.function_worker.face_landmark_detectors
        with detectors._cache_lock:
            detectors.active_landmark_models.discard("FaceLandmark478")
        common_widget_actions.update_gpu_memory_progressbar(main_window)
    except Exception as e:
        print(f"[WARN] Could not unload the eye landmark model: {e}")


def handle_iso_auto_toggle(main_window: "MainWindow", new_value: bool) -> None:
    """Grey out the manual ISO noise sliders while the automatic mode drives them."""
    _set_auto_sliders_state(main_window, _ISO_AUTO_SLIDERS, new_value, True)


def handle_ff_auto_quality_toggle(main_window: "MainWindow", new_value: bool) -> None:
    """Disable manual FFQualitySlider while auto source-quality matching is enabled."""
    quality_widget = main_window.parameter_widgets.get("FFQualitySlider")
    if quality_widget is None:
        return

    manual_enabled = not bool(new_value)

    quality_widget.setEnabled(manual_enabled)
    if hasattr(quality_widget, "row_widget") and quality_widget.row_widget:
        quality_widget.row_widget.setEnabled(manual_enabled)
    if hasattr(quality_widget, "label_widget") and quality_widget.label_widget:
        quality_widget.label_widget.setEnabled(manual_enabled)
    if (
        hasattr(quality_widget, "reset_default_button")
        and quality_widget.reset_default_button
    ):
        quality_widget.reset_default_button.setEnabled(manual_enabled)
    if hasattr(quality_widget, "line_edit") and quality_widget.line_edit:
        quality_widget.line_edit.setEnabled(manual_enabled)


def handle_sort_embeddings_az_toggle(
    main_window: "MainWindow", new_value: bool, *args
) -> None:
    if not new_value:
        return
    try:
        from app.ui.widgets.actions import list_view_actions

        list_view_actions.sort_embeddings_list_az(main_window)
    except Exception as e:
        print(f"[ERROR] sort embeddings: {e}")

        traceback.print_exc()


def handle_seek_bar_thumbnails_toggle(main_window: "MainWindow", enabled: bool):
    thumb = None
    composite = None

    for attr in ("compositeTimeline", "composite_timeline", "timelineWidget"):
        composite = getattr(main_window, attr, None)
        if composite is not None and hasattr(composite, "thumbnail_track"):
            thumb = composite.thumbnail_track
            break

    if thumb is None:
        slider = getattr(main_window, "videoSeekSlider", None)
        if slider is not None:
            parent = slider.parent()
            if parent is not None and hasattr(parent, "thumbnail_track"):
                composite = parent
                thumb = parent.thumbnail_track

    if thumb is None:
        return

    layout = getattr(composite, "layout", None) if composite is not None else None
    if layout is not None and not hasattr(layout, "setSpacing"):
        layout = None

    scroll_area = getattr(main_window, "timelineScrollArea", None)

    if enabled:
        if layout is not None:
            layout.setSpacing(2)
            layout.setContentsMargins(0, 0, 0, 0)
        thumb.setFixedHeight(40)
        thumb.setMaximumHeight(40)
        thumb.setVisible(True)
        if composite is not None:
            composite.setMinimumHeight(0)
            composite.setMaximumHeight(16777215)
        if scroll_area is not None:
            scroll_area.setMinimumHeight(0)
            scroll_area.setMaximumHeight(16777215)
        thumb.request_thumbnails()
    else:
        if getattr(thumb, "worker", None) and thumb.worker.isRunning():
            thumb.worker.cancel()
            thumb.worker.wait()
        thumb.thumbnail_cache.clear()
        thumb.expected_intervals.clear()
        thumb.setVisible(False)
        thumb.setFixedHeight(0)
        thumb.setMaximumHeight(0)
        if layout is not None:
            layout.setSpacing(0)
            layout.setContentsMargins(0, 0, 0, 0)
        if composite is not None:
            # Keep only the slider height (~20-28px typical)
            slider = getattr(composite, "slider", None) or getattr(
                main_window, "videoSeekSlider", None
            )
            h = slider.height() if slider is not None else 24
            _ruler = getattr(composite, "ruler", None)
            if _ruler is not None:
                h += _ruler.height()
            composite.setFixedHeight(h)
            composite.setMaximumHeight(h)
            composite.adjustSize()
            composite.updateGeometry()
        if scroll_area is not None:
            h = composite.height() if composite is not None else 24
            scroll_area.setFixedHeight(h)
            scroll_area.setMaximumHeight(h)
            scroll_area.adjustSize()
            scroll_area.updateGeometry()
        thumb.update()


def reset_face_editor_expression_params(main_window: "MainWindow"):
    from app.ui.widgets.actions import common_actions as common_widget_actions

    defaults = {
        "EyesOpenRatioDecimalSlider": 0.00,
        "LipsOpenRatioDecimalSlider": 0.00,
        "HeadPitchSlider": 0,
        "HeadYawSlider": 0,
        "HeadRollSlider": 0,
        "XAxisMovementDecimalSlider": 0.00,
        "YAxisMovementDecimalSlider": 0.00,
        "ZAxisMovementDecimalSlider": 1.00,
        "MouthPoutingDecimalSlider": 0.00,
        "MouthPursingDecimalSlider": 0.00,
        "MouthGrinDecimalSlider": 0.00,
        "LipsCloseOpenSlider": 0,
        "MouthSmileDecimalSlider": 0.00,
        "EyeWinkDecimalSlider": 0.00,
        "EyeBrowsDirectionDecimalSlider": 0.00,
        "EyeGazeHorizontalDecimalSlider": 0.00,
        "EyeGazeVerticalDecimalSlider": 0.00,
    }

    previous_batch = getattr(main_window, "_batch_update_in_progress", False)
    main_window._batch_update_in_progress = True
    try:
        for name, value in defaults.items():
            common_widget_actions.update_parameter(
                main_window, name, value, enable_refresh_frame=False
            )
            widget = main_window.parameter_widgets.get(name)
            if widget:
                widget.enable_refresh_frame = False
                common_widget_actions._set_single_widget_value(widget, value)
                widget.enable_refresh_frame = True
    finally:
        main_window._batch_update_in_progress = previous_batch
        if not previous_batch:
            common_widget_actions.refresh_frame(main_window)


def handle_auto_load_target_folder_toggle(main_window: "MainWindow", enabled: bool | None = None):
    from app.ui.widgets.actions import list_view_actions

    # Widgets already hold the new UI value; control is updated after this handler.
    main_widget = main_window.parameter_widgets.get("AutoLoadTargetFolderToggle")
    recursive_widget = main_window.parameter_widgets.get(
        "AutoLoadTargetFolderRecursiveToggle"
    )
    if main_widget is not None:
        main_window.control["AutoLoadTargetFolderToggle"] = bool(main_widget.isChecked())
    if recursive_widget is not None:
        main_window.control["AutoLoadTargetFolderRecursiveToggle"] = bool(
            recursive_widget.isChecked()
        )

    watch_enabled = bool(main_window.control.get("AutoLoadTargetFolderToggle", False))

    # Main OFF → force subfolders OFF
    if not watch_enabled:
        if recursive_widget is not None and recursive_widget.isChecked():
            recursive_widget.blockSignals(True)
            recursive_widget.setChecked(False)
            recursive_widget.blockSignals(False)
        main_window.control["AutoLoadTargetFolderRecursiveToggle"] = False

    if watch_enabled:
        line = getattr(main_window, "targetVideosPathLineEdit", None)
        current = (line.text() or "").strip() if line is not None else ""
        last = (getattr(main_window, "last_target_media_folder_path", "") or "").strip()
        if not current and last and os.path.isdir(last):
            if line is not None:
                line.setText(last)
                line.setToolTip(last)

    list_view_actions.set_target_folder_auto_watch(main_window, watch_enabled)


