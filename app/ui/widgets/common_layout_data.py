from typing import Any
import app.ui.widgets.actions.control_actions as control_actions
from app.processors.utils import iris_color

COMMON_LAYOUT_DATA: Any = {
    "Face Restorer": {
        "FaceRestorerEnableToggle": {
            "level": 1,
            "label": "Enable Face Restorer",
            "default": False,
            "help": "Enable the use of a face restoration model to improve the quality of the face after swapping.",
            "exec_function": control_actions.handle_restorer_state_change,
            "exec_function_args": ["FaceRestorerEnableToggle"],
        },
        "FaceRestorerTypeSelection": {
            "level": 2,
            "label": "Restorer Type 💬",
            "options": [
                "GFPGAN-v1.4",
                "GFPGAN-1024",
                "CodeFormer",
                "RestoreFormer++",
            ],
            "help": (
                "Select the model type for face restoration.\n\n"
                "Models (lightest → heaviest VRAM):\n"
                "• GFPGAN-v1.4 — General-purpose; natural results (~2–3 GB)\n"
                "• CodeFormer — Degraded faces; identity/fidelity control (~2–3 GB)\n"
                "• RestoreFormer++ — Realistic, structural restoration (~2–3 GB)\n"
                "• GFPGAN-1024 — Higher-resolution GFPGAN (~3–4 GB)\n\n"
                "💡 Recommended models for general use: GFPGAN-v1.4, GFPGAN-1024, RestoreFormer++"
            ),
            "default": "GFPGAN-v1.4",
            "parentToggle": "FaceRestorerEnableToggle",
            "requiredToggleValue": True,
            "exec_function": control_actions.handle_model_selection_change,
            "exec_function_args": ["FaceRestorerTypeSelection"],
        },
        "FaceRestorerDetTypeSelection": {
            "level": 2,
            "label": "Alignment",
            "options": ["Original", "Blend", "Reference"],
            "default": "Original",
            "parentToggle": "FaceRestorerEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Selects how the restored face is aligned with the\n"
                "original image. Available methods are Original,\n"
                "Blend, and Reference.\n"
                "💡 Recommended set to 'Original' for donor identity preservation."
            ),
        },
        "FaceFidelityWeightDecimalSlider": {
            "level": 2,
            "label": "Fidelity Weight",
            "min_value": "0.0",
            "max_value": "1.0",
            "default": "0.9",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceRestorerEnableToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceRestorerTypeSelection",
            "requiredSelectionValue": "CodeFormer",
            "help": "Adjust the fidelity weight to control how closely the restoration preserves the original face details (For CodeFormer only).",
        },
        "FaceRestorerBlendSlider": {
            "level": 2,
            "label": "Blend",
            "min_value": "0",
            "max_value": "100",
            "default": "100",
            "step": 1,
            "parentToggle": "FaceRestorerEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Control the blend ratio between the restored face and the swapped face.\n"
                "💡 Recommended leave at 100"
            ),
        },
        "FaceRestorerAutoEnableToggle": {
            "level": 2,
            "label": "Auto Blend Softening",
            "default": False,
            "parentToggle": "FaceRestorerEnableToggle",
            "requiredToggleValue": True,
            "exec_function": control_actions.handle_restorer_auto_blend_toggle,
            "exec_function_args": [1],
            "help": (
                "Automatically blurs the donor face to match the rest of the target image resolution.\n"
                "💡 This option is a per-swap use case.\n"
                "   It blurs the image out to match the target image's resolution.\n"
                "ℹ  The Blend slider is ignored while this is enabled; it shows the blend being used."
            ),
        },
        "FaceRestorerAutoSharpAutoEnableToggle": {
            "level": 3,
            "label": "Automatic Sharpness 💬",
            "default": True,
            "parentToggle": "FaceRestorerEnableToggle & FaceRestorerAutoEnableToggle",
            "requiredToggleValue": True,
            "exec_function": control_actions.handle_restorer_auto_sharp_toggle,
            "exec_function_args": [1],
            "help": (
                "Sets 'Adjust Sharpness' automatically.\n"
                "The sharpness the blend is matched to is the target face's, but with the \n"
                "sharpness that camera noise adds taken out (the ISO noise simulation adds \n"
                "it back), and softened toward the surrounding picture when that is blurrier \n"
                "than the face.\n"
                "💡 Untick it to adjust the sharpness manually.\n"
                "ℹ  Very noisy targets make the noise correction less precise."
            ),
        },
        "FaceRestorerAutoSharpAdjustSlider": {
            "level": 3,
            "label": "Adjust Sharpness",
            "min_value": "-60",
            "max_value": "60",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceRestorerEnableToggle & FaceRestorerAutoEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Adjust the sharpness of the donor face.\n"
                "💡 This option lets you manually adjust the blur/sharpness of the donor face.\n"
                "   It doesn't do magic, it works with the current embedding/face resolution\n"
                "   meaning you cannot make your donor face sharper than it originally was.\n"
                "ℹ   the 'Sharpness Mask' option is not visible but its active\n"
                "ℹ   ignored while 'Automatic Sharpness' is enabled; it shows the value being used"
            ),
        },
        #Sharpness Mask hidden but still working in the shadows.
        "FaceRestorerAutoMaskEnableToggle": {
            "level": 3,
            "label": "Sharpness Mask",
            "default": True,
            "parentToggle": "FaceRestorerEnableToggle & FaceRestorerAutoEnableToggle",
            "requiredToggleValue": True,
            "hidden": True,
            "help": "Auto Adjust Restorer Blend Amount with sharpness Map",
        },
        "FaceRestorerAutoSharpMaskAdjustDecimalSlider": {
            "level": 4,
            "label": "Mask Adjust",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "1.00",
            "decimals": 2,
            "hidden": True,
            "step": 0.05,
            "parentToggle": "FaceRestorerEnableToggle & FaceRestorerAutoEnableToggle & FaceRestorerAutoMaskEnableToggle",
            "requiredToggleValue": True,
            "help": "Adjust Min/Max Blend value change from base auto Blend value",
        },
        "FaceRestorerEnable2Toggle": {
            "level": 1,
            "label": "Enable Face Restorer 2",
            "default": False,
            "help": (
                "Second restorer pass. Combining two restorers can give nice results but uses a lot of VRAM.\n"
                "💡 You can stack SAME restorers for no extra VRAM cost at all and get better results!"
            ),
            "exec_function": control_actions.handle_restorer_state_change,
            "exec_function_args": ["FaceRestorerEnable2Toggle"],
        },
        "FaceRestorerEnable2EndToggle": {
            "level": 2,
            "label": "Apply at End",
            "default": True,
            "parentToggle": "FaceRestorerEnable2Toggle",
            "requiredToggleValue": True,
            "help": (
                "Applies the face restoration at the end of the processing pipeline.\n"
                "💡 Recommended ON"
            ),
        },
        "FaceRestorerType2Selection": {
            "level": 2,
            "label": "Restorer Type 💬",
            "options": [
                "GFPGAN-v1.4",
                "GFPGAN-1024",
                "CodeFormer",
                "RestoreFormer++",
            ],
            "default": "GFPGAN-v1.4",
            "parentToggle": "FaceRestorerEnable2Toggle",
            "requiredToggleValue": True,
            "help": (
                "Select the model type for second pass face restoration.\n"
                "💡 If you are not stacking the same restorer twice, you probably\n"
                "   want to select 'GFPGAN-1024' here to get better resolution swaps."
            ),
            "exec_function": control_actions.handle_model_selection_change,
            "exec_function_args": ["FaceRestorerType2Selection"],
        },
        "FaceRestorerDetType2Selection": {
            "level": 2,
            "label": "Alignment",
            "options": ["Original", "Blend", "Reference"],
            "default": "Original",
            "parentToggle": "FaceRestorerEnable2Toggle",
            "requiredToggleValue": True,
            "help": (
                "Selects how the restored face is aligned with the\n"
                "original image. Available methods are Original,\n"
                "Blend, and Reference.\n"
                "💡 Recommended set to 'Original' for donor identity preservation."
            ),
        },
        "FaceFidelityWeight2DecimalSlider": {
            "level": 2,
            "label": "Fidelity Weight",
            "min_value": "0.0",
            "max_value": "1.0",
            "default": "0.9",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceRestorerEnable2Toggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceRestorerType2Selection",
            "requiredSelectionValue": "CodeFormer",
            "help": "Adjust the fidelity weight to control how closely the restoration preserves the original face details.",
        },
        "FaceRestorerBlend2Slider": {
            "level": 2,
            "label": "Blend",
            "min_value": "0",
            "max_value": "100",
            "default": "100",
            "step": 1,
            "parentToggle": "FaceRestorerEnable2Toggle",
            "requiredToggleValue": True,
            "help": (
                "Control the blend ratio between the restored face and the swapped face.\n"
                "💡 Recommended leave at 100"
            ),
        },
        "FaceRestorerAutoEnable2Toggle": {
            "level": 2,
            "label": "Auto Blend Softening 2",
            "default": False,
            "parentToggle": "FaceRestorerEnable2Toggle",
            "requiredToggleValue": True,
            "exec_function": control_actions.handle_restorer_auto_blend_toggle,
            "exec_function_args": [2],
            "help": (
                "Automatically blurs the donor face to match the rest of the target image resolution.\n"
                "💡 This option is a per-swap use case.\n"
                "   It blurs the image out to match the target image's resolution.\n"
                "ℹ  The Blend slider is ignored while this is enabled; it shows the blend being used."
            ),
        },
        "FaceRestorerAutoSharpAuto2EnableToggle": {
            "level": 3,
            "label": "Automatic Sharpness 💬",
            "default": True,
            "parentToggle": "FaceRestorerEnable2Toggle & FaceRestorerAutoEnable2Toggle",
            "requiredToggleValue": True,
            "exec_function": control_actions.handle_restorer_auto_sharp_toggle,
            "exec_function_args": [2],
            "help": (
                "Sets 'Adjust Sharpness' automatically.\n"
                "The sharpness the blend is matched to is the target face's, but with the \n"
                "sharpness that camera noise adds taken out (the ISO noise simulation adds \n"
                "it back), and softened toward the surrounding picture when that is blurrier \n"
                "than the face.\n"
                "💡 Untick it to adjust the sharpness manually.\n"
                "ℹ  Very noisy targets make the noise correction less precise."
            ),
        },
        "FaceRestorerAutoSharpAdjust2Slider": {
            "level": 3,
            "label": "Adjust Sharpness",
            "min_value": "-60",
            "max_value": "60",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceRestorerEnable2Toggle & FaceRestorerAutoEnable2Toggle",
            "requiredToggleValue": True,
            "help": (
                "Adjust the sharpness of the donor face for restorer 2.\n"
                "💡 This option lets you manually adjust the blur/sharpness of the donor face.\n"
                "   It doesn't do magic, it works with the current embedding/face resolution\n"
                "   meaning you cannot make your donor face sharper than it originally was.\n"
                "ℹ   the 'Sharpness Mask' option is not visible but its active\n"
                "ℹ   ignored while 'Automatic Sharpness' is enabled; it shows the value being used"
            ),
        },
        #Sharpness Mask 2 is hidden but still working in the shadows.
        "FaceRestorerAutoMask2EnableToggle": {
            "level": 3,
            "label": "Sharpness Mask",
            "default": True,
            "hidden": True,
            "parentToggle": "FaceRestorerEnable2Toggle & FaceRestorerAutoEnable2Toggle",
            "requiredToggleValue": True,
            "help": "Auto Adjust Restorer Blend Amount with sharpness Map",
        },
        "FaceRestorerAutoSharpMask2AdjustDecimalSlider": {
            "level": 4,
            "label": "Mask Adjust",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "1.00",
            "decimals": 2,
            "step": 0.05,
            "hidden": True,
            "parentToggle": "FaceRestorerEnable2Toggle & FaceRestorerAutoEnable2Toggle & FaceRestorerAutoMask2EnableToggle",
            "requiredToggleValue": True,
            "help": "Adjust Min/Max Blend value change from base auto Blend value",
        },
        "EyeSymmetryEnableToggle": {
            "level": 1,
            "label": "Eye Symmetry Fix 💬",
            "default": False,
            "exec_function": control_actions.handle_eye_symmetry_toggle,
            "exec_function_args": [],
            "help": (
                "Gives both eyes the same iris and pupil, looking the same way, for faces \n"
                "where the swap/restorer drew two different eyes.\n\n"
                "The iris of the better eye is rebuilt as a full disc (also the part hidden \n"
                "by the eyelid) and painted on both eyes with the same size and gaze. \n"
                "Eyelids, lashes and the white of the eye are not touched.\n\n"
                "Runs after the restorers. Uses the small 478-point landmark model (a few MB) \n"
                "and a few milliseconds of CPU; nothing else is loaded.\n"
                "💡 Does nothing when the eyes are closed, turned away or the iris is not found."
            ),
        },
        "EyeSymmetryStrengthSlider": {
            "level": 2,
            "label": "Strength",
            "min_value": "0",
            "max_value": "100",
            "default": "100",
            "step": 1,
            "parentToggle": "EyeSymmetryEnableToggle",
            "requiredToggleValue": True,
            "help": "How much of the symmetric eyes is blended over the original eyes.",
        },
        "EyeSymmetryReferenceSelection": {
            "level": 2,
            "label": "Iris Source",
            "options": ["Auto", "Image-left eye", "Image-right eye"],
            "default": "Auto",
            "parentToggle": "EyeSymmetryEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Which eye's iris and pupil is copied to the other one.\n"
                "Auto picks the eye whose iris is the most visible and round."
            ),
        },
        "EyeSymmetryGazeSelection": {
            "level": 2,
            "label": "Gaze",
            "options": ["Average of both eyes", "Keep each eye's own gaze"],
            "default": "Average of both eyes",
            "parentToggle": "EyeSymmetryEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Average of both eyes: both irises look in the same direction (parallel gaze).\n"
                "Keep each eye's own gaze: only the iris and pupil are made identical."
            ),
        },
        "EyeSymmetryMatchBrightnessToggle": {
            "level": 2,
            "label": "Match Iris Brightness",
            "default": True,
            "parentToggle": "EyeSymmetryEnableToggle",
            "requiredToggleValue": True,
            "help": "Adapts the copied iris to the lighting of the eye it is drawn on.",
        },
        "IrisColorEnableToggle": {
            "level": 1,
            "label": "Change Iris Color 💬",
            "default": False,
            "exec_function": control_actions.handle_iris_color_toggle,
            "exec_function_args": [],
            "help": (
                "Changes the iris color of the final donor face to a color from the palette.\n\n"
                "The structure of the original iris is kept (fibres, dark outer ring, \n"
                "pupil, catchlight, eyelid shadow); only its color is remapped, in a \n"
                "perceptual color space, so the result stays natural. The pupil stays \n"
                "black and the white of the eye is not touched. The color is limited to \n"
                "what real irises reach, so vivid palette colors never give neon eyes.\n\n"
                "Runs after the restorers and the Eye Symmetry Fix. Uses the small 478-point \n"
                "landmark model (a few MB) and a few milliseconds of CPU.\n"
                "💡 Does nothing when the eyes are closed, turned away or the iris is not found.\n"
                "ℹ  The palette can be edited in app/processors/utils/iris_palette.json."
            ),
        },
        "IrisColorSelection": {
            "level": 2,
            "label": "Iris Color",
            "options": iris_color.palette_names(),
            "option_colors": iris_color.load_palette(),
            "default": iris_color.default_color_name(),
            "parentToggle": "IrisColorEnableToggle",
            "requiredToggleValue": True,
            "help": "Target iris color (approximate color of the iris, mid-tone).",
        },
        "IrisColorStrengthSlider": {
            "level": 2,
            "label": "Strength",
            "min_value": "0",
            "max_value": "100",
            "default": "40",
            "step": 1,
            "parentToggle": "IrisColorEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "How much of the new color is applied. Lower it to keep more of the original \n"
                "iris color (a natural mix) or to make the color more subtle."
            ),
        },
    },
    "Expression Restorer": {
        "FaceExpressionBeforeTypeSelection": {
            "level": 1,
            "label": "Pipeline Position",
            "options": ["Beginning", "After First Restorer", "After Second Restorer"],
            "default": "After Second Restorer",
            "help": (
                "Select the Face Expression Restorer Editor position in the pipeline.\n"
                "💡 Recommended 'After Second Restorer'."
            ),
        },
        "FaceExpressionEnableBothToggle": {
            "level": 1,
            "label": "Enable Face Expression Restorer",
            "default": False,
            "help": (
                "Enable the LivePortrait face expression model after swapping.\n"
                "⚠ This is one of the most intensive VRAM options you can activate.\n"
                "💡 It is also one of the most important ones."
            ),
            "exec_function": control_actions.handle_face_expression_toggle_change,
            "exec_function_args": ["FaceExpressionEnableBothToggle"],
        },
        "FaceExpressionModeSelection": {
            "level": 2,
            "label": "Mode 💬",
            "options": ["Simple", "Advanced", "Recast"],
            "default": "Simple",
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "help": (
                "Simple = Basic, light, easy on VRAM.\n"
                "Advanced = A lot more options and better restoring. Medium VRAM consumption.\n"
                "Recast = Much better quality overall but VRAM hungry.\n"
                "💡 Recommended 'Recast' if you can afford it. Advanced is the direct fallback."
            ),
            "exec_function": control_actions.handle_face_expression_mode_change,
            "exec_function_args": ["FaceExpressionModeSelection"],
        },
        "FaceExpressionCropScaleBothDecimalSlider": {
            "level": 2,
            "label": "Head Crop Size",
            "min_value": "1.5",
            "max_value": "3.0",
            "default": "1.5", #was 2.3
            "step": 0.1,
            "decimals": 1,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "help": (
                "Controls how much of the frame around the head is\n"
                "included in the crop supplied to the expression and\n"
                "pose models.\n"
                "Higher values include more context, such as hair,\n"
                "shoulders, and background. Lower values make the face\n"
                "larger in the model input.\n"
                "Increase it if the top of the head or chin is clipped,\n"
                "or if the head is heavily turned. Decrease it if motion\n"
                "looks weak or the output looks soft.\n"
                "💡 For Recast, a value around 1.5 is recommended."
            ),
        },
        "FaceExpressionVYRatioBothDecimalSlider": {
            "level": 2,
            "label": "Vertical Framing",
            "min_value": "-0.125",
            "max_value": "-0.100",
            "default": "-0.125",
            "step": 0.001,
            "decimals": 3,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "help": (
                "Shifts the crop window vertically. More negative "
                "values move it up; less negative values move it down.\n"
                "Use a more negative value if the forehead or hair is "
                "clipped at the top. Use a less negative value if there "
                "is too much empty space above the head."
                "💡 Recommended default -0.125"
            ),
        },
        # --- RECAST MODE WIDGETS (PerformRecast model) ---
        "RecastModeSelection": {
            "level": 2,
            "label": "Recast Mode 💬",
            "options": ["Enhancement", "Replacement", "Advanced"],
            "default": "Enhancement",
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": (
                "Enhancement overlays the expression onto the donor face.\n"
                "Replacement gives greater priority to the expression while retaining the donor face's identity.\n"
                "Advanced provides independent percentage controls for individual facial regions.\n"
                "💡 Recommended 'Advanced'"
            ),
        },
        "RecastAnimationRegionSelection": {
            "level": 2,
            "label": "Expression Region",
            "options": ["all", "eyes", "lips"],
            "default": "all",
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": (
                "All: Transfers the expression to the entire face.\n"
                "Eyes: Transfers the expression to the eye region only.\n"
                "Lips: Transfers the expression to the mouth and jaw only.\n"
                "Unselected regions retain the donor face's original baseline expression."
            ),
        },
        "RecastExpressionFactorDecimalSlider": {
            "level": 3,
            "label": "Expression Strength",
            "min_value": "0.0",
            "max_value": "3.0",
            "default": "1.0",
            "step": 0.1,
            "decimals": 1,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": (
                "Controls the overall intensity of the transferred expression.\n"
                "0.0: Retains the donor face's original expression.\n"
                "1.0: Applies the expression at its original intensity.\n"
                "Values above 1.0: Exaggerate the transferred facial movements."
            ),
        },
        "RecastRelativeStructuralBlendDecimalSlider": {
            "level": 3,
            "label": "Structural Flexibility",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.00",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": ["FaceExpressionModeSelection", "RecastModeSelection"],
            "requiredSelectionValue": ["Recast", "Advanced"],
            "help": (
                "Controls how much rigid structural points, such as the\n"
                "forehead and nose, follow the driving expression.\n\n"
                "0.00: Keeps the core facial structure fixed to better preserve identity,\n"
                "while allowing the Eyes and Lips controls to move independently."
            ),
        },
        "RecastEyeDrivingWeightDecimalSlider": {
            "level": 3,
            "label": "Eye Expression",
            "min_value": "0.0",
            "max_value": "2.0",
            "default": "1.0",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": ["FaceExpressionModeSelection", "RecastModeSelection"],
            "requiredSelectionValue": ["Recast", "Advanced"],
            "help": (
                "Controls the intensity of transferred eye movements.\n"
                "0.0: Keeps the eyes in the target's original state.\n"
                "1.0: Applies the driving eye movements at their original intensity.\n"
                "Above 1.0: Exaggerates eye movements. This value is also scaled by\n"
                "the global Expression Strength setting.\n"
                "⚠ >0.50 can change the donor face's eyes in the process.\n"
                "💡 Recommended testing per swap, most useful for videos.\n"
                "   Start with small numbers first and treat 1.0 as the top."
            ),
        },
        "RecastBrowsDrivingWeightDecimalSlider": {
            "level": 3,
            "label": "Eyebrows Expression",
            "min_value": "0.0",
            "max_value": "2.0",
            "default": "1.0",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": ["FaceExpressionModeSelection", "RecastModeSelection"],
            "requiredSelectionValue": ["Recast", "Advanced"],
            "help": (
                "Controls the intensity of transferred eyebrow movements.\n"
                "0.0: Keeps the eyebrows in the target's original position.\n"
                "1.0: Applies the driving eyebrow movements at their original intensity.\n"
                "Above 1.0: Exaggerates eyebrow movements. This value is also scaled by\n"
                "the global Expression Strength setting."
            ),
        },
        "RecastCheeksDrivingWeightDecimalSlider": {
            "level": 3,
            "label": "Cheeks",
            "min_value": "0.0",
            "max_value": "2.0",
            "default": "0.20",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": ["FaceExpressionModeSelection", "RecastModeSelection"],
            "requiredSelectionValue": ["Recast", "Advanced"],
            "help": (
                "Controls the intensity of transferred cheek movements.\n"
                "0.0: Keeps the cheeks in the target's original state.\n"
                "1.0: Applies the driving cheek movements at their original intensity.\n"
                "Above 1.0: Exaggerates cheek movements. This value is also scaled by\n"
                "the global Expression Strength setting."
            ),
        },
        "RecastLipDrivingWeightDecimalSlider": {
            "level": 3,
            "label": "Mouth",
            "min_value": "0.0",
            "max_value": "2.0",
            "default": "1.0",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": ["FaceExpressionModeSelection", "RecastModeSelection"],
            "requiredSelectionValue": ["Recast", "Advanced"],
            "help": (
                "Controls the intensity of transferred mouth movements.\n"
                "0.0: Keeps the mouth in the target's original state.\n"
                "1.0: Applies the driving mouth movements at their original intensity.\n"
                "Above 1.0: Exaggerates mouth movements. This value is also scaled by\n"
                "the global Expression Strength setting.\n"
                "⚠ This option can change the donor's mouth.\n"
                "💡 Semi occluded mouths (microphone,eating, etc) benefit from this setting. Useful for videos\n"
                "   but there is an identity tradeoff when using it. Helps with donor's closed mouth being pasted above\n"
                "   the target's open mouth."
            ),
        },
        "RecastJawDrivingWeightDecimalSlider": {
            "level": 3,
            "label": "Jaw",
            "min_value": "0.0",
            "max_value": "2.0",
            "default": "0.15",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": ["FaceExpressionModeSelection", "RecastModeSelection"],
            "requiredSelectionValue": ["Recast", "Advanced"],
            "help": (
                "Controls the intensity of transferred jaw movements.\n"
                "0.0: Keeps the jaw fixed to preserve the target's original face shape.\n"
                "1.0: Applies the driving jaw movements at their original intensity.\n"
                "Above 1.0: Exaggerates jaw movements. This value is also scaled by\n"
                "the global Expression Strength setting."
            ),
        },
        "RecastPasteBackFeatherDecimalSlider": {
            "level": 2,
            "label": "Crop Edge Softness",
            "min_value": "0.0",
            "max_value": "0.3",
            "default": "0.0",
            "step": 0.02,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": (
                "Softens the edge of the Recast crop when blending it back\n"
                "into the donor face, helping hide hard border seams.\n"
                "0.0: Disables edge feathering."
            ),
        },
        "RecastGazeLockToggle": {
            "level": 2,
            "label": "Eye Gaze Correction",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": (
                "Ideally, it moves the eyes direction towards you.\n"
                "In reality, it doesn't work very well but helps reduce unwanted gaze drift.\n"
                "ℹ  This is more like a workaround when batch-processing files. It fails a lot.\n"
                "💡 Still it can be useful to do some corrections manually without using the Face Editor."
            ),
        },
        "RecastGazeLockStrengthDecimalSlider": {
            "level": 3,
            "label": "Eye Gaze Strength",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.75",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceExpressionEnableBothToggle & RecastGazeLockToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": (
                "Controls how strongly the driver's eye direction is blended\n"
                "toward the donor face's original gaze.\n"
                "0.00: Preserves the target's original eye direction.\n"
                "1.00: Applies the strongest gaze correction."
            ),
        },
        "RecastGazeHorizontalOffsetDecimalSlider": {
            "level": 3,
            "label": "Horizontal Gaze",
            "min_value": "-1.00",
            "max_value": "1.00",
            "default": "0.00",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceExpressionEnableBothToggle & RecastGazeLockToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": (
                "Fine-tunes the eye direction horizontally.\n"
                "Negative values shift the gaze left; positive values shift it right.\n"
                "0.00: Applies no horizontal offset."
            ),
        },
        "RecastGazeVerticalOffsetDecimalSlider": {
            "level": 3,
            "label": "Vertical Gaze",
            "min_value": "-1.00",
            "max_value": "1.00",
            "default": "0.00",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceExpressionEnableBothToggle & RecastGazeLockToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": (
                "Fine-tunes the eye direction vertically.\n"
                "Negative values shift the gaze down; positive values shift it up.\n"
                "0.00: Applies no vertical offset."
            ),
        },
        # --- SIMPLE MODE WIDGETS (RESTORING OLD FUNCTIONALITY) ---
        "FaceExpressionNeutralDecimalSlider": {
            "level": 2,
            "label": "Expression Strenght",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.30",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Simple",
            "help": (
                "Controls how much of the expression is added to the donor face.\n"
                "The donor face may already contain some expression, so applying the full\n"
                "driving expression is not always recommended. Values below 1.00 are advised."
            ),
        },
        "FaceExpressionFriendlyFactorDecimalSlider": {
            "level": 3,
            "label": "Expression Strenght",
            "min_value": "0.0",
            "max_value": "3.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Simple",
            "help": (
                "Controls how strongly the donor face follows the target face's expression.\n"
                "Lower values reduce expression transfer; higher values increase it."
            ),
        },
        "FaceExpressionAnimationRegionSelection": {
            "level": 3,
            "label": "Expression Region",
            "options": ["all", "eyes", "lips"],
            "default": "all",
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Simple",
            "help": (
                "All: Transfers the expression to the entire face.\n"
                "Eyes: Transfers the expression to the eye region only.\n"
                "Lips: Transfers the expression to the mouth and jaw only."
            ),
        },
        "FaceExpressionNormalizeLipsEnableToggle": {
            "level": 3,
            "label": "Lip Correction",
            "default": True,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Simple",
            "help": (
                "Corrects the lip region during expression transfer to help\n"
                "maintain more consistent lip positioning and appearance."
            ),
        },
        "FaceExpressionNormalizeLipsThresholdDecimalSlider": {
            "level": 4,
            "label": "Lip Correction Threshold",
            "min_value": "0.01",
            "max_value": "1.00",
            "default": "0.03",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "FaceExpressionNormalizeLipsEnableToggle & FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Simple",
            "help": (
                "Sets the threshold used by the lip correction process.\n"
                "The exact effect of higher and lower values depends on\n"
                "how the threshold is applied."
            ),
        },
        # --- ADVANCED MODE WIDGETS (CURRENT LAYOUT) ---
        "FaceExpressionMicroExpressionBoostDecimalSlider": {
            "level": 3,
            "label": "Micro-Expression Boost",
            "min_value": "0.80",
            "max_value": "1.50",
            "default": "1.00",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Scales subtle facial movements when using Relative Motion.\n"
                "1.00: Applies no additional boost.\n"
                "Below 1.00: Reduces subtle movements.\n"
                "Above 1.00: Amplifies subtle movements."
            ),
        },
        "FaceExpressionEyesToggle": {
            "level": 3,
            "label": "Eyes",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Activate the eyes face expression restorer",
        },
        "FaceExpressionNeutral_EyesDecimalSlider": {
            "level": 4,
            "label": "Neutral Eyes Strenght",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.30",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Controls how much of the eye expression is added.\n"
                "The donor face may already contain some eye expression, so\n"
                "applying the full expression is not always recommended.\n"
                "Values below 1.00 are generally advised."
            ),
        },
        "FaceExpressionEyeGazeAuthorityDecimalSlider": {
            "level": 4,
            "label": "Eye Gaze",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.60",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Controls how strongly the horizontal pupil direction is transferred.\n"
                "0.00: Preserves the donor face's original horizontal gaze.\n"
                "1.00: Fully follows the original face's horizontal gaze."
            ),
        },
        "FaceExpressionCameraGazeToggle": {
            "level": 4,
            "label": "Eye Gaze Correction",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Ideally, it moves the eyes direction towards you.\n"
                "In reality, it doesn't work very well but helps reduce unwanted gaze drift.\n"
                "ℹ  This is more like a workaround when batch-processing files. It fails a lot.\n"
                "💡 Still it can be useful to do some corrections manually without using the Face Editor."
            ),
        },
        "FaceExpressionCameraGazeStrengthDecimalSlider": {
            "level": 5,
            "label": "Gaze Strength",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.50",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle & FaceExpressionCameraGazeToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Controls the strength of the 'Eye Gaze Correction'.",
        },
        "FaceExpressionCameraGazeVerticalOffsetDecimalSlider": {
            "level": 5,
            "label": "Gaze Vertical Fine-Tune",
            "min_value": "-1.00",
            "max_value": "1.00",
            "default": "0.00",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle & FaceExpressionCameraGazeToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Micro-adjust the vertical gaze up or down to fix perceptual eye contact issues caused by eyelid shape.",
        },
        "FaceExpressionStableGazeEyesToggle": {
            "level": 4,
            "label": "Eyelids",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Copies the original eyelids position into the donor face.\n"
            ),
        },
        "FaceExpressionRelativeEyesToggle": {
            "level": 4,
            "label": "Eyes Original Position",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Transfers eye movements relative to the original image's initial eye position.\n"
                "Can produce more natural results by preserving the original eye positioning."
            ),
            "exec_function": control_actions.handle_face_expression_eye_blend_toggle,
            "exec_function_args": ["FaceExpressionRelativeEyesToggle"],
        },
        "FaceExpressionFriendlyFactorEyesDecimalSlider": {
            "level": 4,
            "label": "Eyes Expression Strength",
            "min_value": "0.0",
            "max_value": "3.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Control the expression similarity between the original and the donor face eyes.",
        },
        "FaceExpressionRetargetingEyesBothEnableToggle": {
            "level": 4,
            "label": "Retargeting Eyes",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Adjusts the transferred eye gaze and movement to better match the target face.\n"
                "Allows the eyes to be redirected independently of their original source position."
            ),
            "exec_function": control_actions.handle_face_expression_eye_blend_toggle,
            "exec_function_args": ["FaceExpressionRetargetingEyesBothEnableToggle"],
        },
        "FaceExpressionRetargetingEyesMultiplierBothDecimalSlider": {
            "level": 5,
            "label": "Retargeting Eyes Control",
            "min_value": "0.0",
            "max_value": "2.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceExpressionRetargetingEyesBothEnableToggle & FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Control value for Retargeting Eyes.",
        },
        "FaceExpressionRetargetingEyesBiasBothDecimalSlider": {
            "level": 5,
            "label": "Retargeting Eyes Bias",
            "min_value": "-0.20",
            "max_value": "0.20",
            "default": "0.00",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "FaceExpressionRetargetingEyesBothEnableToggle & FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Adds a fixed amount to the eye openness fed to the retargeting, on top of \n"
                "'Retargeting Eyes Control' (which scales it).\n"
                "Positive values open the eyes more, negative values close them. \n"
                "0 leaves the retargeting unchanged."
            ),
        },
        "FaceExpressionNormalizeEyesBothEnableToggle": {
            "level": 5,
            "label": "Eye Gaze Stabilization",
            "default": True,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle & FaceExpressionRetargetingEyesBothEnableToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Stabilizes the transferred eye movement during gaze retargeting.\n"
                "Helps prevent unnatural or excessive changes in eye direction."
            ),
        },
        "FaceExpressionNormalizeEyesThresholdBothDecimalSlider": {
            "level": 6,
            "label": "Eye Openness Threshold",
            "min_value": "0.10",
            "max_value": "1.00",
            "default": "0.40",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "FaceExpressionNormalizeEyesBothEnableToggle & FaceExpressionEnableBothToggle & FaceExpressionEyesToggle & FaceExpressionRetargetingEyesBothEnableToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Sets the eye-open ratio threshold used by the modified FaceUtil function.\n"
                "The FaceUtil function exists to stop specific artifacts when driving LivePortrait:\n\n"
                "'Fisheye' bug on profiles — a turned face's hidden eye has unreliable 2D landmarks; without a safeguard the network renders it wide-open.\n"
                "'Lazy eye' / asymmetric blink — one eye blinking alone; a safeguard forces symmetry when both eyes are closing.\n"
                "Unnatural eye bulge — some values not anatomically possible; a safeguard caps it.\n"
            ),
        },
        "FaceExpressionNormalizeEyesMaxBothDecimalSlider": {
            "level": 6,
            "label": "Maximum Eye Openness",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.45",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "FaceExpressionNormalizeEyesBothEnableToggle & FaceExpressionEnableBothToggle & FaceExpressionEyesToggle & FaceExpressionRetargetingEyesBothEnableToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Sets the maximum eye-opening ratio allowed for the target face.\n"
                "Lower values produce less open eyes. Values below 0.50 are generally recommended."
            ),
        },
        "FaceExpressionBrowsToggle": {
            "level": 3,
            "label": "EyeBrows",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Activate the restoration of eyebrows.",
        },
        "FaceExpressionNeutral_BrowsDecimalSlider": {
            "level": 4,
            "label": "EyeBrow Expression Strength",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.30",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionBrowsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Controls how strongly eyebrow expressions are transferred to the donor face.\n"
                "Lower values produce subtler expressions; higher values produce more pronounced expressions."
            ),
        },
        "FaceExpressionRelativeBrowsToggle": {
            "level": 4,
            "label": "Relative EyeBrow Animation",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionBrowsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Makes eyebrow movements relative to their initial position in the target image.\n"
                "Helps maintain natural eyebrow movement and reduce unwanted facial distortions."
            ),
        },
        "FaceExpressionFriendlyFactorBrowsDecimalSlider": {
            "level": 4,
            "label": "EyeBrow Movement Intensity",
            "min_value": "0.0",
            "max_value": "3.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionBrowsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Adjusts the intensity of eyebrow movements.\n"
                "1.0: Normal movement intensity.\n"
                "Below 1.0: Reduces eyebrow movement.\n"
                "Above 1.0: Amplifies eyebrow movement."
            ),
        },
        "FaceExpressionLipsToggle": {
            "level": 3,
            "label": "Mouth",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Activate the mouth face expression restorer",
        },
        "FaceExpressionNeutral_LipsDecimalSlider": {
            "level": 4,
            "label": "Mouth Expression Strength",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.30",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionLipsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Controls how strongly mouth expressions are transferred to the donor face.\n"
                "Lower values produce subtler expressions; higher values produce more pronounced expressions.\n"
                "The swapped face may already contain some expression, so values below 1.0 are generally recommended."
            ),
        },
        "FaceExpressionRelativeLipsToggle": {
            "level": 4,
            "label": "Relative Mouth Animation",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionLipsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Makes mouth movements relative to their initial position in the source image.\n"
                "Helps maintain natural mouth movement and reduce unwanted changes to the mouth shape."
            ),
        },
        "FaceExpressionFriendlyFactorLipsDecimalSlider": {
            "level": 4,
            "label": "Mouth Movement Intensity",
            "min_value": "0.0",
            "max_value": "3.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionLipsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Adjusts the intensity of mouth movements.\n"
                "1.0: Normal movement intensity.\n"
                "Below 1.0: Reduces mouth movement.\n"
                "Above 1.0: Amplifies mouth movement."
            ),
        },
        "FaceExpressionRetargetingLipsBothEnableToggle": {
            "level": 4,
            "label": "Mouth Retargeting",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionLipsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Adjusts the transferred mouth movements to better fit the donor face.\n"
                "Can help correct differences in mouth position and shape."
            ),
        },
        "FaceExpressionRetargetingLipsMultiplierBothDecimalSlider": {
            "level": 5,
            "label": "Mouth Retargeting Strength",
            "min_value": "0.0",
            "max_value": "2.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceExpressionRetargetingLipsBothEnableToggle & FaceExpressionEnableBothToggle & FaceExpressionLipsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Adjusts the strength of mouth retargeting.\n"
                "1.0: Normal retargeting strength.\n"
                "Below 1.0: Reduces the effect.\n"
                "Above 1.0: Increases the effect."
            ),
        },
        "FaceExpressionNormalizeLipsBothEnableToggle": {
            "level": 4,
            "label": "Mouth Shape Correction",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionLipsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Applies correction to the mouth during expression transfer.\n"
                "Helps reduce unwanted changes or distortions in mouth shape."
            ),
        },
        "FaceExpressionNormalizeLipsThresholdBothDecimalSlider": {
            "level": 5,
            "label": "Mouth Correction Threshold",
            "min_value": "0.00",
            "max_value": "0.20",
            "default": "0.03",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "FaceExpressionNormalizeLipsBothEnableToggle & FaceExpressionEnableBothToggle & FaceExpressionLipsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Sets the threshold used by mouth shape correction.\n"
                "The exact effect of higher or lower values depends on how the correction is implemented."
            ),
        },
        "FaceExpressionGeneralToggle": {
            "level": 3,
            "label": "General Face Features",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Enables expression transfer for additional facial features, such as the nose, jaw, cheeks, and face contour.\n"
                "You can choose which features are included using the options below once enabled."
            ),
        },
        "FaceExpressionNeutral_GeneralDecimalSlider": {
            "level": 4,
            "label": "General Expression Strength",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.30",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionGeneralToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Controls how strongly expressions are transferred to the selected facial features.\n"
                "Lower values produce subtler changes; higher values produce more pronounced changes.\n"
                "The swapped face may already contain some expression, so values below 1.0 are generally recommended."
            ),
        },
        "FaceExpressionRelativeGeneralToggle": {
            "level": 4,
            "label": "Relative Face Animation",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionGeneralToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Makes facial movements relative to the initial position in the source image.\n"
                "Helps preserve the original face shape and reduce unwanted geometric distortions."
            ),
        },
        "FaceExpressionGeneralNoseToggle": {
            "level": 4,
            "label": "Include Nose",
            "default": True,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionGeneralToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Includes nose expressions in the transfer.",
        },
        "FaceExpressionGeneralJawToggle": {
            "level": 4,
            "label": "Include Jaw",
            "default": True,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionGeneralToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Includes jaw movements and expressions in the transfer.",
        },
        "FaceExpressionGeneralCheekToggle": {
            "level": 4,
            "label": "Include Cheek",
            "default": True,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionGeneralToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Includes cheek movements and expressions in the transfer.",
        },
        "FaceExpressionGeneralContourToggle": {
            "level": 4,
            "label": "Include Face Contour",
            "default": True,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionGeneralToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Includes changes to the face contour in the transfer.",
        },
        "FaceExpressionGeneralHeadToggle": {
            "level": 4,
            "label": "Include Upper Head",
            "default": True,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionGeneralToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Includes movement of the upper head region in the transfer.",
        },
        "FaceExpressionFriendlyFactorGeneralDecimalSlider": {
            "level": 4,
            "label": "General Movement Intensity",
            "min_value": "0.0",
            "max_value": "3.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionGeneralToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Adjusts the intensity of movements in the selected facial features.\n"
                "1.0: Normal movement intensity.\n"
                "Below 1.0: Reduces movement.\n"
                "Above 1.0: Amplifies movement."
            ),
        },
        "AutoMouthExpressionEnableToggle": {
            "level": 1,
            "label": "Enable Mouth Expression Restorer",
            "default": False,
            "exec_function": control_actions.handle_auto_mouth_toggle,
            "exec_function_args": [],
            "help": (
                "Automatically activates lip expression or face-parser mouth masks when mouth movement is detected.\n"
                "In Expression Restorer mode, this setting takes priority over the 'Mouth' settings in the face expression restorer,\n"
                "while leaving your eye configuration unchanged.\n"
                "When disabled, the face expression restorer controls mouth expressions normally."
            ),
        },
        "AutoMouthRestoreModeSelection": {
            "level": 2,
            "label": "Mouth Processing Mode",
            "options": ["Expression Restorer", "Face Parser Only"],
            "default": "Expression Restorer",
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "'Expression Restorer': Uses LivePortrait to update mouth expressions and position, when mouth movement is detected.\n"
                "Overrides the regular Mouth settings while preserving your Eye, Eyebrow, and General Face Features settings.\n"
                "⚠ Slower processing.\n\n"
                "'Face Parser Only': Applies face-parser mouth masks without transferring expressions.\n"
                "🔻 Faster processing, but similar to XSeg mouth masking.\n"
            ),
        },
        "AutoMouthOpenThresholdDecimalSlider": {
            "level": 2,
            "label": "Mouth Opening Threshold",
            "min_value": "0.01",
            "max_value": "0.99",
            "default": "0.50",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": (
                "Sets how wide the mouth must open to activate the auto-mouth feature.\n"
                "The opening ratio is calculated as the vertical gap divided by the horizontal span of the mouth.\n"
                "Lower values make detection more sensitive, allowing smaller mouth openings to trigger the feature.\n"
                "Higher values require a wider mouth opening.\n"
                "Typical conversational values are 0.20–0.50; values above 0.60 generally trigger only when the mouth is opened wide."
            ),
        },
        "AutoMouthEMAAlphaDecimalSlider": {
            "level": 2,
            "label": "Detection Smoothing",
            "min_value": "0.05",
            "max_value": "1.00",
            "default": "0.40",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": (
                "Controls how smoothly mouth detection responds to changes in detection confidence.\n"
                "Lower values apply more smoothing, reducing rapid fluctuations but making the response slower.\n"
                "Higher values respond more quickly to changes.\n"
                "1.0: No smoothing; responds immediately to each detection."
            ),
        },
        "AutoMouthExpressionStrengthDecimalSlider": {
            "level": 2,
            "label": "Mouth Expression Strength",
            "min_value": "0.10",
            "max_value": "1.50",
            "default": "1.00",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": (
                "Sets the base strength of mouth expressions when auto-mouth is active.\n"
                "The actual strength increases proportionally as the detected mouth opening exceeds the activation threshold.\n"
                "This creates a gradual transition rather than applying the full expression strength as soon as the threshold is reached."
            ),
        },
        "AutoMouthAnimationRegionSelection": {
            "level": 2,
            "label": "Expression Transfer Region",
            "options": ["lips", "all"],
            "default": "lips",
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Determines which facial regions are included in expression transfer when the Face Expression Restorer is not enabled.\n"
                "'lips': Transfers mouth movements only.\n"
                "'all': Includes both mouth and eye movements.\n"
                "When the Face Expression Restorer is enabled, its eye settings are inherited automatically."
            ),
        },
        "AutoMouthNormalizeLipsToggle": {
            "level": 2,
            "label": "Mouth Shape Correction",
            "default": True,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Corrects the mouth proportions during expression transfer to help preserve a natural-looking mouth shape.\n"
                "In Expression Restorer mode, uses the appropriate lip correction method for the selected mode."
            ),
        },
        "AutoMouthExcludeUpperTeethToggle": {
            "level": 2,
            "label": "Exclude Upper Teeth Area",
            "default": False,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Prevents the inner-mouth mask from covering the donor's upper teeth.\n"
                "Keeps the donor's teeth visible while preserving original mouth details,\n"
                "such as the tongue and mouth cavity."
            ),
        },
        "AutoMouthShowDebugOutlineToggle": {
            "level": 2,
            "label": "Show Mouth Region Outline",
            "default": False,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Draw a green outline around the mouth region on the preview frame\n"
                "for debugging. Only visible when Auto Mouth Expression is active.\n"
                "💡 Prints it on output media too"
            ),
        },
        "AutoMouthMouthParserSlider": {
            "level": 2,
            "label": "Inner Mouth Mask Expansion",
            "min_value": "0",
            "max_value": "30",
            "default": "1",
            "step": 1,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": (
                "Controls how much the inner-mouth mask expands around the mouth.\n"
                "Higher values cover a larger area; lower values keep the mask tighter.\n"
                "Overrides the Mouth slider in the Face Swap tab."
            ),
        },
        "AutoMouthUpperLipParserSlider": {
            "level": 2,
            "label": "Upper Lip Mask Expansion",
            "min_value": "0",
            "max_value": "30",
            "default": "3",
            "step": 1,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": (
                "Controls how much the upper-lip mask expands around the upper lip.\n"
                "Higher values cover a larger area; lower values keep the mask tighter.\n"
                "Overrides the Upper Lip slider in the Face Swap tab."
            ),
        },
        "AutoMouthLowerLipParserSlider": {
            "level": 2,
            "label": "Lower Lip Mask Expansion",
            "min_value": "0",
            "max_value": "30",
            "default": "8",
            "step": 1,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": (
                "Controls how much the lower-lip mask expands around the lower lip.\n"
                "Higher values cover a larger area; lower values keep the mask tighter."
            ),
        },
    },
}
