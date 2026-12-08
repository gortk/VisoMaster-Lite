from typing import Any
from app.ui.widgets.actions import control_actions
from app.ui.widgets.actions import face_editor_profile_actions

FACE_EDITOR_LAYOUT_DATA: Any = {  # noqa: F811
    "": {
        "FaceEditorBeforeTypeSelection": {
            "level": 1,
            "label": "Pipeline Position",
            "options": [
                "Beginning",
                "After First Restorer",
                "After Texture Transfer",
                "After Second Restorer",
            ],
            "default": "After Second Restorer",
            "help": (
                "Selects where the Face Pose/Expression Editor runs in the pipeline.\n"
                "💡 Recommended use 'After Second Restorer' for a better result"
            ),
        },
        "FaceEditorCropScaleDecimalSlider": {
            "level": 1,
            "label": "Head Crop Size",
            "min_value": "1.50",
            "max_value": "4.00",
            "default": "2.50",
            "step": 0.05,
            "decimals": 2,
            "help": (
                "Controls how much of the frame around the head is\n"
                "included in the crop supplied to the expression and\n"
                "pose models.\n"
                "Higher values include more context, such as hair,\n"
                "shoulders, and background. Lower values make the face\n"
                "larger in the model input.\n\n"
                "Increase it if the head is cropped, especially around\n"
                "the top or chin, or when the head is heavily turned.\n"
                "Decrease it if movements look weak or the output looks\n"
                "soft.\n"
                "💡 Recommended leave this at defaults"
            ),
        },
        "FaceEditorVYRatioDecimalSlider": {
            "level": 1,
            "label": "Vertical Framing",
            "min_value": "-0.200",
            "max_value": "0.200",
            "default": "-0.125",
            "step": 0.001,
            "decimals": 3,
            "help": (
                "Shifts the crop window vertically.\n"
                "Negative values move it up\n"
                "Positive values move it down.\n"
                "Use a more negative value if the forehead or hair is\n"
                "clipped at the top. Use a less negative value if there\n"
                "is too much empty space above the head.\n"
                "💡 Recommended leave this at defaults"
            ),
        },
        "FaceEditorEnableToggle": {
            "level": 1,
            "label": "Enable Face Editor",
            "default": False,
            "help": "Enable Face Pose/Expression Editor.",
            "exec_function": control_actions.handle_face_editor_enable_toggle_change,
            "exec_function_args": ["FaceEditorEnableToggle"],
            "below_row_button": {
                "label": "🔁 Reset All Expression Editor Settings",
                "help": "Reset all face pose/expression editor values to defaults.",
                "exec_function": control_actions.reset_face_editor_expression_params,
            },
        },

        # ---------------- PROFILES ----------------
        "__sep_profiles__": {"level": 1, "type": "separator", "label": "EXPRESSION PROFILES", "help": "", "parentToggle": "FaceEditorEnableToggle", "requiredToggleValue": True},
        "FaceEditorProfileSelection": {
            "level": 2,
            "label": "Expression Profile",
            "options": lambda _main_window: face_editor_profile_actions.get_profile_names(),
            "default": "none",
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "exec_function": face_editor_profile_actions.on_profile_changed,
            "enable_refresh_frame": False,
            "help": (
                "Select a saved profile to load, or 'none' for defaults.\n"
                "ℹ   Here you can save profiles with different expressions to easily apply them back\n"
                "    or utilize them with the 'Profile Rotator' extension in batch jobs."
            ),
            "below_row_buttons": [
                {
                    "label": "Save",
                    "help": "Overwrite the selected profile with current settings.",
                    "exec_function": face_editor_profile_actions.on_save_clicked,
                },
                {
                    "label": "Save As…",
                    "help": "Save current settings to a new profile.",
                    "exec_function": face_editor_profile_actions.on_save_as_clicked,
                },
                {
                    "label": "🗑",
                    "help": "Delete the selected profile.",
                    "exec_function": face_editor_profile_actions.on_delete_clicked,
                    "fixed_width": 32,
                },
            ],
        },

        # Kept for internal use, hidden from UI
        "FaceEditorTypeSelection": {
            "level": 2,
            "label": "Face Editor Type",
            "options": ["Human-Face"],
            "default": "Human-Face",
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "hidden": True,
            "help": "Target type to be edited in Face Editor.",
        },

        # ---------------- HEAD POSE ----------------
        "__sep_head_pose__": {"level": 1, "type": "separator", "label": "HEAD POSE ‍👩‍🦰", "help": "", "parentToggle": "FaceEditorEnableToggle", "requiredToggleValue": True},
        "HeadPitchSlider": {
            "level": 2,
            "label": "Head Pitch",
            "min_value": "-15",
            "max_value": "15",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Tilts the head up or down.",
        },
        "HeadYawSlider": {
            "level": 2,
            "label": "Head Yaw",
            "min_value": "-15",
            "max_value": "15",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Turns the head left or right.",
        },
        "HeadRollSlider": {
            "level": 2,
            "label": "Head Roll",
            "min_value": "-15",
            "max_value": "15",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Rotates the head around its axis.",
        },

        # ---------------- HEAD POSITION ----------------
        "__sep_head_position__": {"level": 1, "type": "separator", "label": "HEAD POSITION 👤", "help": "", "parentToggle": "FaceEditorEnableToggle", "requiredToggleValue": True},
        "XAxisMovementDecimalSlider": {
            "level": 2,
            "label": "Horizontal Movement",
            "min_value": "-0.19",
            "max_value": "0.19",
            "default": "0.00",
            "step": 0.01,
            "decimals": 2,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Moves the head along the horizontal axis.",
        },
        "YAxisMovementDecimalSlider": {
            "level": 2,
            "label": "Vertical Movement",
            "min_value": "-0.19",
            "max_value": "0.19",
            "default": "0.00",
            "step": 0.01,
            "decimals": 2,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Moves the head along the vertical axis.",
        },
        "ZAxisMovementDecimalSlider": {
            "level": 2,
            "label": "Depth Movement",
            "min_value": "-0.90",
            "max_value": "1.20",
            "default": "1.00",
            "step": 0.01,
            "decimals": 2,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Moves the head along the depth axis.",
        },

        # ---------------- EYES & EYEBROWS ----------------
        "__sep_eyes__": {"level": 1, "type": "separator", "label": "EYES & EYEBROWS 👁", "help": "", "parentToggle": "FaceEditorEnableToggle", "requiredToggleValue": True},
        "EyesOpenRatioDecimalSlider": {
            "level": 2,
            "label": "Eyes Close ⇽⇾ Open",
            "min_value": "-0.80",
            "max_value": "0.80",
            "default": "0.00",
            "step": 0.01,
            "decimals": 2,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Changes the opening of the eyes.",
        },
        "EyeWinkDecimalSlider": {
            "level": 2,
            "label": "Eye Wink",
            "min_value": "0.00",
            "max_value": "39.00",
            "default": "0.00",
            "step": 1,
            "decimals": 2,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Makes one eye close leaving the other normal. Mostly, the left eye (right eye from subject) is used.",
        },
        "EyeGazeHorizontalDecimalSlider": {
            "level": 2,
            "label": "Eye Gaze Horizontal ⮂",
            "min_value": "-30.00",
            "max_value": "30.00",
            "default": "0.00",
            "step": 1,
            "decimals": 2,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Changes the horizontal eye gaze direction.",
        },
        "EyeGazeVerticalDecimalSlider": {
            "level": 2,
            "label": "Eye Gaze Vertical ⮃",
            "min_value": "-63.00",
            "max_value": "63.00",
            "default": "0.00",
            "step": 1,
            "decimals": 2,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Changes the vertical eye gaze direction. May move the eyes up instead of the gaze.",
        },
        "EyeBrowsDirectionDecimalSlider": {
            "level": 2,
            "label": "EyeBrows Direction",
            "min_value": "-30.00",
            "max_value": "30.00",
            "default": "0.00",
            "step": 1,
            "decimals": 2,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Changes the eyebrows direction. 'Worried' <-- --> 'Surprised'",
        },

        # ---------------- MOUTH & LIPS ----------------
        "__sep_mouth__": {"level": 1, "type": "separator", "label": "MOUTH & LIPS 👄", "help": "", "parentToggle": "FaceEditorEnableToggle", "requiredToggleValue": True},
        "LipsOpenRatioDecimalSlider": {
            "level": 2,
            "label": "Lips Close ⇽⇾ Open",
            "min_value": "-0.80",
            "max_value": "0.80",
            "default": "0.00",
            "step": 0.01,
            "decimals": 2,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Changes the opening of the lips. Can also open and close the mouth.",
        },
        "LipsCloseOpenSlider": {
            "level": 2,
            "label": "Mouth Close ⇽⇾ Open",
            "min_value": "-90",
            "max_value": "120",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Changes the closing or opening of the mouth.",
        },
        "MouthSmileDecimalSlider": {
            "level": 2,
            "label": "Mouth Smile",
            "min_value": "-0.80",
            "max_value": "1.30",
            "default": "0.00",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Changes the mouth smile.",
        },
        "MouthGrinDecimalSlider": {
            "level": 2,
            "label": "Mouth Grin",
            "min_value": "0.00",
            "max_value": "15.00",
            "default": "0.00",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Changes the mouth grin.",
        },
        "MouthPoutingDecimalSlider": {
            "level": 2,
            "label": "Mouth Pouting",
            "min_value": "-0.09",
            "max_value": "0.09",
            "default": "0.00",
            "step": 0.01,
            "decimals": 2,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Pouting the mouth.",
        },
        "MouthPursingDecimalSlider": {
            "level": 2,
            "label": "Mouth Pursing",
            "min_value": "-20.00",
            "max_value": "15.00",
            "default": "0.00",
            "step": 1,
            "decimals": 2,
            "parentToggle": "FaceEditorEnableToggle",
            "requiredToggleValue": True,
            "help": "Pursing the mouth.",
        },

        # ---------------- FACE SHAPING ----------------
        "__sep_face_shaping__": {"level": 1, "type": "separator", "label": "FACE SHAPING", "help": "", "parentToggle": "FaceEditorEnableToggle", "requiredToggleValue": True},
        "FaceShapingEnableToggle": {
            "level": 1,
            "label": "Enable Face Shaping (2D Mesh)",
            "default": False,
            "help": "Enable 2D mesh deformation for face slimming and cosmetic shaping.",
        },
        "FaceShapingPreSwapToggle": {
            "level": 2,
            "label": "Apply Before Swap (Target Prep)",
            "default": False,
            "parentToggle": "FaceShapingEnableToggle",
            "requiredToggleValue": True,
            "help": "Deforms the target face before passing it to the swapper so proportions adapt naturally.",
        },
        "FaceShapingFaceSlimSlider": {
            "level": 2,
            "label": "Face Slimming",
            "min_value": "0",
            "max_value": "100",
            "default": "50",
            "step": 1,
            "parentToggle": "FaceShapingEnableToggle",
            "requiredToggleValue": True,
            "help": "Adjusts the width of the cheeks. 50 is neutral.",
        },
        "FaceShapingChinSlimSlider": {
            "level": 2,
            "label": "Chin Slimming",
            "min_value": "0",
            "max_value": "100",
            "default": "50",
            "step": 1,
            "parentToggle": "FaceShapingEnableToggle",
            "requiredToggleValue": True,
            "help": "Adjusts the width of the lower jaw and chin. 50 is neutral.",
        },
        "FaceShapingForeheadSlider": {
            "level": 2,
            "label": "Forehead Height",
            "min_value": "0",
            "max_value": "100",
            "default": "50",
            "step": 1,
            "parentToggle": "FaceShapingEnableToggle",
            "requiredToggleValue": True,
            "help": "Adjusts the vertical height of the forehead. 50 is neutral.",
        },
        "FaceShapingChinLengthSlider": {
            "level": 2,
            "label": "Chin Length",
            "min_value": "0",
            "max_value": "100",
            "default": "50",
            "step": 1,
            "parentToggle": "FaceShapingEnableToggle",
            "requiredToggleValue": True,
            "help": "Adjusts the vertical length of the chin. 50 is neutral.",
        },
        "FaceShapingFaceLengthSlider": {
            "level": 2,
            "label": "Face Length",
            "min_value": "0",
            "max_value": "100",
            "default": "50",
            "step": 1,
            "parentToggle": "FaceShapingEnableToggle",
            "requiredToggleValue": True,
            "help": "Adjusts the overall vertical length of the face. 50 is neutral.",
        },
    }
}
