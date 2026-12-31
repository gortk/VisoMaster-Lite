from typing import Any
import app.ui.widgets.actions.control_actions as control_actions

MASK_SHOW_OPTIONS = ["swap_mask", "diff", "texture"]
MASK_SHOW_DEFAULT = "swap_mask"

# Widgets in Face Swap tab are created from this Layout
SWAPPER_LAYOUT_DATA: Any = {  # noqa: F811
"Swapper": {
    "SwapModelSelection": {
        "level": 1,
        "label": "Swapper Model 💬",
        "options": [
            "Inswapper128",
            "AlphaFace",
            "HyperSwap1a",
            "HyperSwap1b",
            "HyperSwap1c",
        ],
        "default": "Inswapper128",
        "help": (
            "Choose which swapper model to use for face swapping.\n"
            "(VRAM costs are APPROXIMATE and only as a guide):\n\n"
            "• Inswapper128 — Fast, general-purpose; best for speed (~1–2 GB)\n"
            "• AlphaFace — Strong identity; better for angled faces (~2–3 GB)\n"
            "• HyperSwap 1a / 1b / 1c — 256px; 1a most stable, 1b often the\n"
            "  sharpest but can fail on some faces (research use only)\n"
            "\n"
            "💡 Recommended models are: AlphaFace and Inswapper128"
            ),
        },

        "SwapperResSelection": {
            "level": 2,
            "label": "Swapper Resolution",
            "options": ["128", "256", "384", "512", "Auto"],
            "default": "Auto",
            "parentSelection": "SwapModelSelection",
            "requiredSelectionValue": "Inswapper128",
            "help": (
                "Selects the resolution used to generate the swapped face.\n"
                "Higher resolutions can provide more detail but take\n"
                "longer to process. Auto selects a resolution based on\n"
                "the input image size.\n"
                "💡 Recommended to set this to 'Auto'"
            ),
        },
        "AlphaFaceResSelection": {
            "level": 2,
            "label": "Swapper Resolution",
            "options": ["256", "512", "Auto"],
            "default": "Auto",
            "parentSelection": "SwapModelSelection",
            "requiredSelectionValue": "AlphaFace",
            "help": (
                "Selects the rendering resolution for AlphaFace.\n"
                "256 is the native resolution and processes fastest.\n"
                "512 uses sub-pixel phase-shift tiling to preserve very\n"
                "fine skin and eye details, but takes about 4x longer.\n"
                "Auto selects 512 only when the face is large enough.\n"
                "💡 Recommended to set this to 'Auto'"
            ),
        },
        "HyperSwapResSelection": {
            "level": 2,
            "label": "Swapper Resolution",
            "options": ["256", "512", "Auto"],
            "default": "Auto",
            "parentSelection": "SwapModelSelection",
            "requiredSelectionValue": [["HyperSwap1a", "HyperSwap1b", "HyperSwap1c"]],
            "help": (
                "Rendering resolution for HyperSwap. 256 is native and fastest.\n"
                "512 runs four phase-shifted tiles (about 4x slower).\n"
                "Auto selects 512 only when the face is large enough."
            ),
        },
        "SecondarySwapperEnableToggle": {
            "level": 1,
            "label": "Secondary Swapper",
            "default": False,
            "help": (
                "Run a second swapper model sequentially and blend the results.\n"
                "💡 Recommended ON"
            ),
        },
        "SecondarySwapModelSelection": {
            "level": 2,
            "label": "Secondary Swapper Model",
            "options": [
                "Inswapper128",
                "AlphaFace",
                "HyperSwap1a",
                "HyperSwap1b",
                "HyperSwap1c",
            ],
            "default": "AlphaFace",
            "parentToggle": "SecondarySwapperEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Selects a secondary swapper model to blend with the\n"
                "primary model. This can protect identity in the the donor face.\n"
                "Only models that share the Inswapper128ArcFace latent space are supported.\n"
                "💡 Recommended: AlphaFace and Inswapper128, play with the order"
                 
            ),
        },
        "SecondarySwapperResSelection": {
            "level": 2,
            "label": "Secondary Swapper Resolution",
            "options": ["256", "512", "Auto"],
            "default": "Auto",
            "parentToggle": "SecondarySwapperEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Select the rendering resolution for the secondary swapper model.\n"
                "💡 Recommended set to 'Auto'"
            ),
        },
        "SecondarySwapperBlendAmountSlider": {
            "level": 2,
            "label": "Blend Amount",
            "min_value": "0",
            "max_value": "100",
            "default": "50",
            "step": 1,
            "parentToggle": "SecondarySwapperEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Controls the blend between the primary and secondary models.\n"
                "0 uses 100% primary and 0% secondary\n"
                "100 uses 0% primary and 100% secondary.\n"
                "💡 Recommended leave this at default 50"
            ),
        },
        "SecondaryTextureOnlyEnableToggle": {
            "level": 2,
            "label": "Texture Only (Anti-Ghosting)",
            "default": False,
            "parentToggle": "SecondarySwapperEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Extracts fine texture from the secondary model while retaining the primary\n"
                "model's facial shape, geometry, and color.\n" 
                "Designed to reduce double-face ghosting.\n"
                "💡 Recommended to test it per case"
            ),
        },
        "SecondaryTextureRadiusSlider": {
            "level": 3,
            "label": "Frequency Radius",
            "min_value": "1",
            "max_value": "15",
            "default": "4",
            "step": 1,
            "parentToggle": "SecondarySwapperEnableToggle & SecondaryTextureOnlyEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Lower values focus on finer details, such as skin pores.\n"
                "Higher values capture broader texture features.\n"
                "💡 Recommended leave at default"
            ),
        },
        "SecondaryTextureCoringDecimalSlider": {
            "level": 3,
            "label": "Edge Coring Limit",
            "min_value": "1.0",
            "max_value": "50.0",
            "default": "14.0",
            "decimals": 1,
            "step": 1.0,
            "parentToggle": "SecondarySwapperEnableToggle & SecondaryTextureOnlyEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Sets the soft-knee threshold for edge clamping.\n"
                "Helps prevent high-contrast edges, such as jawlines,\n"
                "hair, and irises, from bleeding into the texture,\n"
                "while preserving subtle details like skin pores.\n"
                "💡 Recommended leave at default"
            ),
        },
        "FaceAlignmentInterpolation": {
            "level": 1,
            "label": "Face Alignment Interpolation",
            "options": ["Bilinear", "Bicubic"],
            "default": "Bilinear",
            "help": (
                "Selects the interpolation method used when warping\n"
                "the face into the 512x512 alignment crop. Bicubic\n"
                "interpolation can preserve more fine detail and produce\n"
                "sharper edges, such as around the eyes, at a small\n"
                "additional processing cost.\n"
                "💡 Recommended leave at default"
            ),
        },
        "SimilarityThresholdSlider": {
            "level": 1,
            "label": "Similarity Threshold",
            "min_value": "1",
            "max_value": "100",
            "default": "60",
            "step": 1,
            "help": (
                "Sets how closely a detected face must match the\n"
                "target face to be considered a match.\n"
                "💡 Recommended leave at default"
            ),
        },
        "PreSwapSharpnessDecimalSlider": {
            "level": 1,
            "label": "Pre Swap Sharpness (1.0)",
            "min_value": "0.0",
            "max_value": "2.0",
            "default": "1.0",
            "step": 0.1,
            "decimals": 1,
            "help": (
                "Adjusts the sharpness of the original face before\n"
                "swapping. This can sometimes improve the result.\n"
                "⚠ May interfere with the 'Auto Blend Softening' inside Restorers tab."
            ),
        },
    },
    "Donor Identity Preservation": {
        "StrengthEnableToggle": {
            "level": 1,
            "label": "Donor Face Strength",
            "default": False,
            "help": (
                "Applies additional face-swapping iterations to strengthen\n"
                "the result. More passes improve identity on donor faces.\n"
                "💡 Recommended ON."
            ),
        },
        "StrengthMode2EnableToggle": {
            "level": 2,
            "label": "Mode 2 (Anti-Drift & Texture)",
            "default": False,
            "parentToggle": "StrengthEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Uses an advanced iteration mode to preserve skin texture.\n"
                "ℹ  May give better results or slightly more 'fake' results."
            ),
        },
        "StrengthAmountSlider": {
            "level": 2,
            "label": "Primary Donor Strength",
            "min_value": "0",
            "max_value": "500",
            "default": "200",
            "step": 25,
            "parentToggle": "StrengthEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Sets the number of passes for the primary model.\n"
                "100 = 1 pass.\n" 
                "0 = disables the primary model.\n"
                "ℹ  This is the primary option to make donor faces preserve their identity better.\n"
                "💡 Recommended to set this to 200"
            ),
        },
        "SecondaryStrengthAmountSlider": {
            "level": 2,
            "label": "Secondary Donor Strength",
            "min_value": "0",
            "max_value": "500",
            "default": "100",
            "step": 25,
            "parentToggle": "StrengthEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Sets the number of passes for the secondary model.\n"
                "100 = 1 pass.\n" 
                "0 = disables the primary model.\n"
                "💡 Recommended to set this to 100"
            ),
        },
        "FaceLikenessEnableToggle": {
            "level": 1,
            "label": "Face Identity Adjustment",
            "default": False,
            "help": (
                "You can push for more original or more donor face likeness"
            ),
        },
        "FaceLikenessFactorDecimalSlider": {
            "level": 2,
            "label": "Amount",
            "min_value": "-1.0",
            "max_value": "3.0",
            "default": "0.6",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceLikenessEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Controls the likeness adjustment between the donor\n"
                "face and the target face.\n"
                "More = donor face.\n"
                "Less = original face."
            ),
        },
        "FaceLikenessStrengthDecimalSlider": {
            "level": 2,
            "label": "Identity Strength",
            "min_value": "1.00",
            "max_value": "1.50",
            "default": "1.00",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "FaceLikenessEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Controls the strength of the identity adjustment\n"
                "between the donor face and the target face."
            ),
        },
    },
    "Masks": {
        "BordermaskEnableToggle": {
            "level": 1,
            "label": "Swap Border Mask",
            "default": True,  # Default to True to prevent black square around the swap when no occlusion is selected
            "help": (
                "Limits the donor face to an adjustable rectangular area.\n"
                "Use the border controls to adjust the top, bottom, left,\n"
                "and right boundaries of the donor face."
            ),
        },
        "BorderBottomSlider": {
            "level": 2,
            "label": "Bottom Border",
            "min_value": "0",
            "max_value": "100",
            "default": "10",
            "step": 1,
            "parentToggle": "BordermaskEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Crops the donor face from the bottom side."
            ),
        },
        "BottomBorderBlurSlider": {
            "level": 3,
            "label": "Bottom Border Blur",
            "min_value": "0",
            "max_value": "100",
            "default": "8",
            "step": 1,
            "parentToggle": "BordermaskEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Controls the softness of the bottom border boundary.\n"
                "Increase to create a smoother blend at the edge."
            ),
        },
        "BorderLeftSlider": {
            "level": 2,
            "label": "Left Border",
            "min_value": "0",
            "max_value": "100",
            "default": "10",
            "step": 1,
            "parentToggle": "BordermaskEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Crops the donor face from the left side."
            ),
        },
        "LeftBorderBlurSlider": {
            "level": 3,
            "label": "Left Border Blur",
            "min_value": "0",
            "max_value": "100",
            "default": "8",
            "step": 1,
            "parentToggle": "BordermaskEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Controls the softness of the left border boundary.\n"
                "Increase to create a smoother blend at the edge."
            ),
        },
        "BorderRightSlider": {
            "level": 2,
            "label": "Right Border",
            "min_value": "0",
            "max_value": "100",
            "default": "10",
            "step": 1,
            "parentToggle": "BordermaskEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Crops the donor face from the right side."
            ),
        },
        "RightBorderBlurSlider": {
            "level": 3,
            "label": "Right Border Blur",
            "min_value": "0",
            "max_value": "100",
            "default": "8",
            "step": 1,
            "parentToggle": "BordermaskEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Controls the softness of the right border boundary.\n"
                "Increase to create a smoother blend at the edge."
            ),
        },
        "BorderTopSlider": {
            "level": 2,
            "label": "Top Border",
            "min_value": "0",
            "max_value": "100",
            "default": "10",
            "step": 1,
            "parentToggle": "BordermaskEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Crops the donor face from the top side."
            ),
        },
        "TopBorderBlurSlider": {
            "level": 3,
            "label": "Top Border Blur",
            "min_value": "0",
            "max_value": "100",
            "default": "8",
            "step": 1,
            "parentToggle": "BordermaskEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Controls the softness of the top border boundary.\n"
                "Increase to create a smoother blend at the edge."
            ),
        },
        "ProfileAngleMaskEnableToggle": {
            "level": 1,
            "label": "Profile Angle Mask",
            "default": False,
            "help": "Automatically fades the far side of the face when the head is turned (profile view) to hide distortions.",
        },
        "ProfileAngleMaskThresholdSlider": {
            "level": 2,
            "label": "Angle Threshold",
            "min_value": "0",
            "max_value": "90",
            "default": "25",
            "step": 1,
            "parentToggle": "ProfileAngleMaskEnableToggle",
            "requiredToggleValue": True,
            "help": "Starting angle (degrees) to apply the mask. Lower values apply it sooner.",
        },
        "ProfileAngleMaskStrengthSlider": {
            "level": 2,
            "label": "Fade Strength",
            "min_value": "0",
            "max_value": "100",
            "default": "100",
            "step": 5,
            "parentToggle": "ProfileAngleMaskEnableToggle",
            "requiredToggleValue": True,
            "help": "Strength of the gradient fade.",
        },
        "OccluderEnableToggle": {
            "level": 1,
            "label": "Occlusion Mask",
            "default": False,
            "help": (
                "Preserves objects that overlap the original face, such\n"
                "as glasses, hands, or microphones, so they remain visible\n"
                "in front of the donor face.\n"
                "💡 Recommended ON"
            ),
            "exec_function": control_actions.handle_face_mask_state_change,
            "exec_function_args": ["OccluderEnableToggle"],
        },
        "OccluderSizeSlider": {
            "level": 2,
            "label": "Size",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "OccluderEnableToggle",
            "requiredToggleValue": True,
            "help": "Grows or shrinks the occluded region",
        },
        "OccluderTonguePriorityToggle": {
            "level": 2,
            "label": "Tongue Priority",
            "default": False,
            "parentToggle": "OccluderEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Helps protect the tongue and inner mouth from being\n"
                "masked out when increasing the Occluder mask size.\n"
                "Uses Face Parser to preserve the inner mouth area."
            ),
        },
        "DFLXSegEnableToggle": {
            "level": 1,
            "label": "DFL XSeg Occlusion Mask",
            "default": False,
            "help": (
                "Preserves things that overlap the original face, such\n"
                "as glasses, hands, microphones, etc. so they remain visible\n"
                "in front of the donor face.\n"
                "💡 Recommended ON"
            ),
            "exec_function": control_actions.handle_face_mask_state_change,
            "exec_function_args": ["DFLXSegEnableToggle"],
        },
        "XSegModelSelection": {
            "level": 2,
            "label": "XSeg Model",
            "options": ["DFL XSeg", "XSeg 3"],
            "default": "DFL XSeg",
            "parentToggle": "DFLXSegEnableToggle",
            "requiredToggleValue": True,
            "help": "Which XSeg occlusion model to use. Compare on your own footage.",
            "exec_function": control_actions.handle_xseg_model_selection_change,
            "exec_function_args": ["XSegModelSelection"],
        },
        "XSegExcludeInnerMouthToggle": {
            "level": 2,
            "label": "Inner Mouth Protection",
            "default": False,
            "parentToggle": "DFLXSegEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Helps prevent DFL XSeg from masking out the inner mouth\n"
                "area. Reduces artifacts when an open mouth is incorrectly\n"
                "identified as an obstacle."
            ),
        },
        "XSegExcludeInnerObstaclesToggle": {
            "level": 2,
            "label": "Face Obstacles Protection",
            "default": False,
            "parentToggle": "DFLXSegEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Helps prevent DFL XSeg from masking out objects that\n"
                "overlap the face, such as glasses, microphones, or hands.\n"
                "This protection applies when using positive values.\n"
                "💡 Recommended ON"
            ),
        },
        "DFLXSegSizeSlider": {
            "level": 2,
            "label": "Size",
            "min_value": "-20",
            "max_value": "20",
            "default": "0",
            "step": 1,
            "parentToggle": "DFLXSegEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Adjusts the size of the DFL XSeg occlusion mask.\n"
                "Increase to expand the masked area, or decrease to shrink it."
            ),
        },
        "OccluderXSegBlurSlider": {
            "level": 1,
            "label": "Occluder/XSeg Mask Edge Blur",
            "min_value": "0",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "OccluderEnableToggle | DFLXSegEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Controls the softness of the Occluder and DFL XSeg\n"
                "mask edges. Increase to create smoother blending\n"
                "between the donor face and masked areas."
            ),
        },
        "SegGuardEnableToggle": {
            "level": 1,
            "label": "Profile Safeguard",
            "default": False,
            "parentToggle": "OccluderEnableToggle | DFLXSegEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Prevents the face swap from disappearing when the head\n"
                "turns sharply sideways and the Occluder or XSeg mask\n"
                "incorrectly removes almost the entire face.\n"
                "When this happens, the mask is reinforced within the\n"
                "inner face area. Normal occlusion handling is preserved."
            ),
        },
        "SegGuardMinYawSlider": {
            "level": 2,
            "label": "Minimum Head Angle",
            "min_value": "0",
            "max_value": "180",
            "default": "60",
            "step": 1,
            "parentToggle": "SegGuardEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Sets the minimum head angle at which the safeguard can activate.\n"
                "0 = facing the camera\n" 
                "90 = full profile\n"
                "180 = facing away\n"
                "Lower values allow the safeguard to activate at less\n"
                "extreme angles. Higher values restrict it to more extreme\n"
                "angles. 180 effectively disables it."
            ),
        },
        "SegGuardMinFaceRatioSlider": {
            "level": 2,
            "label": "Minimum Face Area",
            "min_value": "0",
            "max_value": "100",
            "default": "10",
            "step": 1,
            "parentToggle": "SegGuardEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Sets how much of the face must remain visible in the\n"
                "mask before it is treated as a possible mask failure.\n"
                "At 10, a mask retaining less than 10% of the face area\n"
                "can trigger the safeguard. Raise this value if swaps\n"
                "still disappear. Lower it if real occlusions, such as\n"
                "hands or microphones, are incorrectly ignored.\n"
                "0 disables this check."
            ),
        },
        "HairCleanupEnableToggle": {
            "level": 1,
            "label": "Remove Forehead Hair",
            "default": False,
            "help": (
                "Erases donor hair left on the forehead and temples, down to the \n"
                "sides of the eyebrows. Eyebrows, eyes, glasses and ears are kept, \n"
                "and your target's own hair stays visible."
            ),
            "exec_function": control_actions.handle_face_mask_state_change,
            "exec_function_args": ["HairCleanupEnableToggle"],
        },
        "HairCleanupFillSelection": {
            "level": 2,
            "label": "Fill With",
            "options": ["Donor Skin", "Original Face"],
            "default": "Donor Skin",
            "parentToggle": "HairCleanupEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Donor Skin: fills with the surrounding skin of the swapped face.\n"
                "Original Face: shows the original frame's pixels instead."
            ),
        },
        "HairCleanupSensitivitySlider": {
            "level": 2,
            "label": "Strand Sensitivity",
            "min_value": "0",
            "max_value": "100",
            "default": "50",
            "step": 1,
            "parentToggle": "HairCleanupEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Higher catches fainter strands. Too high also smooths away \n"
                "shadows, moles or wrinkles on the forehead."
            ),
        },
        "HairCleanupExpandSlider": {
            "level": 2,
            "label": "Expand",
            "min_value": "0",
            "max_value": "60",
            "default": "15",
            "step": 1,
            "parentToggle": "HairCleanupEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Grows the erased area around the detected hair, in pixels. \n"
                "Raise it if a dark outline remains."
            ),
        },
        "HairCleanupBlendSlider": {
            "level": 2,
            "label": "Edge Blend",
            "min_value": "0",
            "max_value": "60",
            "default": "20",
            "step": 1,
            "parentToggle": "HairCleanupEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Blurs the border of the cleanup mask for a seamless transition \n"
                "into the face. Higher gives a wider, softer fade."
            ),
        },
        "HairCleanupShadeSlider": {
            "level": 2,
            "label": "Shade Removal",
            "min_value": "0",
            "max_value": "100",
            "default": "50",
            "step": 1,
            "parentToggle": "HairCleanupEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Lifts unnatural dark shades and shadows on the forehead and \n"
                "temples while keeping the skin texture. Works independently of \n"
                "Strength. Lower it if the face loses depth."
            ),
        },
        "HairCleanupReachSlider": {
            "level": 2,
            "label": "Side Reach",
            "min_value": "-20",
            "max_value": "60",
            "default": "10",
            "step": 1,
            "parentToggle": "HairCleanupEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "How far down the temples are cleaned, relative to the bottom \n"
                "of the eyebrows. Higher reaches lower."
            ),
        },
        "HairCleanupStrengthSlider": {
            "level": 2,
            "label": "Strength",
            "min_value": "0",
            "max_value": "100",
            "default": "56",
            "step": 1,
            "parentToggle": "HairCleanupEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Opacity of the cleanup."
            ),
        },
    },
    "Original Face": {
        "MouthParserStretchToggle": {
            "level": 1,
            "label": "Original Mouth",
            "default": False,
            "help": (
                "Adjusts the original mouth to fit the donor face.\n"
                "Repositions and scales it while preserving its shape.\n"
                "💡 Recommended ON"
            ),
        },
        "MouthParserStretchOriginalToggle": {
            "level": 2,
            "label": "Use Original Mouth",
            "default": False,
            "parentToggle": "MouthParserStretchToggle",
            "requiredToggleValue": True,
            "help": "Uses the original mouth for fit & align.",
        },
        "RestoreTongueToggle": {
            "level": 3,
            "label": "Restore Tongue",
            "default": False,
            "parentToggle": "MouthParserStretchToggle & MouthParserStretchOriginalToggle",
            "requiredToggleValue": True,
            "help": "Restores the tongue and fits it. Can falsely mix the lips in.",
        },
        "MouthParserStretchAfterToggle": {
            "level": 2,
            "label": "After Restorer",
            "default": False,
            "parentToggle": "MouthParserStretchToggle",
            "requiredToggleValue": True,
            "help": (
                "Place the mouth mask after the restorers.\n"
                "💡 Recommended ON"
            ),
        },
        "MouthParserStretchSharpenDecimalSlider": {
            "level": 2,
            "label": "Teeth Sharpen",
            "min_value": "0.00",
            "max_value": "5.00",
            "default": "0.00",
            "decimals": 2,
            "step": 0.10,
            "parentToggle": "MouthParserStretchToggle",
            "requiredToggleValue": True,
            "help": "Applies sharpness to the teeth and lip edges.",
        },
        "MouthParserStretchDecimalSlider": {
            "level": 2,
            "label": "Teeth Scale",
            "min_value": "0.90",
            "max_value": "1.20",
            "default": "1.00",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "MouthParserStretchToggle",
            "requiredToggleValue": True,
            "help": "Control the size of teeth inside the mouth.",
        },
        "FaceParserEnableToggle": {
            "level": 1,
            "label": "Original Face",
            "default": False,
            "help": (
                "Mask parts of the original face so they don't get swapped.\n"
                "In general all the options under this category will remove donor identity.\n"
                "💡 Set up 'Upper lip' and 'Lower lip' ~3 both and you have an instant mouth mask\n"
                "  for problematic angles/occlussions."
            ),
            "exec_function": control_actions.handle_face_mask_state_change,
            "exec_function_args": ["FaceParserEnableToggle"],
        },
        "FaceParserEndToggle": {
            "level": 2,
            "label": "Parse at Pipeline End",
            "default": False,
            "parentToggle": "FaceParserEnableToggle",
            "requiredToggleValue": True,
            "help": "Run the Parser Mask at Pipeline End.",
        },
        "MouthParserInsideToggle": {
            "level": 2,
            "label": "Mask Mouth Interior",
            "default": True,
            "parentToggle": "FaceParserEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Keeps the original mouth interior.\n"
                "Helps prevent it from overlapping the donor lips."
            ),
        },
        "LeftEyebrowParserSlider": {
            "level": 2,
            "label": "Left Eyebrow",
            "min_value": "0",
            "max_value": "30",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceParserEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Adjust the size of the left eyebrow mask.\n"
                "ℹ  For use on very rare occasions."
            ),
        },
        "RightEyebrowParserSlider": {
            "level": 2,
            "label": "Right Eyebrow",
            "min_value": "0",
            "max_value": "30",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceParserEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Adjust the size of the right eyebrow mask.\n"
                "ℹ  For use on very rare occasions."
            ),
        },
        "LeftEyeParserSlider": {
            "level": 2,
            "label": "Left Eye",
            "min_value": "0",
            "max_value": "30",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceParserEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Adjust the size of the left eye mask.\n"
                "ℹ  For use on very rare occasions."
            ),
        },
        "RightEyeParserSlider": {
            "level": 2,
            "label": "Right Eye",
            "min_value": "0",
            "max_value": "30",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceParserEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Adjust the size of the right eye mask.\n"
                "ℹ  For use on very rare occasions."
            ),
        },
        "EyeGlassesParserSlider": {
            "level": 2,
            "label": "EyeGlasses",
            "min_value": "0",
            "max_value": "30",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceParserEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Adjust the size of the eyeglasses mask.\n"
                "ℹ  For use on very rare occasions."
            ),
        },
        "NoseParserSlider": {
            "level": 2,
            "label": "Nose",
            "min_value": "0",
            "max_value": "30",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceParserEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Adjust the size of the nose mask.\n"
                "ℹ  For use on very rare occasions."
            ),
        },
        "MouthParserSlider": {
            "level": 2,
            "label": "Mouth Inside",
            "min_value": "0",
            "max_value": "30",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceParserEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Adjust the size of the mask of the inside of the mouth, including the tongue.\n"
                "ℹ  For use on very rare occasions."
            ),
        },
        "UpperLipParserSlider": {
            "level": 2,
            "label": "Upper Lip",
            "min_value": "0",
            "max_value": "30",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceParserEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Adjust the size of the upper lip mask.\n"
                "ℹ  For use on very rare occasions.\n"
                "💡 Set this to 3~5 to get original mouth"
            ),
        },
        "LowerLipParserSlider": {
            "level": 2,
            "label": "Lower Lip",
            "min_value": "0",
            "max_value": "30",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceParserEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Adjust the size of the lower lip mask.\n"
                "ℹ  For use on very rare occasions.\n"
                "💡 Set this to 3~5 to get original mouth"
            ),
        },
        "NeckParserSlider": {
            "level": 2,
            "label": "Chin+Jaw Edge",
            "min_value": "0",
            "max_value": "30",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceParserEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Adjust the size of the mask of the edge of the jaw and chin.\n"
                "ℹ  For use on very rare occasions."
            ),
        },
        "FaceBlurParserSlider": {
            "level": 2,
            "label": "Mouth Mask Blur",
            "min_value": "0",
            "max_value": "100",
            "default": "18",
            "step": 1,
            "parentToggle": "FaceParserEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Blending of the original mouth edges with the donor face.\n"
                "ℹ  For use on very rare occasions."
            ),
        },
        "FaceParserBlendSlider": {
            "level": 2,
            "label": "Mouth Blend",
            "min_value": "0",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceParserEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "More = donor mouth.\n"
                "Less = original mouth.\n"
                "ℹ  For use on very rare occasions."
            ),
        },
        "RestoreEyesEnableToggle": {
            "level": 1,
            "label": "Original Eyes",
            "default": False,
            "help": (
                "Controls whether the original eyes or the donor eyes will prevail in the image.\n"
                "ℹ Eyes are very important for identity preservation of the donor face.\n"
                "  If identity preservation is important, it is not a good idea to use these settings."
            ),
        },
        "RestoreEyesBlendAmountSlider": {
            "level": 2,
            "label": "Eyes Blend Amount",
            "min_value": "1",
            "max_value": "100",
            "default": "50",
            "step": 1,
            "parentToggle": "RestoreEyesEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Increase this to show more of the donor eyes. Decrease it to show more of the original eyes.\n"
                "💡 Tunning to 100 is like turning 'Original Eyes' OFF"
            ),
        },
        "RestoreEyesSizeFactorDecimalSlider": {
            "level": 2,
            "label": "Eye Mask Size",
            "min_value": "2.0",
            "max_value": "4.0",
            "default": "3.0",
            "decimals": 1,
            "step": 0.5,
            "parentToggle": "RestoreEyesEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Adjusts the size of the original eye recovery area.\n"
                "Use a lower value when the face appears zoomed out."
            ),
        },
        "RestoreEyesFeatherBlendSlider": {
            "level": 2,
            "label": "Eye Mask Blend",
            "min_value": "1",
            "max_value": "100",
            "default": "10",
            "step": 1,
            "parentToggle": "RestoreEyesEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Controls the blend between the original and donor eyes.\n"
                "Increase to show more original eyes, or decrease to show more of the donor eyes."
            ),
        },
        "RestoreXEyesRadiusFactorDecimalSlider": {
            "level": 2,
            "label": "Eye Mask Width",
            "min_value": "0.3",
            "max_value": "3.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "RestoreEyesEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Adjusts the horizontal size of the eye mask.\n"
                "Increase to make it wider, or decrease to make it narrower."
            ),  
        },
        "RestoreYEyesRadiusFactorDecimalSlider": {
            "level": 2,
            "label": "Eye Mask Height",
            "min_value": "0.3",
            "max_value": "3.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "RestoreEyesEnableToggle",
            "requiredToggleValue": True,
            "help": "Adjusts the vertical size of the eye mask. Increase to make the mask taller, or decrease to make it shorter.",
        },
        "RestoreXEyesOffsetSlider": {
            "level": 2,
            "label": "Eye Mask Horizontal Position",
            "min_value": "-300",
            "max_value": "300",
            "default": "0",
            "step": 1,
            "parentToggle": "RestoreEyesEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Moves the eye mask left or right.\n"
                "Increase to move it right, or decrease to move it left."
            ),
        },
        "RestoreYEyesOffsetSlider": {
            "level": 2,
            "label": "Eye Mask Vertical Position",
            "min_value": "-300",
            "max_value": "300",
            "default": "0",
            "step": 1,
            "parentToggle": "RestoreEyesEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Moves the eye mask up or down.\n"
                "Increase to move it down, or decrease to move it up."
            ),
        },
        "RestoreEyesSpacingOffsetSlider": {
            "level": 2,
            "label": "Eyes Mask Spacing",
            "min_value": "-200",
            "max_value": "200",
            "default": "0",
            "step": 1,
            "parentToggle": "RestoreEyesEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "ℹ It will NOT move the eyes.\n"
                "Adjusts the mask horizontal distance between the two eyes.\n"
                "Increase to move the masks of the eyes farther apart, or decrease to bring them closer together."
            ),
        },
    },
    "Textures and colors": {
        "DifferencingEnableToggle": {
            "level": 1,
            "label": "Differencing",
            "default": False,
            "help": (
                "The Differencing section controls how the software compares the donor face\n"
                "with the original face and uses that difference to create a mask.\n"
                "That mask determines how much of the donor result versus the original image is blended in different areas.\n"
                "💡 Turn this ON to get a more realistic swap preserving lights and shadows better.\n"
                "  You can use the defaults and forget about these or tamper with them."
            ),
        },
        "DifferencingLowerLimitThreshSlider": {
            "level": 2,
            "label": "Difference Lower Limit",
            "min_value": "0",
            "max_value": "100",
            "default": "30",
            "step": 1,
            "parentToggle": "DifferencingEnableToggle",
            "requiredToggleValue": True,
            "help": 'Defines lower Limit for diffing mask. Check "View Face Mask" with "mask show -> diff" to see effect.',
        },
        "DifferencingUpperLimitThreshSlider": {
            "level": 2,
            "label": "Difference Upper Limit",
            "min_value": "0",
            "max_value": "100",
            "default": "50",
            "step": 1,
            "parentToggle": "DifferencingEnableToggle",
            "requiredToggleValue": True,
            "help": 'Defines upper Limit for diffing mask. Check "View Face Mask" with "mask show -> diff" to see effect.',
        },
        "DifferencingMiddleLimitValueSlider": {
            "level": 2,
            "label": "Lower Strength",
            "min_value": "0",
            "max_value": "100",
            "default": "50",
            "step": 1,
            "parentToggle": "DifferencingEnableToggle",
            "requiredToggleValue": True,
            "help": 'Defines the blending between swap and original for pixels under "Difference Lower Limit" in transfer mask. Check "View Face Mask" with "mask show -> diff" to see effect.',
        },
        "DifferencingUpperLimitValueSlider": {
            "level": 2,
            "label": "Upper Strength",
            "min_value": "0",
            "max_value": "100",
            "default": "100",
            "step": 1,
            "parentToggle": "DifferencingEnableToggle",
            "requiredToggleValue": True,
            "help": 'Defines the blending between swap and original for pixels over "Difference Upper Limit" in transfer mask. Check "View Face Mask" with "mask show -> diff" to see effect.',
        },
        "DifferencingBlendAmountSlider": {
            "level": 2,
            "label": "Mask Blur Amount",
            "min_value": "0",
            "max_value": "100",
            "default": "16",
            "step": 1,
            "parentToggle": "DifferencingEnableToggle",
            "requiredToggleValue": True,
            "help": "Mask Blur for smoother transitions",
        },
        "TransferTextureEnableToggle": {
            "level": 1,
            "label": "Transfer Texture",
            "default": False,
            "help": (
                "Once enabled, the three settings below control the amount and appearance\n" 
                "of the original face texture BEFORE it is transferred to the donor face.\n"
                "💡 The key distinction: Texture Strength determines how much texture is transferred.\n"
                "  Gamma and Contrast determine what the original texture looks like before it is transferred."
            ),
        },
        "TransferTextureModeEnableToggle": {
            "level": 2,
            "label": "Mode 2",
            "default": False,
            "parentToggle": "TransferTextureEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Mode 2 changes how the texture-transfer process calculates gradient magnitude.\n"
                "It is an alternative calculation method, not a strength adjustment.\n"
                "⚠ Potential downside: It can create visible stripes on the face."
            ),
        },
        "TransferTextureBlendAmountSlider": {
            "level": 2,
            "label": "Texture Strength Amount",
            "min_value": "0",
            "max_value": "100",
            "default": "30",
            "step": 1,
            "parentToggle": "TransferTextureEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Controls how strongly the texture transfer is applied.\n"
                "💡 Increase if the donor face looks too smooth or lacks skin detail.\n"
                "  Decrease if the transferred texture looks excessive, rough, or unnatural."
            ),
        },
        "TransferTexturePreGammaDecimalSlider": {
            "level": 2,
            "label": "Texture Gamma Adjust",
            "min_value": "0.00",
            "max_value": "2.00",
            "default": "1.00",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "TransferTextureEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Adjusts the gamma of the original face before texture transfer.\n"
                "💡 Try adjusting it if the original face's texture is too dark or too bright.\n"
                "  Be aware that extreme values can make details disappear in shadows or highlights.\n"
            ),
        },
        "TransferTexturePreContrastDecimalSlider": {
            "level": 2,
            "label": "Texture Contrast Adjust",
            "min_value": "0.00",
            "max_value": "2.00",
            "default": "1.00",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "TransferTextureEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Adjusts the contrast of the original face before texture transfer.\n"
                "💡 Increase it if skin texture looks flat.\n"
                "  Decrease it if pores, wrinkles, or other details look too harsh.\n"
            ),
        },
        "TransferTextureClaheEnableToggle": {
            "level": 2,
            "label": "CLAHE",
            "default": False,
            "parentToggle": "TransferTextureEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "CLAHE stands for Contrast Limited Adaptive Histogram Equalization.\n"
                "It is an image-processing technique that increases local contrast\n" 
                "making fine details and texture more visible without boosting contrast\n"
                "across the entire image uniformly."
            ),
        },
        "TransferTextureClipLimitDecimalSlider": {
            "level": 3,
            "label": "CLAHE Limit",
            "min_value": "0.0",
            "max_value": "5.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "TransferTextureEnableToggle & TransferTextureClaheEnableToggle",
            "requiredToggleValue": True,
            "help": "The clip limit restricts how strongly local contrast is amplified, helping prevent noise from becoming excessively visible.",
        },
        "TransferTextureAlphaClaheDecimalSlider": {
            "level": 3,
            "label": "CLAHE Blend",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.40",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "TransferTextureEnableToggle & TransferTextureClaheEnableToggle",
            "requiredToggleValue": True,
            "help": "A lower blend gives additional texture strength without making colors too extreme",
        },
        "ExcludeOriginalVGGMaskEnableToggle": {
            "level": 2,
            "label": "VGG Mask Exclude",
            "default": False,
            "parentToggle": "TransferTextureEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Original Exclude Mask with VGG Model\n"
                "💡 Turn this ON or you will get a 'sticker pasted over the face' effect on the donor face."
            ),
        },
        "TextureUpperLimitSlider": {
            "level": 3,
            "label": "Upper Limit",
            "min_value": "0",
            "max_value": "100",
            "default": "100",
            "step": 1,
            "parentToggle": "TransferTextureEnableToggle & ExcludeOriginalVGGMaskEnableToggle",
            "requiredToggleValue": True,
            "help": 'Defines the strenght of parts over "Face Features Upper Limit" in transfer mask. Check "View Face Mask" with "mask show -> texture" to see effect.',
        },
        "TextureBlendAmountSlider": {
            "level": 3,
            "label": "VGG Mask Blur Amount",
            "min_value": "0",
            "max_value": "20",
            "default": "2",
            "step": 1,
            "parentToggle": "TransferTextureEnableToggle & ExcludeOriginalVGGMaskEnableToggle",
            "requiredToggleValue": True,
            "help": "Blur the VGG Mask for smoother transitions.",
        },
        "ExcludeVGGMaskEnableToggle": {
            "level": 3,
            "label": "VGG Mask Manipulation",
            "default": False,
            "parentToggle": "TransferTextureEnableToggle & ExcludeOriginalVGGMaskEnableToggle",
            "requiredToggleValue": True,
            "help": "Exclude Mask with VGG Model and lower limit / upper limit / strenght",
        },
        "VGGMaskThresholdSlider": {
            "level": 3,
            "label": "Threshold",
            "min_value": "0",
            "max_value": "100",
            "default": "35",
            "step": 1,
            "parentToggle": "TransferTextureEnableToggle & ExcludeOriginalVGGMaskEnableToggle & ExcludeVGGMaskEnableToggle",
            "requiredToggleValue": True,
            "help": 'Defines Limit for vgg transfer mask. Check "View Face Mask" with "mask show -> texture" to see effect.',
        },
        "ExcludeMaskEnableToggle": {
            "level": 2,
            "label": "Mask Features Exclude",
            "default": False,
            "parentToggle": "TransferTextureEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Exclude faceparts from texture transfers and uses the original swap there. Combineable with vgg mask \n"
                "💡 Recommended turning this ON to avoid losing the donor face identity"
            ),
        },
        "FaceParserTextureSlider": {
            "level": 3,
            "label": "Face Blend",
            "min_value": "0",
            "max_value": "10",
            "default": "0",
            "step": 1,
            "parentToggle": "TransferTextureEnableToggle & ExcludeMaskEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Blend amount of rest of face (without features) \n"
                "💡 Recommended setting this at default (0) to avoid losing the donor face identity"
            ),
        },
        "FaceParserBlendTextureSlider": {
            "level": 3,
            "label": "Excluded Features Blend",
            "min_value": "-100",
            "max_value": "0",
            "default": "0",
            "step": 1,
            "parentToggle": "TransferTextureEnableToggle & ExcludeMaskEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Blend Amount of Excluded Feature Areas \n"
                "💡 Recommended setting this at default (0) to avoid losing the donor face identity"
            ),
        },
        "EyebrowParserTextureSlider": {
            "level": 3,
            "label": "Eyebrows",
            "min_value": "-20",
            "max_value": "20",
            "default": "1",
            "step": 1,
            "parentToggle": "TransferTextureEnableToggle & ExcludeMaskEnableToggle",
            "requiredToggleValue": True,
            "help": "💡 Recommended setting this high (20) to avoid losing the donor face identity",
        },
        "EyeParserTextureSlider": {
            "level": 3,
            "label": "Eyes",
            "min_value": "-20",
            "max_value": "20",
            "default": "1",
            "step": 1,
            "parentToggle": "TransferTextureEnableToggle & ExcludeMaskEnableToggle",
            "requiredToggleValue": True,
            "help": "💡 Recommended setting this high (20) to avoid losing the donor face identity",
        },
        "NoseParserTextureSlider": {
            "level": 3,
            "label": "Nose",
            "min_value": "-20",
            "max_value": "20",
            "default": "1",
            "step": 1,
            "parentToggle": "TransferTextureEnableToggle & ExcludeMaskEnableToggle",
            "requiredToggleValue": True,
            "help": "💡 Recommended setting this high (20) to avoid losing the donor face identity",
        },
        "MouthParserTextureSlider": {
            "level": 3,
            "label": "Mouth",
            "min_value": "-20",
            "max_value": "20",
            "default": "1",
            "step": 1,
            "parentToggle": "TransferTextureEnableToggle & ExcludeMaskEnableToggle",
            "requiredToggleValue": True,
            "help": "💡 Recommended setting this high (20) to avoid losing the donor face identity",
        },
        "NeckParserTextureSlider": {
            "level": 3,
            "label": "Neck",
            "min_value": "-20",
            "max_value": "20",
            "default": "0",
            "step": 1,
            "parentToggle": "TransferTextureEnableToggle & ExcludeMaskEnableToggle",
            "requiredToggleValue": True,
            "help": "💡 Recommended leaving this at default 0",
        },
        "FaceParserBlurTextureSlider": {
            "level": 2,
            "label": "Texture Mask Blur",
            "min_value": "0",
            "max_value": "20",
            "default": "4",
            "step": 1,
            "parentToggle": "TransferTextureEnableToggle",
            "requiredToggleValue": True,
            "help": "Mask Blur on excluded Area Edges.",
        },
        "BgExcludeEnableToggle": {
            "level": 2,
            "label": "Background Exclude",
            "default": False,
            "parentToggle": "TransferTextureEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "The purpose of this cryptic option is to avoid transferring unwanted texture \n"
                "from areas outside the face. \n"
                "ℹ  It does NOT remove the background of the image."
            ),
        },
        "BackgroundParserTextureSlider": {
            "level": 3,
            "label": "Background",
            "min_value": "-20",
            "max_value": "0",
            "default": "0",
            "step": 1,
            "parentToggle": "TransferTextureEnableToggle & BgExcludeEnableToggle",
            "requiredToggleValue": True,
            "help": "Background reduce based on XSEG model on original face and faceparser background on donor face",
        },
        "BGExcludeBlurAmountSlider": {
            "level": 3,
            "label": "BG Blur",
            "min_value": "0",
            "max_value": "50",
            "default": "0",
            "step": 1,
            "parentToggle": "TransferTextureEnableToggle & BgExcludeEnableToggle",
            "requiredToggleValue": True,
            "help": "Background reduce based on faceparser model on original face",
        },
        "AutoColorEnableToggle": {
            "level": 1,
            "label": "AutoColor Transfer",
            "default": False,
            # Toggling color transfer must NOT trigger a single-frame refresh.
            # The refresh path mutates det_faces_data_for_display bboxes in place,
            # which corrupted the bbox passed to _detect_mouth_action_score on the
            # next refresh and broke the auto-mouth state machine on stopped frames.
            "enable_refresh_frame": False,
            "help": "Enable AutoColor Transfer: makes color of the donor face match the target better",
        },
        "AutoColorTransferTypeSelection": {
            "level": 2,
            "label": "Transfer Type",
            "options": [
                "CDF Histogram",
                "CDF Histogram (Masked)",
                "Reinhard Transfer",
                "Reinhard Transfer (Masked)",
                "AdaIN (Core Masked)",
            ],
            "default": "CDF Histogram",
            "parentToggle": "AutoColorEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Select the AutoColor transfer method type :\n"
                "CDF Histogram = Exact Cumulative Distribution Function matching in RGB space.\n"
                "CDF Histogram (Masked) = Exact CDF matching, bounded by the face mask.\n"
                "Reinhard Transfer = Mean/Variance statistical transfer in LAB color space.\n"
                "Reinhard Transfer (Masked) = Mean/Variance transfer in LAB space, ignoring padding.\n"
                "AdaIN (Core Masked) = Adaptive Instance Normalization with soft-mask erosion.\n"
                "💡 You better try the one that gives the best results and call it a day."
            ),
        },
        "AutoColorBlendAmountSlider": {
            "level": 2,
            "label": "Blend Amount",
            "min_value": "0",
            "max_value": "100",
            "default": "80",
            "step": 5,
            "parentToggle": "AutoColorEnableToggle",
            "requiredToggleValue": True,
            "help": "Adjust the blend value.",
        },
        "AutoColorTemporalEnableToggle": {
            "level": 2,
            "label": "Temporal Color Smoothing",
            "default": False,
            "parentToggle": "AutoColorEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": (
                "Smooths the colour reference of AutoColor over time (EMA) to reduce \n"
                "frame-to-frame color flicker in video. Disable it if you see \n"
                "washed-out, clipped or solarized colours.\n"
                "💡 Don't bother too much with this: turn it ON for less flickering on faces colors\n"
                "   turn OFF if you get solarized faces."
            ),
        },
        "AutoColorTemporalAlphaDecimalSlider": {
            "level": 3,
            "label": "Smoothing Speed",
            "min_value": "0.05",
            "max_value": "1.00",
            "default": "0.30",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "AutoColorEnableToggle & AutoColorTemporalEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": (
                "EMA alpha.\n"
                "Lower = smoother but slower to react to lighting changes.\n"
                "1.00 = no smoothing (acts like temporal off)."
            ),
        },
        "AutoColorTemporalMaxGainDecimalSlider": {
            "level": 3,
            "label": "Max Contrast Change",
            "min_value": "1.00",
            "max_value": "2.00",
            "default": "1.15",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "AutoColorEnableToggle & AutoColorTemporalEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": (
                "Limits how much the smoothing may stretch/compress contrast of the color reference.\n"
                "1.00 = never change contrast."
            ),
        },
        "AutoColorTemporalMaxShiftSlider": {
            "level": 3,
            "label": "Max Brightness Shift",
            "min_value": "0",
            "max_value": "60",
            "default": "12",
            "step": 1,
            "parentToggle": "AutoColorEnableToggle & AutoColorTemporalEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": "Maximum per-channel brightness offset (0-255 scale) the smoothing may apply. 0 = never shift.",
        },
        "AutoColorTemporalResetJumpSlider": {
            "level": 3,
            "label": "Scene Change Reset",
            "min_value": "5",
            "max_value": "120",
            "default": "30",
            "step": 5,
            "parentToggle": "AutoColorEnableToggle & AutoColorTemporalEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": "If the face's average color flickers by more than this, smoothing history is discarded and restarts from the current frame.",
        },
        "EndingColorTransferEnableToggle": {
            "level": 1,
            "label": "Enable Ending Color Transfer",
            "default": False,
            # Toggling color transfer must NOT trigger a single-frame refresh.
            # See AutoColorEnableToggle above for the same rationale — refresh
            # corrupted bboxes broke auto-mouth on stopped frames after color
            # transfer was toggled.
            "enable_refresh_frame": False,
            "help": "Enables a final color transfer pass after face restoration to match original skin tone.",
        },
        "EndingColorTransferTypeSelection": {
            "level": 2,
            "label": "Ending Transfer Type",
            "options": [
                "CDF Histogram",
                "CDF Histogram (Masked)",
                "Reinhard Transfer",
                "Reinhard Transfer (Masked)",
                "AdaIN (Core Masked)",
            ],
            "default": "CDF Histogram",
            "parentToggle": "EndingColorTransferEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Select the Ending AutoColor transfer method type :\n"
                "CDF Histogram = Exact Cumulative Distribution Function matching in RGB space.\n"
                "CDF Histogram (Masked) = Exact CDF matching, bounded by the face mask.\n"
                "Reinhard Transfer = Mean/Variance statistical transfer in LAB color space.\n"
                "Reinhard Transfer (Masked) = Mean/Variance transfer in LAB space, ignoring padding.\n"
                "AdaIN_Statistical (Core Masked) = Adaptive Instance Normalization with soft-mask erosion.\n"
                "💡 You better try the one that gives the best results and call it a day."
            ),
        },
        "EndingColorBlendAmountSlider": {
            "level": 2,
            "label": "Ending Blend Amount",
            "min_value": "0",
            "max_value": "100",
            "default": "100",
            "step": 1,
            "parentToggle": "EndingColorTransferEnableToggle",
            "requiredToggleValue": True,
            "help": "Intensity of the ending color transfer (0-100%).",
        },
        "ColorEnableToggle": {
            "level": 1,
            "label": "Color Adjustments",
            "default": False,
            "help": "Fine-tune the RGB color values of the swap.",
        },
        "ColorRedSlider": {
            "level": 2,
            "label": "Red",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "ColorEnableToggle",
            "requiredToggleValue": True,
            "help": "Red color adjustment",
        },
        "ColorGreenSlider": {
            "level": 2,
            "label": "Green",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "ColorEnableToggle",
            "requiredToggleValue": True,
            "help": "Green color adjustment",
        },
        "ColorBlueSlider": {
            "level": 2,
            "label": "Blue",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "ColorEnableToggle",
            "requiredToggleValue": True,
            "help": "Blue color adjustment",
        },
        "ColorBrightnessDecimalSlider": {
            "level": 2,
            "label": "Brightness",
            "min_value": "0.00",
            "max_value": "2.00",
            "default": "1.00",
            "step": 0.01,
            "decimals": 2,
            "parentToggle": "ColorEnableToggle",
            "requiredToggleValue": True,
            "help": "Changes the Brightness.",
        },
        "ColorContrastDecimalSlider": {
            "level": 2,
            "label": "Contrast",
            "min_value": "0.00",
            "max_value": "2.00",
            "default": "1.00",
            "step": 0.01,
            "decimals": 2,
            "parentToggle": "ColorEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Changes the Contrast. \n"
                "More = solarized effect \n"
                "Less = gray overlay effect \n"
            ),
        },
        "ColorSaturationDecimalSlider": {
            "level": 2,
            "label": "Saturation",
            "min_value": "0.00",
            "max_value": "2.00",
            "default": "1.00",
            "step": 0.01,
            "decimals": 2,
            "parentToggle": "ColorEnableToggle",
            "requiredToggleValue": True,
            "help": "Changes the Saturation.",
        },
        "ColorSharpnessDecimalSlider": {
            "level": 2,
            "label": "Sharpness",
            "min_value": "0.0",
            "max_value": "2.0",
            "default": "1.0",
            "step": 0.1,
            "decimals": 1,
            "parentToggle": "ColorEnableToggle",
            "requiredToggleValue": True,
            "help": ( 
                "Changes the Sharpness.\n"
                "VERY subtle effect."
            ),
        },
        "ColorGammaDecimalSlider": {
            "level": 2,
            "label": "Gamma",
            "min_value": "0.00",
            "max_value": "2.00",
            "default": "1.00",
            "step": 0.01,
            "decimals": 2,
            "parentToggle": "ColorEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Changes the Gamma.\n" 
                "More = Brighter \n"
                "Less= Darker"
            ),
        },
    },
    "Face Landmarks Correction": {
        "FaceAdjEnableToggle": {
            "level": 1,
            "label": "Face Adjustments",
            "default": False,
            "help": "This feature is to perform direct adjustments to the face landmarks found by the detector.",
        },
        "KpsAutoScaleEnableToggle": {
            "level": 2,
            "label": "Automatic Keypoints Scale 💬",
            "default": False,
            "parentToggle": "FaceAdjEnableToggle",
            "requiredToggleValue": True,
            "exec_function": control_actions.handle_kps_auto_scale_toggle,
            "exec_function_args": [],
            "help": (
                "Analyzes each target face with the 203-point landmark model and automatically \n"
                "sets Keypoints X-Axis, Y-Axis and Scale to the values that best align the \n"
                "detector keypoints with the real eye, nose and mouth positions.\n"
                "The manual Keypoints sliders are ignored while this is enabled.\n"
                "⚠Costs one extra landmark inference per face and frame. Makes recording slightly slower.\n"
                "💡 Better suited for small clips."
            ),
            },
        "KpsXSlider": {
            "level": 2,
            "label": "Keypoints X-Axis",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceAdjEnableToggle",
            "requiredToggleValue": True,
            "help": "Shifts the detection points left and right.",
        },
        "KpsYSlider": {
            "level": 2,
            "label": "Keypoints Y-Axis",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceAdjEnableToggle",
            "requiredToggleValue": True,
            "help": "Shifts the detection points up and down.",
        },
        "KpsScaleSlider": {
            "level": 2,
            "label": "Keypoints Scale",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceAdjEnableToggle",
            "requiredToggleValue": True,
            "help": "Grows and shrinks the detection point distances.",
        },
        "FaceScaleAmountSlider": {
            "level": 2,
            "label": "Face Scale Amount",
            "min_value": "-20",
            "max_value": "20",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceAdjEnableToggle",
            "requiredToggleValue": True,
            "help": "Grows and shrinks the entire face.",
        },
        "LandmarksPositionAdjEnableToggle": {
            "level": 1,
            "label": "5 - Keypoints Adjustments",
            "default": False,
            "help": (
                "These features let you perform individual adjustments \n" 
                "to the position of face landmarks found by the detector.\n"
                "💡 This feature is trial and error. Generally you will not need it \n"
                "   and will not react always in the same way. \n"
            ),
        },
        "EyeLeftXAmountSlider": {
            "level": 2,
            "label": "Left Eye:   X",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "LandmarksPositionAdjEnableToggle",
            "requiredToggleValue": True,
            "help": "Shifts the eye left detection point left and right.",
        },
        "EyeLeftYAmountSlider": {
            "level": 2,
            "label": "Left Eye:   Y",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "LandmarksPositionAdjEnableToggle",
            "requiredToggleValue": True,
            "help": "Shifts the eye left detection point up and down.",
        },
        "EyeRightXAmountSlider": {
            "level": 2,
            "label": "Right Eye:   X",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "LandmarksPositionAdjEnableToggle",
            "requiredToggleValue": True,
            "help": "Shifts the eye right detection point left and right.",
        },
        "EyeRightYAmountSlider": {
            "level": 2,
            "label": "Right Eye:   Y",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "LandmarksPositionAdjEnableToggle",
            "requiredToggleValue": True,
            "help": "Shifts the eye right detection point up and down.",
        },
        "NoseXAmountSlider": {
            "level": 2,
            "label": "Nose:   X",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "LandmarksPositionAdjEnableToggle",
            "requiredToggleValue": True,
            "help": "Shifts the nose detection point left and right.",
        },
        "NoseYAmountSlider": {
            "level": 2,
            "label": "Nose:   Y",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "LandmarksPositionAdjEnableToggle",
            "requiredToggleValue": True,
            "help": "Shifts the nose detection point up and down.",
        },
        "MouthLeftXAmountSlider": {
            "level": 2,
            "label": "Left Mouth:   X",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "LandmarksPositionAdjEnableToggle",
            "requiredToggleValue": True,
            "help": "Shifts the mouth left detection point left and right.",
        },
        "MouthLeftYAmountSlider": {
            "level": 2,
            "label": "Left Mouth:   Y",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "LandmarksPositionAdjEnableToggle",
            "requiredToggleValue": True,
            "help": "Shifts the mouth left detection point up and down.",
        },
        "MouthRightXAmountSlider": {
            "level": 2,
            "label": "Right Mouth:   X",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "LandmarksPositionAdjEnableToggle",
            "requiredToggleValue": True,
            "help": "Shifts the mouth Right detection point left and right.",
        },
        "MouthRightYAmountSlider": {
            "level": 2,
            "label": "Right Mouth:   Y",
            "min_value": "-100",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "parentToggle": "LandmarksPositionAdjEnableToggle",
            "requiredToggleValue": True,
            "help": "Shifts the mouth Right detection point up and down.",
        },
    },
    "Ending Adjustments": {
        "FinalBlendAdjEnableToggle": {
            "level": 1,
            "label": "Final Blend (Face Swap Square)",
            "default": False,
            "help": (
                "Apply a blur to the entire donor face at the end of the pipeline.\n"
                "💡 Useful when you just can't get the correct blur-blending with \n"
                "   traditional methods (like turning off restorers, or using restorer's 'Auto Restore')."
            ),
        },
        "FinalBlendAmountSlider": {
            "level": 2,
            "label": "Final Blend Amount",
            "min_value": "1",
            "max_value": "50",
            "default": "1",
            "step": 1,
            "parentToggle": "FinalBlendAdjEnableToggle",
            "requiredToggleValue": True,
            "help": "Adjust the overall final blur value applied only to the donor face square (not the entire face).",
        },
        "FinalBorderBlendEnableToggle": {
            "level": 1,
            "label": "Border Seam Blend",
            "default": False,
            "help": "Apply a localized blur strictly to the outer mask border to hide seams and hard cutoffs.",
        },
        "FinalBorderBlendAmountSlider": {
            "level": 2,
            "label": "Border Seam Blend Amount",
            "min_value": "1",
            "max_value": "50",
            "default": "5",
            "step": 1,
            "parentToggle": "FinalBorderBlendEnableToggle",
            "requiredToggleValue": True,
            "help": "Adjust the intensity and thickness of the border seam blur.",
        },
        "OverallMaskBlendAmountSlider": {
            "level": 1,
            "label": "Overall Mask Blend Amount",
            "min_value": "0",
            "max_value": "100",
            "default": "0",
            "step": 1,
            "help": "Combined masks blending distance. It is not applied to the border masks.",
        },
        "ISONoiseAutoEnableToggle": {
            "level": 1,
            "label": "Automatic ISO Noise 💬",
            "default": False,
            "exec_function": control_actions.handle_iso_auto_toggle,
            "exec_function_args": [],
            "help": (
                "Measures the noise of the target image around each face and sets \n"
                "ISO Noise Simulation, Color Noise and Grain Size so the swap gets the \n"
                "same noise as the rest of the picture.\n"
                "The three manual sliders are ignored while this is enabled; they show \n"
                "the values being used.\n"
                "💡 Works best on faces with some flat areas (skin, wall, sky). If the noise \n"
                "   cannot be measured, the last good value is kept (no noise at first).\n"
                "   Costs a small CPU analysis every few frames."
            ),
        },
        "ColorNoiseDecimalSlider": {
            "level": 1,
            "label": "ISO Noise Simulation",
            "min_value": "0.00",
            "max_value": "20.00",
            "default": "0.00",
            "step": 1.00,
            "decimals": 2,
            "help": (
                "Apply camera-like ISO noise to the swapped face.\n"
                "Mostly luminance grain, stronger in shadows, with weaker color noise.\n"
                "💡 Useful to blend the swap in amateur images with low exposure.\n"
                "   Also great for reducing the swap 'wax' effect in noisy images.\n"
                "   A constant value of ~7 is recommended."
            ),
        },
        "ISONoiseChromaSlider": {
            "level": 1,
            "label": "ISO Noise: Color Noise",
            "min_value": "0",
            "max_value": "100",
            "default": "35",
            "step": 5,
            "help": (
                "How much of the ISO noise is colored (blotchy chroma noise) instead of grey luminance grain.\n"
                "0 = pure grey grain, 100 = strong color noise. Only used when ISO Noise Simulation > 0."
            ),
        },
        "ISONoiseGrainDecimalSlider": {
            "level": 1,
            "label": "ISO Noise: Grain Size",
            "min_value": "0.00",
            "max_value": "3.00",
            "default": "0.80",
            "step": 0.10,
            "decimals": 2,
            "help": (
                "Softness / size of the grain in pixels of the target frame.\n"
                "0 = sharp pixel-level noise, ~0.8 = typical camera grain, 2+ = coarse grain.\n"
                "Only used when ISO Noise Simulation > 0."
            ),
        },
        "JPEGCompressionEnableToggle": {
            "level": 1,
            "label": "JPEG Compression Simulation",
            "default": False,
            "help": "Apply JPEG compression noise to the final image/video",
        },
        "JPEGCompressionAmountSlider": {
            "level": 2,
            "label": "Compression",
            "min_value": "1",
            "max_value": "100",
            "default": "60",
            "step": 1,
            "parentToggle": "JPEGCompressionEnableToggle",
            "requiredToggleValue": True,
            "help": "Adjust the JPEG Compression amount",
        },
        "JPEGCompressionBlendSlider": {
            "level": 2,
            "label": "Blend",
            "min_value": "1",
            "max_value": "100",
            "default": "100",
            "step": 1,
            "parentToggle": "JPEGCompressionEnableToggle",
            "requiredToggleValue": True,
            "help": "Blend Amount for Jpeg Compression",
        },
        "BlockShiftEnableToggle": {
            "level": 1,
            "label": "MPEG Compression Simulator",
            "default": False,
            "help": "Apply MPEG compression noise to the final image/video",
        },
        "BlockShiftAmountSlider": {
            "level": 2,
            "label": "Block Size",
            "min_value": "1",
            "max_value": "8",
            "default": "4",
            "step": 1,
            "parentToggle": "BlockShiftEnableToggle",
            "requiredToggleValue": True,
            "help": "Size of (Pixel) Blocks",
        },
        "BlockShiftMaxAmountSlider": {
            "level": 2,
            "label": "Shift Maximum",
            "min_value": "1",
            "max_value": "8",
            "default": "2",
            "step": 1,
            "parentToggle": "BlockShiftEnableToggle",
            "requiredToggleValue": True,
            "help": "Maximum Shift of each Block",
        },
        "BlockShiftBlendAmountSlider": {
            "level": 2,
            "label": "Blend Amount",
            "min_value": "1",
            "max_value": "100",
            "default": "50",
            "step": 1,
            "parentToggle": "BlockShiftEnableToggle",
            "requiredToggleValue": True,
            "help": "Blend Amount",
        },
    },
    "Face Re-Aging": {
        "FaceReagingEnableToggle": {
            "level": 1,
            "label": "Enable Face Re-Aging",
            "default": False,
            "help": (
                "Apply age transformation to the source face before swapping.\n"
                "Use 'Apply' to re-compute embeddings and KV maps after adjusting the age sliders."
            ),
            "exec_function": control_actions.handle_face_reaging_toggle_change,
        },
        "FaceReagingSourceAgeSlider": {
            "level": 2,
            "label": "Source Age",
            "min_value": "0",
            "max_value": "100",
            "default": "25",
            "step": 1,
            "parentToggle": "FaceReagingEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": "Approximate current age of the input face (0–100). Adjust this to match the actual age of the source person.",
        },
        "FaceReagingTargetAgeSlider": {
            "level": 2,
            "label": "Target Age",
            "min_value": "0",
            "max_value": "100",
            "default": "70",
            "step": 1,
            "parentToggle": "FaceReagingEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": "Target age to transform the input face to (0–100). Click 'Apply' after changing this value.",
            "below_row_button": {
                "label": "Apply",
                "fixed_width": 68,
                "help": "Apply the age transformation to the input face and re-compute embeddings and KV maps.",
                "exec_function": control_actions.apply_face_reaging,
            },
        },
    },
}
