"""Find which LivePortrait model breaks on TensorRT-RTX.

Put this file in <root>\\tools\\, close the app, then run from <root>:
    python tools\\liveportrait_rtx_check.py face.jpg            (report only)
    python tools\\liveportrait_rtx_check.py face.jpg --apply    (also turn off bad FP16)
"""

import json
import os
import subprocess
import sys
import tempfile

START = os.getcwd()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

MODELS = {
    "LivePortraitMotionExtractor": "motion_extractor",
    "LivePortraitAppearanceFeatureExtractor": "appearance_feature_extractor",
    "LivePortraitStitching": "stitching",
    "LivePortraitStitchingEye": "stitching_eye",
    "LivePortraitStitchingLip": "stitching_lip",
    "LivePortraitWarpingSpade": "warping_spade",
}
LIMITS = (0.02, 0.999)  # max relative error, min cosine


def path_of(stem):
    return os.path.join(ROOT, "model_assets", "liveportrait_onnx", stem + ".onnx")


def child(name, precision, image):
    import numpy as np
    import torch  # noqa: F401  (loads the CUDA DLLs)
    import cv2
    import onnxruntime as ort
    from app.processors.utils import trt_rtx_support as rtx

    def cuda(stem, feeds):
        s = ort.InferenceSession(path_of(stem), providers=["CUDAExecutionProvider"])
        if s.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("the CUDA provider did not load")
        return dict(zip([o.name for o in s.get_outputs()], s.run(None, feeds)))

    img = cv2.imread(image)
    if img is None:
        raise RuntimeError(f"cannot read {image}")
    img = cv2.cvtColor(cv2.resize(img, (256, 256)), cv2.COLOR_BGR2RGB)
    img = (img.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
    rng = np.random.default_rng(0)

    stem = MODELS[name]
    if name in ("LivePortraitMotionExtractor", "LivePortraitAppearanceFeatureExtractor"):
        feeds = {"img": img}
    elif name == "LivePortraitWarpingSpade":
        feature = list(cuda("appearance_feature_extractor", {"img": img}).values())[0]
        kp = cuda("motion_extractor", {"img": img})["kp"].reshape(1, -1, 3)
        moved = (kp + rng.normal(0, 0.01, kp.shape)).astype(np.float32)
        feeds = {"feature_3d": feature, "kp_source": kp, "kp_driving": moved}
    else:
        probe = ort.InferenceSession(path_of(stem), providers=["CPUExecutionProvider"])
        feeds = {
            i.name: rng.uniform(-0.3, 0.3, [d if isinstance(d, int) else 1 for d in i.shape]).astype(np.float32)
            for i in probe.get_inputs()
        }
    reference = list(cuda(stem, feeds).values())

    model_path = path_of(stem)
    if precision == "fp16":
        model_path = model_path[: -len(".onnx")] + rtx.FP16_SUFFIX
        if not os.path.exists(model_path):
            return {"status": "skip", "detail": "no FP16 file"}

    options = rtx.build_options(name)
    options["nv_runtime_cache_path"] = tempfile.mkdtemp(prefix="lpcheck_")
    session = rtx.create_session(
        model_path, ort.SessionOptions(), options,
        [("CUDAExecutionProvider", {"device_id": 0})],
    )
    if rtx.EP_NAME not in session.get_providers():
        raise RuntimeError(f"not running on TensorRT-RTX: {session.get_providers()}")
    result = session.run(None, feeds)
    ok, err, cos = rtx._compare(reference, result, LIMITS)

    if name == "LivePortraitWarpingSpade":
        for tag, out in (("cuda", reference[0]), (precision, result[0])):
            picture = (np.nan_to_num(out[0]).clip(0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(ROOT, "tools", f"lp_check_{tag}.png"), picture[..., ::-1])

    return {"status": "ok" if ok else "BAD", "detail": f"error={err:.4f} cosine={cos:.5f}"}


def run(name, precision, image):
    cmd = [sys.executable, os.path.abspath(__file__), "--child", name, precision, image]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [f"exit {proc.returncode}"]
    return {"status": "CRASH", "detail": tail[0][:300]}


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    image = os.path.join(START, sys.argv[1])
    apply = "--apply" in sys.argv
    try:
        import torch  # noqa: F401
        import onnxruntime  # noqa: F401
        import cv2  # noqa: F401
    except Exception as exc:
        sys.exit(f"Cannot test with this Python ({sys.executable}).\nUse the one the app runs on. {exc}")
    from app.processors.utils import trt_rtx_support as rtx

    for name, stem in MODELS.items():
        results = {p: run(name, p, image) for p in ("fp32", "fp16")}
        for precision, r in results.items():
            print(f"{name:42} {precision}  {r['status']:5}  {r['detail']}", flush=True)

        if results["fp32"]["status"] == "CRASH":
            print("  -> could not be tested: change nothing, send this output")
        elif results["fp32"]["status"] == "BAD":
            print(f'  -> broken even in FP32: add "{name}" to trt_rtx_excluded_models in models_data.py')
        elif results["fp16"]["status"] in ("BAD", "CRASH"):
            if not apply:
                print("  -> FP16 is the problem (run again with --apply)")
                continue
            source = path_of(stem)
            meta = source[: -len(".onnx")] + rtx.FP16_SUFFIX + ".json"
            with open(meta, "w", encoding="utf-8") as fh:
                json.dump({"source": rtx._source_sig(source), "model": name,
                           "verdict": "fp32", "reason": "failed on TensorRT-RTX"}, fh)
            print("  -> FP16 switched off for this model")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        try:
            out = child(*sys.argv[2:5])
        except Exception as exc:
            out = {"status": "CRASH", "detail": str(exc)[:300]}
        print("RESULT " + json.dumps(out))
    else:
        main()
