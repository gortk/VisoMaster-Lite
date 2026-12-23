# core.py
# ---------------------------------------------------------------------------
# Core Utilities for VisoMaster Lite Launcher
# ---------------------------------------------------------------------------
# Provides:
#   • Centralized filesystem path resolution via PATHS
#   • Basic runtime validation (must_exist)
#   • Theme application (True-Dark QSS)
#   • Portable subprocess helpers for Python and UV operations
# ---------------------------------------------------------------------------

from pathlib import Path
import os
import sys
import subprocess
from PySide6 import QtWidgets


# ---------- Path Resolution ----------


def resolve_paths():
    """Return all filesystem paths used by the launcher."""
    script_path = Path(__file__).resolve()
    ui_dir = script_path.parent.parent  # .../app/ui
    app_dir = ui_dir.parent  # .../app
    repo_dir = app_dir.parent  # .../VisoMaster-Lite
    base_dir = repo_dir.parent  # .../VisoMaster
    portable_dir = base_dir / "portable-files"

    return {
        "BASE_DIR": base_dir,
        "PORTABLE_DIR": portable_dir,
        "APP_DIR": repo_dir,
        "PYTHON_EXE": portable_dir / "python" / "python.exe",
        "UV_EXE": portable_dir / "uv" / "uv.exe",
        "GIT_EXE": portable_dir / "git" / "bin" / "git.exe",
        "STYLES_DIR": app_dir / "ui" / "styles",
        "LOGO_PNG": app_dir / "ui" / "core" / "media" / "visomaster_logo.png",
        "SMALL_ICON": app_dir / "ui" / "core" / "media" / "visomaster_small.png",
        "REQ_FILE": repo_dir / "requirements_cu13.txt",
        "MAIN_PY": repo_dir / "main.py",
        "DOWNLOAD_PY": repo_dir / "download_models.py",
        "OPTIMIZE_PY": app_dir / "tools" / "optimize_models.py",
        "FP16_PY": app_dir / "tools" / "convert_models_fp16.py",
        "PORTABLE_CFG": base_dir / "portable.cfg",
    }


PATHS = resolve_paths()


# ---------- Validation ----------


def must_exist(p: Path, what: str):
    """Exit early with a clear message if a required path is missing."""
    if not Path(p).exists():
        print(f"[Launcher] ERROR: Missing {what}: {p}")
        sys.exit(1)


# ---------- Theme Handling ----------


def apply_theme_to_app(app: QtWidgets.QApplication):
    """Apply the True-Dark QSS theme to the launcher."""
    qss_path = PATHS["STYLES_DIR"] / "true_dark.qss"
    if not qss_path.exists():
        print(f"[Launcher] Warning: true_dark.qss not found in {PATHS['STYLES_DIR']}")
        return
    try:
        app.setStyleSheet(qss_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[Launcher] Error applying theme: {e}")


# ---------- Subprocess Helpers ----------


def run_python(script_path: Path, args: list | None = None):
    """Run a Python script using the portable Python interpreter.

    The working directory is always set to APP_DIR (the repo root) so that
    `python -m app.ui.launcher` and similar module invocations find the `app/`
    package regardless of where the caller's cwd is.
    """
    cmd = [str(PATHS["PYTHON_EXE"]), str(script_path)] + (args or [])
    subprocess.run(cmd, cwd=str(PATHS["APP_DIR"]), shell=False)


# UV network tuning defaults.
# These can be overridden by setting environment variables before launching.
# UV_HTTP_TIMEOUT: per-request HTTP read timeout in seconds (default 120 s).
#   Increase if large wheels (torch, onnxruntime) time out on slow connections.
# UV_HTTP_RETRIES: number of retry attempts on transient network errors (default 5).
# UV_CONCURRENT_DOWNLOADS: parallel download slots (default 4).
#   Reduce to 1 on very slow / metered connections to avoid overloading the pipe.
_UV_HTTP_TIMEOUT = "120"
_UV_HTTP_RETRIES = "5"
_UV_CONCURRENT_DOWNLOADS = "4"


def _uv_env(fast_fail: bool = False) -> dict:
    """uv network tuning; existing user-provided uv environment values win."""
    env = os.environ.copy()
    env.setdefault("UV_HTTP_TIMEOUT", "30" if fast_fail else _UV_HTTP_TIMEOUT)
    env.setdefault("UV_HTTP_RETRIES", "2" if fast_fail else _UV_HTTP_RETRIES)
    env.setdefault("UV_CONCURRENT_DOWNLOADS", _UV_CONCURRENT_DOWNLOADS)
    return env


def uv_pip_install():
    """Run dependency installation using the portable uv executable.

    Passes uv network tuning via environment variables so that slow or unstable
    connections (common in portable installs) do not abort mid-install with a
    cryptic timeout error. Existing user-provided uv environment values win.

    Also installs the extra packages the app needs on top of the requirements
    file (see ``ensure_extra_dependencies``); a failure there never fails this.
    """
    result = subprocess.run(
        [
            str(PATHS["UV_EXE"]),
            "pip",
            "install",
            "-r",
            str(PATHS["REQ_FILE"]),
            "--python",
            str(PATHS["PYTHON_EXE"]),
        ],
        cwd=str(PATHS["APP_DIR"]),
        env=_uv_env(),
        check=True,
        shell=False,
    )
    ensure_extra_dependencies()
    return result


# ---------- Extra dependencies (installed automatically) ----------
#
# Packages the app uses that are not part of requirements_cu*.txt. They are
# checked in the portable interpreter on every launcher start and installed when
# missing, so a plain start of the launcher is enough.
#
# TensorRT-RTX ("TensorRT-RTX" in Providers Priority) ships as an ONNX Runtime
# plugin wheel that bundles its own runtime. It is installed with --no-deps: the
# wheel depends on the plain "onnxruntime" package, which would otherwise replace
# the onnxruntime-gpu build from the requirements file.
#
# Set VISOMASTER_SKIP_EXTRA_DEPS=1 to turn this off.
_MIN_ORT = (1, 24)


def _rtx_dist_names() -> tuple[str, str]:
    """(wheel to install, ...) matching the CUDA flavour of the requirements file."""
    cu = "cu12" if "cu12" in PATHS["REQ_FILE"].name.lower() else "cu13"
    return f"onnxruntime-ep-nv-tensorrt-rtx-{cu}", cu


def _installed_versions(names: list[str]) -> dict:
    """Versions of ``names`` in the portable interpreter ({} entry if missing)."""
    code = (
        "import json,sys,importlib.metadata as m\n"
        "out={}\n"
        "for n in sys.argv[1:]:\n"
        "    try: out[n]=m.version(n)\n"
        "    except Exception: out[n]=None\n"
        "print(json.dumps(out))"
    )
    import json

    proc = subprocess.run(
        [str(PATHS["PYTHON_EXE"]), "-c", code, *names],
        capture_output=True,
        text=True,
        shell=False,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _online(host: str = "pypi.org", port: int = 443, timeout: float = 3.0) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def ensure_extra_dependencies() -> bool:
    """Install the extra packages that are missing. True when all are present.

    Never raises: the launcher and the app keep working without them (the
    TensorRT-RTX provider simply does not show up).
    """
    if os.environ.get("VISOMASTER_SKIP_EXTRA_DEPS") == "1":
        return True
    try:
        rtx_dist, _cu = _rtx_dist_names()
        rtx_candidates = [
            "onnxruntime-ep-nv-tensorrt-rtx-cu13",
            "onnxruntime-ep-nv-tensorrt-rtx-cu12",
        ]
        versions = _installed_versions(
            ["onnx", "onnxruntime-gpu", "onnxruntime", *rtx_candidates]
        )
    except Exception as e:
        print(f"[Launcher] Could not check extra dependencies: {e}")
        return False

    # (display name, uv arguments)
    todo: list[tuple[str, list[str]]] = []
    if not versions.get("onnx"):
        todo.append(("onnx", ["onnx"]))
    if not any(versions.get(c) for c in rtx_candidates):
        todo.append((rtx_dist, ["--no-deps", rtx_dist]))

    ok = True
    if todo:
        if not _online():
            print(
                "[Launcher] Offline: skipping install of "
                + ", ".join(n for n, _ in todo)
                + " (will retry on the next start)."
            )
            ok = False
        else:
            for name, args in todo:
                print(f"[Launcher] Installing missing dependency: {name} ...")
                try:
                    subprocess.run(
                        [
                            str(PATHS["UV_EXE"]),
                            "pip",
                            "install",
                            *args,
                            "--python",
                            str(PATHS["PYTHON_EXE"]),
                        ],
                        cwd=str(PATHS["APP_DIR"]),
                        env=_uv_env(fast_fail=True),
                        check=True,
                        shell=False,
                    )
                except Exception as e:
                    print(f"[Launcher] Could not install {name}: {e}")
                    ok = False

    ort = versions.get("onnxruntime-gpu") or versions.get("onnxruntime")
    if ort:
        try:
            nums = tuple(int("".join(c for c in p if c.isdigit()) or 0) for p in ort.split(".")[:2])
        except ValueError:
            nums = (0, 0)
        if nums < _MIN_ORT:
            print(
                f"[Launcher] Note: onnxruntime {ort} is older than "
                f"{_MIN_ORT[0]}.{_MIN_ORT[1]}; the TensorRT-RTX provider needs "
                "1.24 or newer and stays hidden until the requirements pin it."
            )
    return ok
