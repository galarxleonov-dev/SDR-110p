"""One command: set up a private environment (first time), then start the app.

    start.bat / sh start.sh          (no Python needed)
    python run.py                    (if you have Python 3.11-3.13)

The PyTorch build that matches your graphics card is chosen automatically.
Options:
    --backend cpu|cu132|cu126|xpu|rocm   choose it yourself
    --gfx gfx1100                        AMD GPU code, needed for rocm on Linux
    --torch-index URL                    use a specific PyTorch index
"""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import hardware

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
MARKER = VENV / "installed.txt"
BACKEND = VENV / "backend.txt"


def run(*command):
    subprocess.check_call([str(c) for c in command])


def take_option(args, name):
    if name not in args:
        return None
    i = args.index(name)
    if i + 1 >= len(args):
        sys.exit(name + " needs a value")
    value = args[i + 1]
    del args[i:i + 2]
    return value


def torch_version():
    result = subprocess.run([str(PYTHON), "-c", "import torch; print(torch.__version__)"],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else ""


def venv_python_version():
    result = subprocess.run(
        [str(PYTHON), "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
        capture_output=True, text=True)
    return result.stdout.strip()


def pip(*args):
    run(PYTHON, "-m", "pip", *args)


def install_torch(backend, gfx, index):
    """Make sure the PyTorch build for this backend is installed."""
    current = torch_version()
    if backend == "default" and not index:
        return  # requirements.txt installs the standard build
    tag = {"cu132": "+cu132", "cu126": "+cu126", "xpu": "+xpu", "rocm": "+rocm"}.get(backend)
    if not index and tag and tag in current:
        return
    if backend == "cpu" and not index and current and "+cu" not in current \
            and "+rocm" not in current and "+xpu" not in current:
        return
    windows_amd = backend == "rocm" and os.name == "nt" and not index
    if windows_amd and venv_python_version() != "3.12":
        sys.exit("AMD on Windows needs Python 3.12. Delete the .venv folder, then run start.bat.")
    if backend == "rocm" and os.name != "nt" and not index and not gfx:
        sys.exit("AMD on Linux: add --gfx with your GPU code (for example --gfx gfx1100). See README.")

    print(f"Installing PyTorch for: {backend} (this is a large download)")
    if current:
        pip("uninstall", "-y", "torch", "torchvision")
    if index:
        pip("install", "torch", "torchvision", "--index-url", index)
    elif windows_amd:
        pip("install", "--no-cache-dir", *hardware.AMD_SDK)
        pip("install", "--no-cache-dir", *hardware.AMD_TORCH)
    elif backend == "rocm":
        pip("install", "--index-url", "https://stable.repo.amd.com/rocm/whl-next/",
            f"torch[device-{gfx}]==2.15.0+rocm10.2.0",
            f"torchvision[device-{gfx}]==0.29.2+rocm10.2.0")
    elif backend == "cu126":
        pip("install", "torch==2.14.0", "torchvision", "--index-url", hardware.PYTORCH + "cu126")
    elif backend == "cpu" and sys.platform == "darwin":
        pip("install", "torch", "torchvision")
    else:
        pip("install", "torch", "torchvision", "--index-url", hardware.PYTORCH + backend)


def main():
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        sys.exit("This Python (" + sys.version.split()[0] + ") is not supported. Run start.bat "
                 "(Windows) or sh start.sh (Mac/Linux) to get the right one automatically.")
    args = sys.argv[1:]
    index = take_option(args, "--torch-index")
    chosen = take_option(args, "--backend")
    gfx = take_option(args, "--gfx")
    if chosen not in (None, "cpu", "cu132", "cu126", "xpu", "rocm"):
        sys.exit("--backend must be cpu, cu132, cu126, xpu or rocm")

    try:
        if not PYTHON.exists() or subprocess.call(
                [str(PYTHON), "-m", "pip", "--version"], stdout=subprocess.DEVNULL):
            print("Creating environment ...")
            run(sys.executable, "-m", "venv", "--clear", VENV)

        saved = BACKEND.read_text().split() if BACKEND.exists() else []
        if chosen:
            backend = chosen
        elif saved and not index:
            backend = saved[0]
        else:
            backend, reason = hardware.choose(hardware.gpu_names(), hardware.nvidia_info())
            print(f"Hardware: {reason}")
        if index or chosen or not saved:
            install_torch(backend, gfx, index)

        wanted = hashlib.sha256((ROOT / "requirements.txt").read_bytes()).hexdigest()
        installed = MARKER.read_text() if MARKER.exists() else ""
        if installed != wanted or not torch_version():
            print("Installing libraries (several GB the first time) ...")
            pip("install", "-r", ROOT / "requirements.txt")
            MARKER.write_text(wanted)
        BACKEND.write_text(backend)
        sys.exit(subprocess.call([str(PYTHON), str(ROOT / "app.py"), *args]))
    except subprocess.CalledProcessError:
        sys.exit("Setup failed. Copy the error above and send it for help. "
                 "To run on the processor only, add: --backend cpu")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
