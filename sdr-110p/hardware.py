"""Find the graphics hardware and decide which PyTorch build to install."""
import os
import re
import subprocess
import sys

PYTORCH = "https://download.pytorch.org/whl/"
AMD = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/"
AMD_SDK = [AMD + n for n in (
    "rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
    "rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
    "rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl",
    "rocm-7.2.1.tar.gz")]
AMD_TORCH = [AMD + n for n in (
    "torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
    "torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl")]
# Radeon cards and Ryzen APUs that AMD lists for PyTorch on Windows.
AMD_WINDOWS = re.compile(r"RX 9070|RX 9060 XT|R9700|RX 7900 XTX|RX 7700|W7900|"
                         r"\b890M\b|\b880M\b|\b80[456]0S\b")


def _output(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def gpu_names():
    if os.name == "nt":
        text = _output(["powershell", "-NoProfile", "-Command",
                        "(Get-CimInstance Win32_VideoController).Name"])
    elif sys.platform == "darwin":
        return []
    else:
        text = "\n".join(line for line in _output(["lspci"]).splitlines()
                         if re.search("VGA|3D|Display", line))
    return [line.strip() for line in text.splitlines() if line.strip()]


def nvidia_info():
    """(name, driver version) or None."""
    text = _output(["nvidia-smi", "--query-gpu=name,driver_version",
                    "--format=csv,noheader"]).strip()
    if "," not in text:
        return None
    name, driver = text.splitlines()[0].rsplit(",", 1)
    return name.strip(), driver.strip()


def choose(names, nvidia, platform=sys.platform):
    """Return (backend, reason). Backends: cu132, cu126, xpu, rocm, default."""
    if platform == "darwin":
        return "default", "Apple Mac"
    if nvidia:
        name, driver = nvidia
        old_card = re.search(r"GTX (9|10)\d\d|GT \d|\bMX\d|Quadro [MP]|TITAN X", name, re.I)
        major = int(driver.split(".")[0]) if driver.split(".")[0].isdigit() else 0
        backend = "cu126" if old_card or major < 580 else "cu132"
        return backend, f"{name}, driver {driver}"
    for name in names:
        if platform == "win32" and re.search("AMD|Radeon", name, re.I) and AMD_WINDOWS.search(name):
            return "rocm", name
    for name in names:
        if re.search("Intel", name, re.I) and re.search(r"\bArc\b", name, re.I):
            return "xpu", name
    return "default", "no supported GPU found (using CPU): " + (", ".join(names) or "none")
