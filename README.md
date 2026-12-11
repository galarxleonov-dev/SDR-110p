# SDR-110p

**PyLOAD architecture** · generation 1, level 1 · written in Python · test build

SDR-110p is a local AI image engine that runs on your own computer. It can
generate images from text, edit photos, inpaint, heal (remove objects), select
objects by text and repaint them, upscale and remove backgrounds. It has a
browser interface and works on NVIDIA, AMD, Intel and Apple hardware, or on
the CPU alone.

## Model number

| Part | Meaning |
|---|---|
| SDR | product line |
| 1 | generation 1 |
| 10 | upgrade level 1 |
| p | written in Python |

## The PyLOAD architecture

PyLOAD stands for **Python Load-Once, Adaptive Device**.

- **Load once.** One checkpoint is loaded a single time. Text-to-image,
  image-to-image and inpainting all reuse the same weights, so switching
  modes doesn't load the model again. The specialist models for healing,
  upscaling, selection and background removal connect to the same engine.
- **Adaptive device.** On first start the launcher detects the hardware and
  installs the matching PyTorch build (CUDA, ROCm, XPU, MPS or CPU). While it
  runs, each operation falls back when memory is short: diffusion moves model
  parts to system RAM, upscaling retries with smaller tiles, and healing
  switches to the CPU.

## Built on

SDR-110p runs existing open models; it does not train its own.

| Task | Model | Library |
|---|---|---|
| Generate, edit, inpaint | Stable Diffusion 1.x/2.x, SDXL | diffusers |
| Heal | LaMa | spandrel |
| Upscale | Real-ESRGAN and similar | spandrel |
| Autopaint selection | CLIPSeg | transformers |
| Background removal | BiRefNet, U²-Net, IS-Net | rembg |

Model files are not included in this repository. Each one has its own license.

## Start
| System | Do this |
|---|---|
| Windows | double-click `start.bat` (in a terminal: `.\start.bat`) |
| Mac / Linux | `sh start.sh` |

You do not need Python installed. The script downloads the `uv` tool from
astral.sh, which puts a private Python 3.12 inside this folder, then installs the
libraries (several GB the first time). The app opens at http://127.0.0.1:7870.
If you already have Python 3.11-3.13, `python run.py` also works.

## Add models
| Folder | For | Example |
|---|---|---|
| models/checkpoints | txt2img, img2img, inpaint, autopaint | [SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors) |
| models/inpaint | healing brush | [big-lama.pt](https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt) |
| models/upscalers | upscale | RealESRGAN_x4plus.pth from [Real-ESRGAN releases](https://github.com/xinntao/Real-ESRGAN/releases) |

Press "Refresh models" after adding files. Background removal and autopaint
selection download their own models on first use. Check each model's license.
Only load .pt/.pth/.ckpt files from sources you trust.

## Hardware
The launcher picks the PyTorch build on first start. The top bar shows what is used.

| Hardware | Support |
|---|---|
| NVIDIA GPU | Automatic |
| AMD on Windows 11 | Automatic for RX 9070/9070 XT/9060 XT, 7900 XTX, 7700, W7900, R9700 and Ryzen AI Max / AI 9 graphics. Needs Python 3.12 (start.bat) and a current AMD driver (26.2.2 is the listed one) |
| AMD on Linux | `sh start.sh --backend rocm --gfx gfx1100` (use your GPU code) |
| Intel Arc, Core Ultra with Arc graphics | Automatic |
| Apple Silicon | Automatic |
| Other CPUs and graphics | Runs on the CPU |
| NPU (Intel, AMD, Qualcomm) | Not supported |

On cards with little memory, parts of the model wait in system RAM.
One GPU is used; several GPUs are not combined. Background removal uses the CPU.
To force a choice: add `--backend cpu`, `cu132`, `cu126`, `xpu` or `rocm`.
To detect again after changing hardware, delete `.venv/backend.txt`.

## Test checklist
1. txt2img, same seed twice gives the same picture
2. img2img on a photo, low and high strength
3. Inpaint: brush an area, enter a prompt
4. Heal: brush a small object
5. Autopaint: Preview selection, fix with the brush, Paint
6. Upscale a small image
7. Remove BG, download, check transparency
8. Cancel during generation

## Known limits
- SD 1.x/2.x and SDXL checkpoints only. No Flux, LoRA, ControlNet.
- Dedicated 9-channel "inpainting" checkpoints are not supported.
- Auto type detection reads .safetensors only. For SDXL .ckpt choose "SDXL".
- Large images are processed at up to 768 px (SD) or 1024 px (SDXL) and scaled
  back, so edited areas can look soft.
- No safety filter is set up. Add one before offering the app to other people.
- Cancel works for diffusion and upscale, not for model loading, heal or bg removal.
- One job at a time. History is lost on page reload; results stay in `outputs/`.

## Use the engine in your own app
Copy `engine.py` and the lines in `requirements.txt`.
