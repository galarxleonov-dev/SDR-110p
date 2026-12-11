"""Local image engine: txt2img, img2img, inpaint, heal, autopaint, upscale, bg remove.

All methods take and return PIL images. Masks are grayscale: white = change.
Diffusion checkpoints: SD 1.x/2.x or SDXL single files.
"""
import gc
import json
import os
import struct

import numpy as np
import torch
from PIL import Image, ImageFilter
from diffusers import (
    AutoPipelineForImage2Image,
    AutoPipelineForInpainting,
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    DPMSolverSinglestepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    UniPCMultistepScheduler,
)
from spandrel import ImageModelDescriptor, MaskedImageModelDescriptor, ModelLoader


# name -> (scheduler class, options, supports Karras/exponential)
SAMPLERS = {
    "DPM++ 2M": (DPMSolverMultistepScheduler,
                 {"algorithm_type": "dpmsolver++", "solver_order": 2}, True),
    "DPM++ 2M SDE": (DPMSolverMultistepScheduler,
                     {"algorithm_type": "sde-dpmsolver++", "solver_order": 2}, True),
    "DPM++ 3M SDE": (DPMSolverMultistepScheduler,
                     {"algorithm_type": "sde-dpmsolver++", "solver_order": 3}, True),
    "DPM++ SDE": (DPMSolverSinglestepScheduler, {"lower_order_final": True}, True),
    "Euler": (EulerDiscreteScheduler, {}, True),
    "Euler a": (EulerAncestralDiscreteScheduler, {}, False),
    "UniPC": (UniPCMultistepScheduler, {}, True),
    "DDIM": (DDIMScheduler, {}, False),
}


class Cancelled(Exception):
    pass


def _device() -> str:
    forced = os.environ.get("SDR_DEVICE")
    if forced:
        return forced
    if torch.cuda.is_available():  # NVIDIA, and AMD with ROCm
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():  # Intel GPU
        return "xpu"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def detect_family(path: str) -> str:
    """Read a safetensors header to tell SD 1.x/2.x from SDXL."""
    if not path.lower().endswith(".safetensors"):
        return "sd15"  # cannot inspect safely; choose SDXL by hand if needed
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        if size > 100_000_000:
            raise ValueError("This is not a valid safetensors file")
        keys = json.loads(f.read(size))
    if any(k.startswith("conditioner.embedders.1.") for k in keys):
        return "sdxl"
    if any(k.startswith("cond_stage_model.") for k in keys):
        return "sd15"
    raise ValueError("Not an SD 1.x/2.x or SDXL checkpoint (LoRA, VAE, Flux "
                     "and other types are not supported)")


def _rgb(image: Image.Image) -> Image.Image:
    """Convert to RGB, putting transparent areas on white."""
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        return Image.alpha_composite(white, rgba).convert("RGB")
    return image.convert("RGB")


def _fit(image: Image.Image, max_side: int) -> Image.Image:
    """Limit the long side and make both sides multiples of 8."""
    ratio = min(1.0, max_side / max(image.size))
    w, h = (max(64, int(side * ratio) // 8 * 8) for side in image.size)
    return image.resize((w, h), Image.LANCZOS)


def _detail_box(box, size):
    """A roughly square area around the mask, with some surroundings."""
    left, top, right, bottom = box
    longest = max(right - left, bottom - top)
    side = longest + 2 * max(32, longest // 4)
    w, h = min(side, size[0]), min(side, size[1])
    x = min(max((left + right - w) // 2, 0), size[0] - w)
    y = min(max((top + bottom - h) // 2, 0), size[1] - h)
    return (x, y, x + w, y + h)


def _to_tensor(image: Image.Image, device: str) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    if array.ndim == 2:
        array = array[..., None]
    return torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0).to(device)


def _to_image(tensor: torch.Tensor) -> Image.Image:
    array = tensor[0].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy()
    return Image.fromarray((array * 255).round().astype(np.uint8))


class ImageEngine:
    def __init__(self, device: str | None = None):
        self.device = device or _device()
        # LaMa uses FFT operations that are unreliable on Apple's MPS.
        self.heal_device = "cpu" if self.device == "mps" else self.device
        self.pipe = None
        self.family = None
        self.max_side = 768
        self.upscaler = None
        self.healer = None
        self._segmenter = None
        self._bg = None
        self.progress = None  # (done, total) while a job reports steps
        self.cancel_requested = False
        self.offload = False  # keep model parts in system RAM until needed
        self.gpu_name, self.vram = "", 0.0
        if self.device in ("cuda", "xpu"):
            props = getattr(torch, self.device).get_device_properties(0)
            self.gpu_name = props.name
            self.vram = props.total_memory / 1024**3

    def describe(self) -> str:
        if self.device in ("cuda", "xpu"):
            mode = ", using system RAM too" if self.offload else ""
            return f"{self.gpu_name} ({self.vram:.1f} GB{mode})"
        return {"mps": "Apple GPU", "cpu": "CPU (slow)"}.get(self.device, self.device)

    def _apply_offload(self, pipe):
        pipe.enable_model_cpu_offload(device=self.device)
        pipe.vae.enable_tiling()

    # ---------- loading ----------
    def _free(self):
        gc.collect()
        if self.device in ("cuda", "xpu", "mps"):
            getattr(torch, self.device).empty_cache()

    def load_checkpoint(self, path: str, family: str = "auto"):
        """family is 'auto', 'sd15' or 'sdxl'."""
        if family == "auto":
            family = detect_family(path)
        classes = {"sd15": StableDiffusionPipeline, "sdxl": StableDiffusionXLPipeline}
        self.pipe = self.family = None
        self._free()  # release the old model before loading the new one
        # GTX 16-series cards can return black images with half precision.
        half = self.device in ("cuda", "xpu") and "GTX 16" not in self.gpu_name
        dtype = torch.float16 if half else torch.float32
        pipe = classes[family].from_single_file(path, torch_dtype=dtype)
        needed = 12 if family == "sdxl" else 6  # GB of graphics memory
        self.offload = self.device in ("cuda", "xpu") and self.vram < needed
        if self.offload:
            self._apply_offload(pipe)
        else:
            pipe.to(self.device)
        self.pipe = pipe
        self.family = family
        self._scheduler_config = self.pipe.scheduler.config
        self._default_scheduler = self.pipe.scheduler
        self.max_side = 1024 if family == "sdxl" else 768

    def set_sampler(self, name: str = "DPM++ 2M", schedule: str = "karras"):
        """schedule is 'normal', 'karras' or 'exponential'."""
        pipe = self._need(self.pipe, "checkpoint")
        if name == "Model default":
            pipe.scheduler = self._default_scheduler
            return
        cls, options, has_schedules = SAMPLERS[name]
        options = dict(options)
        if has_schedules:
            options["use_karras_sigmas"] = schedule == "karras"
            options["use_exponential_sigmas"] = schedule == "exponential"
        pipe.scheduler = cls.from_config(self._scheduler_config, **options)

    def load_upscaler(self, path: str):
        self.upscaler = None
        model = ModelLoader().load_from_file(path)
        if not isinstance(model, ImageModelDescriptor):
            raise ValueError("Not an upscale/restoration model")
        self.upscaler = model.to(self.device).eval()

    def load_healer(self, path: str):
        """LaMa model, for example big-lama.pt."""
        self.healer = None
        model = ModelLoader().load_from_file(path)
        if not isinstance(model, MaskedImageModelDescriptor):
            raise ValueError("Not a healing (LaMa) model")
        self.healer = model.to(self.heal_device).eval()

    def _need(self, model, name: str):
        if model is None:
            raise RuntimeError(f"Load a {name} first")
        return model

    # ---------- progress and cancel ----------
    def _check_cancel(self):
        if self.cancel_requested:
            raise Cancelled("Cancelled")

    def _on_step(self, pipe, step, timestep, kwargs):
        self.progress = (step + 1, pipe.num_timesteps)
        if self.cancel_requested:
            pipe._interrupt = True
        return kwargs

    def _run(self, pipe, seed, **kwargs):
        def attempt():
            if self.offload:
                self._apply_offload(pipe)
            generator = None if seed is None else torch.Generator("cpu").manual_seed(seed)
            return pipe(generator=generator, callback_on_step_end=self._on_step,
                        **kwargs).images[0]

        try:
            result = attempt()
        except RuntimeError as error:
            if (self.offload or self.device not in ("cuda", "xpu")
                    or "out of memory" not in str(error).lower()):
                raise
            print("Graphics memory is full; retrying with system RAM")
            self.offload = True
            self._free()
            result = attempt()
        self._check_cancel()
        return result

    def _derived(self, auto_class):
        base = self._need(self.pipe, "checkpoint")
        return auto_class.from_pipe(base, torch_dtype=base.dtype)

    # ---------- diffusion ----------
    def generate(self, prompt, negative="", width=512, height=512,
                 steps=30, cfg=7.0, seed=None) -> Image.Image:
        pipe = self._need(self.pipe, "checkpoint")
        return self._run(pipe, seed, prompt=prompt, negative_prompt=negative,
                         width=width // 8 * 8, height=height // 8 * 8,
                         num_inference_steps=steps, guidance_scale=cfg)

    def edit(self, image, prompt, negative="", strength=0.6,
             steps=30, cfg=7.0, seed=None) -> Image.Image:
        if int(steps * strength) < 1:
            raise ValueError("Raise steps or strength (steps x strength must be at least 1)")
        pipe = self._derived(AutoPipelineForImage2Image)
        image = _rgb(image)
        result = self._run(pipe, seed, prompt=prompt, negative_prompt=negative,
                           image=_fit(image, self.max_side), strength=strength,
                           num_inference_steps=steps, guidance_scale=cfg)
        return result.resize(image.size, Image.LANCZOS)

    def inpaint(self, image, mask, prompt, negative="", strength=0.9,
                steps=30, cfg=7.0, seed=None, only_masked=True) -> Image.Image:
        """only_masked redraws just the painted area at the model's full
        resolution, which matters for small things such as faces."""
        if int(steps * strength) < 1:
            raise ValueError("Raise steps or strength (steps x strength must be at least 1)")
        mask = mask.convert("L").resize(image.size)
        if mask.getbbox() is None:
            raise ValueError("The mask is empty: paint over the area first")
        pipe = self._derived(AutoPipelineForInpainting)
        image = _rgb(image)
        if only_masked:
            area = _detail_box(mask.getbbox(), image.size)
        else:
            area = (0, 0, *image.size)
        crop, crop_mask = image.crop(area), mask.crop(area)
        if only_masked:
            native = 1024 if self.family == "sdxl" else 512
            ratio = native / max(crop.size)  # enlarges small areas
            size = tuple(max(64, round(side * ratio / 8) * 8) for side in crop.size)
            work = crop.resize(size, Image.LANCZOS)
        else:
            work = _fit(crop, self.max_side)
        result = self._run(pipe, seed, prompt=prompt, negative_prompt=negative,
                           image=work, mask_image=crop_mask.resize(work.size),
                           width=work.width, height=work.height, strength=strength,
                           num_inference_steps=steps, guidance_scale=cfg)
        # Soft edge; pixels well outside the mask stay untouched.
        soft = crop_mask.filter(ImageFilter.GaussianBlur(3))
        patch = Image.composite(result.resize(crop.size, Image.LANCZOS), crop, soft)
        output = image.copy()
        output.paste(patch, area[:2])
        return output

    # ---------- healing brush ----------
    @torch.inference_mode()
    def heal(self, image, mask) -> Image.Image:
        model = self._need(self.healer, "healing model")
        image = _rgb(image)
        mask = mask.convert("L").resize(image.size).point(lambda p: 255 if p > 127 else 0)
        box = mask.getbbox()
        if box is None:
            raise ValueError("The mask is empty: paint over the area first")
        # Work on the painted area plus context, which saves a lot of memory.
        pad = max(128, max(box[2] - box[0], box[3] - box[1]))
        area = (max(box[0] - pad, 0), max(box[1] - pad, 0),
                min(box[2] + pad, image.width), min(box[3] + pad, image.height))
        crop, crop_mask = image.crop(area), mask.crop(area)
        def fill(device):
            return model(_to_tensor(crop, device), _to_tensor(crop_mask, device))

        try:
            output = fill(self.heal_device)
        except RuntimeError as error:
            if self.heal_device == "cpu":
                raise
            print(f"Healing on {self.heal_device} failed ({error}); using the CPU")
            self.heal_device = "cpu"
            model.to("cpu")
            output = fill("cpu")
        healed = _to_image(output).crop((0, 0, *crop.size))
        result = image.copy()
        result.paste(Image.composite(healed, crop, crop_mask), area[:2])
        return result

    # ---------- autopaint ----------
    @torch.inference_mode()
    def auto_mask(self, image, target: str, threshold=0.4, grow=15) -> Image.Image:
        """Find `target` (e.g. 'shirt') with CLIPSeg. Downloads it on first use."""
        if not target.strip():
            raise ValueError("Type what to select, for example: shirt")
        if self._segmenter is None:
            from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
            name = "CIDAS/clipseg-rd64-refined"
            self._segmenter = (
                CLIPSegProcessor.from_pretrained(name),
                CLIPSegForImageSegmentation.from_pretrained(name).to(self.device).eval(),
            )
        processor, model = self._segmenter
        inputs = processor(text=[target], images=[_rgb(image)],
                           return_tensors="pt", padding=True).to(self.device)
        scores = torch.sigmoid(model(**inputs).logits).squeeze().float().cpu().numpy()
        mask = Image.fromarray((scores > threshold).astype(np.uint8) * 255)
        mask = mask.resize(image.size, Image.NEAREST)
        if mask.getbbox() is None:
            raise ValueError(f"Could not find '{target}'. Try other words or a lower threshold")
        return mask.filter(ImageFilter.MaxFilter(grow)) if grow > 1 else mask

    # ---------- upscale ----------
    def upscale(self, image, tile=256, overlap=16) -> Image.Image:
        """Upscale, trying smaller tiles if memory runs out."""
        while True:
            try:
                return self._upscale(image, tile, overlap)
            except RuntimeError as error:
                if "out of memory" not in str(error).lower() or tile <= 64:
                    raise
                tile //= 2
                print(f"Out of memory; retrying with tile size {tile}")
                self._free()

    @torch.inference_mode()
    def _upscale(self, image, tile, overlap) -> Image.Image:
        """Upscale in tiles so large images fit in memory. Keeps transparency."""
        model = self._need(self.upscaler, "upscale model")
        alpha = None
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            alpha = image.convert("RGBA").getchannel("A")
        source = _to_tensor(_rgb(image), self.device)
        _, _, h, w = source.shape
        s = model.scale
        if h * s * w * s > 64_000_000:
            raise ValueError("Result would be over 64 megapixels; use a smaller image")
        output = torch.zeros((1, 3, h * s, w * s))
        total = len(range(0, h, tile)) * len(range(0, w, tile))
        done = 0
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                self._check_cancel()
                # Read a little extra around each tile to hide the seams.
                top, left = max(y - overlap, 0), max(x - overlap, 0)
                bottom, right = min(y + tile + overlap, h), min(x + tile + overlap, w)
                piece = model(source[:, :, top:bottom, left:right]).cpu()
                th, tw = min(tile, h - y), min(tile, w - x)
                oy, ox = (y - top) * s, (x - left) * s
                output[:, :, y * s:(y + th) * s, x * s:(x + tw) * s] = \
                    piece[:, :, oy:oy + th * s, ox:ox + tw * s]
                done += 1
                self.progress = (done, total)
        result = _to_image(output)
        if alpha is not None:
            result.putalpha(alpha.resize(result.size, Image.LANCZOS))
        return result

    # ---------- background removal ----------
    def remove_background(self, image, model="birefnet-general") -> Image.Image:
        """Return an RGBA image with a transparent background (uses rembg)."""
        from rembg import new_session, remove
        if self._bg is None or self._bg[0] != model:
            self._bg = None
            self._bg = (model, new_session(model))
        return remove(_rgb(image), session=self._bg[1])
