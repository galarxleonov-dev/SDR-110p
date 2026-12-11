"""Local web server that connects the browser UI to the engine."""
import argparse
import base64
import io
import json
import os
import random
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODELS = {k: ROOT / "models" / k for k in ("checkpoints", "upscalers", "inpaint")}
OUTPUTS = ROOT / "outputs"
EXTENSIONS = {".safetensors", ".ckpt", ".pt", ".pth"}
BG_MODELS = ["birefnet-general", "birefnet-general-lite", "isnet-general-use", "u2net"]
MAX_BODY = 150_000_000
SAMPLER_NAMES = ["DPM++ 2M", "DPM++ 2M SDE", "DPM++ 3M SDE", "DPM++ SDE",
                 "Euler", "Euler a", "UniPC", "DDIM", "Model default"]

engine = None
engine_error = None
loaded = {}  # model slot -> (file name, family)
job_lock = threading.Lock()


def start_engine():
    global engine, engine_error
    try:
        from engine import ImageEngine
        engine = ImageEngine()
    except Exception as e:
        traceback.print_exc()
        engine_error = f"Engine failed to start: {e}"


def list_models():
    return {kind: sorted(p.name for p in folder.glob("*") if p.suffix.lower() in EXTENSIONS)
            for kind, folder in MODELS.items()}


def ensure_model(kind, name, family="auto"):
    if name not in list_models()[kind]:
        raise ValueError(f"Put a model file in models/{kind} and select it")
    if loaded.get(kind) == (name, family):
        return
    loaded.pop(kind, None)
    path = str(MODELS[kind] / name)
    print(f"Loading {name} ...")
    if kind == "checkpoints":
        engine.load_checkpoint(path, family)
    elif kind == "upscalers":
        engine.load_upscaler(path)
    else:
        engine.load_healer(path)
    loaded[kind] = (name, family)


def decode(data_url, what="image"):
    if not data_url:
        raise ValueError(f"No {what}: open or generate an image first")
    raw = base64.b64decode(data_url.split(",", 1)[1])
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
    image.load()
    return image


def encode(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def number(body, key, default, low, high, kind=float):
    value = body.get(key)
    value = default if value in (None, "") else kind(float(value))
    if not low <= value <= high:
        raise ValueError(f"{key} must be between {low} and {high}")
    return value


def run_job(body):
    action = body.get("action")
    prompt = str(body.get("prompt", ""))
    seed = None
    diffusion = {}
    if action in ("txt2img", "img2img", "inpaint", "autopaint"):
        seed = body.get("seed")
        seed = random.randrange(2**31) if seed in (None, "") else int(seed)
        diffusion = dict(
            negative=str(body.get("negative", "")),
            steps=number(body, "steps", 30, 1, 150, int),
            cfg=number(body, "cfg", 7.0, 0, 30),
            seed=seed,
        )
    used_seed = None

    def checkpoint():
        family = body.get("family", "auto")
        if family not in ("auto", "sd15", "sdxl"):
            raise ValueError("Unknown model type")
        ensure_model("checkpoints", body.get("checkpoint"), family)
        sampler = body.get("sampler", "DPM++ 2M")
        schedule = body.get("schedule", "karras")
        if sampler not in SAMPLER_NAMES or schedule not in ("normal", "karras", "exponential"):
            raise ValueError("Unknown sampler or schedule")
        engine.set_sampler(sampler, schedule)

    if action == "txt2img":
        checkpoint()
        result = engine.generate(prompt,
                                 width=number(body, "width", 512, 256, 2048, int),
                                 height=number(body, "height", 512, 256, 2048, int),
                                 **diffusion)
        used_seed = seed
    elif action == "img2img":
        image = decode(body.get("image"))
        checkpoint()
        result = engine.edit(image, prompt,
                             strength=number(body, "strength", 0.6, 0.05, 1), **diffusion)
        used_seed = seed
    elif action in ("inpaint", "autopaint"):
        image = decode(body.get("image"))
        if body.get("mask"):
            mask = decode(body["mask"], "mask")
        elif action == "autopaint":
            mask = engine.auto_mask(image, str(body.get("target", "")),
                                    threshold=number(body, "threshold", 0.4, 0.05, 0.95))
        else:
            raise ValueError("Paint over the area to change first")
        checkpoint()
        result = engine.inpaint(image, mask, prompt,
                                strength=number(body, "strength", 0.9, 0.05, 1),
                                only_masked=bool(body.get("onlyMasked", True)), **diffusion)
        used_seed = seed
    elif action == "select":
        image = decode(body.get("image"))
        mask = engine.auto_mask(image, str(body.get("target", "")),
                                threshold=number(body, "threshold", 0.4, 0.05, 0.95))
        return {"mask": encode(mask)}
    elif action == "heal":
        image = decode(body.get("image"))
        if not body.get("mask"):
            raise ValueError("Paint over the thing to remove first")
        mask = decode(body["mask"], "mask")
        ensure_model("inpaint", body.get("healer"))
        result = engine.heal(image, mask)
        if image.mode == "RGBA":  # keep an existing transparent background
            result.putalpha(image.getchannel("A"))
    elif action == "upscale":
        image = decode(body.get("image"))
        ensure_model("upscalers", body.get("upscaler"))
        result = engine.upscale(image, tile=number(body, "tile", 256, 64, 1024, int))
    elif action == "removebg":
        image = decode(body.get("image"))
        name = body.get("bgmodel", BG_MODELS[0])
        if name not in BG_MODELS:
            raise ValueError("Unknown background model")
        result = engine.remove_background(image, name)
    else:
        raise ValueError("Unknown action")

    OUTPUTS.mkdir(exist_ok=True)
    file = OUTPUTS / f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 10**6:06d}-{action}.png"
    result.save(file)
    return {"image": encode(result), "seed": used_seed, "saved": f"outputs/{file.name}"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, data, content_type="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def local_request(self):
        # Blocks other websites from reaching this server (DNS rebinding).
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        if not self.local_request():
            return self.send(403, {"error": "Forbidden"})
        if self.path == "/":
            return self.send(200, (ROOT / "web" / "index.html").read_bytes(),
                             "text/html; charset=utf-8")
        if self.path == "/api/status":
            return self.send(200, {
                "device": getattr(engine, "device", None),
                "hardware": engine.describe() if engine else None,
                "error": engine_error,
                "models": list_models(),
                "bgModels": BG_MODELS,
                "busy": job_lock.locked(),
                "progress": getattr(engine, "progress", None),
            })
        self.send(404, {"error": "Not found"})

    def do_POST(self):
        # Requiring JSON stops cross-site form posts.
        if not self.local_request() or self.headers.get("Content-Type") != "application/json":
            return self.send(403, {"error": "Forbidden"})
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_BODY:
            self.close_connection = True
            return self.send(413, {"error": "Image is too large"})
        raw = self.rfile.read(length)
        if self.path == "/api/cancel":
            if engine and job_lock.locked():
                engine.cancel_requested = True
            return self.send(200, {})
        if self.path != "/api/run":
            return self.send(404, {"error": "Not found"})
        if engine is None:
            return self.send(500, {"error": engine_error or "Engine is not ready"})
        if not job_lock.acquire(blocking=False):
            return self.send(409, {"error": "Another job is still running"})
        try:
            engine.cancel_requested = False
            engine.progress = None
            code, reply = 200, run_job(json.loads(raw))
        except Exception as e:
            traceback.print_exc()
            code, reply = 400, {"error": str(e) or type(e).__name__}
            if "out of memory" in str(e).lower():
                reply["error"] = "Out of memory. Use a smaller image or model."
        finally:
            engine.progress = None
            job_lock.release()
        self.send(code, reply)


class Server(ThreadingHTTPServer):
    # On Windows, address reuse would let two copies share one port.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7870)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    for folder in MODELS.values():
        folder.mkdir(parents=True, exist_ok=True)

    for port in range(args.port, args.port + 10):
        try:
            server = Server(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    else:
        raise SystemExit("No free port found; try --port 9000")

    print("Starting engine (first start can take a minute) ...")
    start_engine()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"Device: {engine.describe() if engine else 'unavailable'}")
    print(f"Open {url}   (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
