"""
Local image MCP server for Unsloth Desktop — with explicit model load/unload.
Models are read straight from the Hugging Face hub cache
(C:\\Users\\bara\\.cache\\huggingface\\hub) — nothing is copied.

Tools exposed to a chat model (e.g. Qwen4):
  - load_model      : verify/prepare Z-Image (gen) or Kontext (edit) up front
  - unload_model    : free the image model's RAM/VRAM
  - generate_image  : text -> image with Z-Image-Turbo (GGUF)
  - edit_image      : image + instruction -> image with FLUX.1 Kontext (GGUF)
  - list_images     : list files in the output folder
  - delete_image    : delete a generated/edited image

Because each sd-cli invocation runs as a separate process that exits afterwards,
VRAM/RAM is physically released after every job. The load/unload tools manage
explicit state, and auto-unload happens after each job by default.
Only one job runs at a time.

Install deps:  pip install mcp huggingface_hub
Run:           python image_model_mcp_server.py
URL:           http://127.0.0.1:8765/mcp
"""

import asyncio
import os
import sys
import random
import subprocess
import time
from pathlib import Path

# Compatible with both mcp v1 (FastMCP) and mcp v2 (MCPServer).
try:
    from mcp.server.fastmcp import FastMCP as _ImageServer
    _MCP_V1 = True
except ModuleNotFoundError:  # mcp 2.x renamed FastMCP -> MCPServer
    from mcp.server.mcpserver import MCPServer as _ImageServer
    _MCP_V1 = False

# --------------------------------------------------------------------------
# CONFIG — everything is overridable via environment variables, so the same
# code runs on any device without edits:
#
#   IMAGE_MCP_HOME   where sd-cli + outputs live   (default: ./image-mcp-home)
#   SD_CLI           path to sd-cli executable     (default: IMAGE_MCP_HOME/bin)
#   HF_HOME          huggingface cache root        (default: user cache)
#   IMAGE_MCP_PORT   server port                   (default: 8765)
#   IMAGE_MCP_HOST   bind address                  (default: 127.0.0.1)
# --------------------------------------------------------------------------
BASE = Path(os.environ.get("IMAGE_MCP_HOME",
                           str(Path(__file__).resolve().parent / "image-mcp-home")))

SD_CLI = Path(os.environ.get("SD_CLI", str(BASE / "bin" /
               ("sd-cli.exe" if os.name == "nt" else "sd-cli"))))
MODELS = BASE / "models"                  # fallback for files not in the cache
OUT_DIR = BASE / "outputs"

# Models already downloaded via huggingface_hub. Snapshots live in
# <HF_HUB>/models--<org>--<repo>/snapshots/<commit>/<file>. Existing blobs
# are found there — nothing is copied or re-downloaded.
HF_HUB = Path(os.environ.get("HF_HOME",
                             os.path.expanduser("~/.cache/huggingface"))) / "hub"
os.environ.setdefault("HF_HOME", str(HF_HUB.parent))

HOST = os.environ.get("IMAGE_MCP_HOST", "127.0.0.1")
PORT = int(os.environ.get("IMAGE_MCP_PORT", "8765"))

# Model registry: role -> filename (resolved inside the hub cache; see below).
MODELS_REGISTRY = {
    "gen": {
        "label": "Z-Image-Turbo (text -> image)",
        "files": {
            "diffusion_model": "z-image-turbo-Q5_K_M.gguf",
            "llm":             "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            "vae":             "vae/diffusion_pytorch_model.safetensors",
        },
    },
    "edit": {
        "label": "FLUX.1 Kontext dev (image edit)",
        "files": {
            "diffusion_model": "flux1-kontext-dev-Q4_K_M.gguf",
            "vae":             "vae/diffusion_pytorch_model.safetensors",
            "clip_l":          "clip_l.safetensors",
            # FP8 single-file text encoder 2 (6.2 GB), from FLUX.1-schnell-FP8.
            "t5xxl":           "FLUX.1-schnell-text_encoder_2-FP8.safetensors",
        },
    },
}

# (model, role) -> (hf repo, filename). Used both to find cached copies and
# to auto-download missing ones into the hub cache.
HF_SOURCES = {
    ("gen",  "diffusion_model"): ("unsloth/Z-Image-Turbo-GGUF",       "z-image-turbo-Q5_K_M.gguf"),
    ("gen",  "llm"):             ("unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
    ("gen",  "vae"):             ("unsloth/FLUX.1-Kontext-dev",       "vae/diffusion_pytorch_model.safetensors"),
    ("edit", "diffusion_model"): ("unsloth/FLUX.1-Kontext-dev-GGUF",  "flux1-kontext-dev-Q4_K_M.gguf"),
    ("edit", "vae"):             ("unsloth/FLUX.1-Kontext-dev",       "vae/diffusion_pytorch_model.safetensors"),
    ("edit", "clip_l"):          ("comfyanonymous/flux_text_encoders", "clip_l.safetensors"),
    ("edit", "t5xxl"):           ("unsloth/FLUX.1-schnell-FP8",       "FLUX.1-schnell-text_encoder_2-FP8.safetensors"),
}

GENERATE_TIMEOUT_S = 600
EDIT_TIMEOUT_S = 1500

# Flags that reduce VRAM use (stable-diffusion.cpp Z-Image low-VRAM guide).
# --diffusion-fa was removed in recent builds; flash-attn on Vulkan/iGPU is
# unreliable, so we rely on CPU offload + VAE tiling instead.
LOW_VRAM_FLAGS = ["--offload-to-cpu", "--vae-tiling"]

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

AUTO_UNLOAD_AFTER_JOB = True   # unload as soon as a job finishes

# --------------------------------------------------------------------------

if _MCP_V1:
    mcp = _ImageServer("local-image-tools", host=HOST, port=PORT)
    _RUN_KWARGS = {}
else:
    mcp = _ImageServer(name="local-image-tools")
    _RUN_KWARGS = {"host": HOST, "port": PORT}
_job_lock = asyncio.Lock()      # one image job at a time (protects VRAM/RAM)
_loaded: str | None = None      # "gen" | "edit" | None


# ------------------------------- helpers ----------------------------------

def _snap(value: int, lo: int = 256, hi: int = 1024) -> int:
    """Clamp to [lo, hi] and round to a multiple of 64."""
    value = max(lo, min(hi, int(value)))
    return max(lo, round(value / 64) * 64)


def _resolve_seed(seed: int) -> int:
    return random.randint(0, 2**31 - 1) if seed is None or seed < 0 else int(seed)


def _out_path(prefix: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR / f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}.png"


def _find_in_snapshots(snaps: Path, filename: str) -> Path | None:
    """Look for <filename> under a snapshots dir (refs/main commit first)."""
    commits = []
    ref = snaps.parent / "refs" / "main"
    if ref.is_file():
        try:
            commits.append(ref.read_text().strip())
        except OSError:
            pass
    commits += sorted((p.name for p in snaps.iterdir() if p.is_dir()), reverse=True)
    for commit in commits:
        cand = snaps / commit / filename
        if cand.is_file():
            return cand
    return None


def _role_path(model: str, role: str) -> Path:
    """Find a role's file in the HF hub cache; fall back to local MODELS dir.

    Reads refs/main for the current commit, walks all snapshots as fallback,
    and if the declared repo isn't cached at all, searches every cached repo
    (e.g. the FLUX VAE resolves via unsloth/FLUX.1-schnell-FP8 even though
    its source repo name points at FLUX.1-Kontext-dev).
    """
    filename = MODELS_REGISTRY[model]["files"][role]
    src = HF_SOURCES.get((model, role))
    if src:
        repo = "models--" + src[0].replace("/", "--")
        snaps = HF_HUB / repo / "snapshots"
        if snaps.is_dir():
            found = _find_in_snapshots(snaps, filename)
            if found:
                return found
        else:
            # Declared repo not cached: search every cached repo for the file.
            for repo_dir in sorted(HF_HUB.glob("models--*")):
                cand_snap = repo_dir / "snapshots"
                if cand_snap.is_dir():
                    found = _find_in_snapshots(cand_snap, filename)
                    if found:
                        return found
    return MODELS / filename


def _missing_files(model: str) -> list[str]:
    return [f"{role}: {fn}"
            for role, fn in MODELS_REGISTRY[model]["files"].items()
            if not _role_path(model, role).is_file()]


def _download(model: str, role: str) -> None:
    """Download a missing file into the HF hub cache (no re-download if cached)."""
    src = HF_SOURCES.get((model, role))
    if not src:
        return
    repo_id, filename = src
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
    except ModuleNotFoundError as e:
        msg = (f"huggingface_hub not installed in this Python ({sys.executable}).\n"
               f"Fix: run the server with Studio's python or run: "
               f"pip install huggingface_hub")
        (OUT_DIR / "server_errors.log").open("a", encoding="utf-8").write(
            f"[{time.strftime('%F %T')}] download failed ({model}/{role}): {msg}\n")
        raise RuntimeError(msg) from e
    try:
        print(f"[download] {repo_id}/{filename} ...", flush=True)
        path = hf_hub_download(repo_id=repo_id, filename=filename)
        print(f"[download] done -> {path}", flush=True)
    except Exception as e:  # offline / gated / not found
        msg = f"could not download {repo_id}/{filename}: {e}"
        print(f"[warn] {msg}", flush=True)
        (OUT_DIR / "server_errors.log").open("a", encoding="utf-8").write(
            f"[{time.strftime('%F %T')}] download failed ({model}/{role}): {msg}\n")


def _ensure_files(model: str) -> None:
    """Make sure all files for a model exist; download what we can."""
    missing = _missing_files(model)
    if not missing:
        return
    for role in MODELS_REGISTRY[model]["files"]:
        if not _role_path(model, role).is_file():
            _download(model, role)
    missing = _missing_files(model)
    if missing:
        raise RuntimeError(
            f"Model '{model}' is not ready. Missing: " + "; ".join(missing))


def _resolve_model_files(model: str) -> dict[str, Path]:
    out = {}
    for role in MODELS_REGISTRY[model]["files"]:
        p = _role_path(model, role)
        if not p.is_file():
            raise RuntimeError(f"Model '{model}' missing {role}: "
                               f"{MODELS_REGISTRY[model]['files'][role]}")
        out[role] = p
    return out


def _build_cmd(model: str, job: str, prompt: str, seed: int, out: Path,
               size: tuple[int, int] | None = None,
               src: Path | None = None, steps: int | None = None) -> list[str]:
    files = _resolve_model_files(model)
    cmd = [str(SD_CLI),
           "--diffusion-model", str(files["diffusion_model"]),
           "--vae", str(files["vae"])]
    if job == "gen":
        cmd += ["--llm", str(files["llm"]),
                "--steps", "8", "--cfg-scale", "1.0"]
    else:
        cmd += ["--clip_l", str(files["clip_l"]),
                "--t5xxl", str(files["t5xxl"]),
                "--cfg-scale", "1.0",
                "--steps", str(steps if steps else 20)]
    if src is not None:
        cmd += ["-r", str(src)]
    else:
        cmd += ["-W", str(size[0]), "-H", str(size[1])]
    cmd += ["-p", prompt,
            "--sampling-method", "euler",
            "-s", str(seed),
            "-o", str(out),
            *LOW_VRAM_FLAGS]
    return cmd


def _run(cmd: list[str], timeout: int) -> None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"sd-cli timed out after {timeout}s")
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-1500:]
        raise RuntimeError(f"sd-cli failed (exit {proc.returncode}):\n{tail}")


async def _do_job(model: str, job: str, prompt: str, seed: int, out: Path,
                  size=None, src=None, steps=None) -> str:
    """Load the model (if needed), run sd-cli, unload afterwards."""
    global _loaded
    async with _job_lock:
        if _loaded != model:
            await asyncio.to_thread(_ensure_files, model)
            _loaded = model
            print(f"[load] {MODELS_REGISTRY[model]['label']}")
        cmd = _build_cmd(model, job, prompt, seed, out, size, src, steps)
        t0 = time.time()
        await asyncio.to_thread(_run, cmd,
                                GENERATE_TIMEOUT_S if job == "gen" else EDIT_TIMEOUT_S)
        if AUTO_UNLOAD_AFTER_JOB and _loaded:
            _loaded = None
            print("[unload] image model released (subprocess exited)")
    if not out.exists():
        raise RuntimeError("sd-cli finished but no output file was written.")
    return f"{out}  ({time.time() - t0:.0f}s)"


# -------------------------------- tools ------------------------------------

@mcp.tool()
async def load_model(model: str) -> str:
    """Prepare an image model up front (verifies files, downloads any missing).

    model: "gen" (Z-Image-Turbo, text -> image) or "edit"
    (FLUX.1 Kontext, image editing). Loading one model unloads the other,
    since only one image model should hold VRAM at a time.
    sd-cli releases memory after every job anyway; this is mostly a readiness
    check plus auto-download of missing weights.
    """
    global _loaded
    model = (model or "").strip().lower()
    if model not in MODELS_REGISTRY:
        raise RuntimeError(f"Unknown model '{model}'. Use: gen, edit")
    async with _job_lock:
        await asyncio.to_thread(_ensure_files, model)
        _loaded = model
    return f"Loaded: {MODELS_REGISTRY[model]['label']}"


@mcp.tool()
async def unload_model() -> str:
    """Unload the currently loaded image model and free its RAM/VRAM.

    Call this after you are done generating/editing images. Since each
    sd-cli run is its own process, memory is already freed after every job —
    this clears the tracked state and reports usage.
    """
    global _loaded
    async with _job_lock:
        was = _loaded
        _loaded = None
    label = MODELS_REGISTRY[was]["label"] if was else "nothing"
    return f"Unloaded ({label}). Image-model VRAM is released."


@mcp.tool()
async def generate_image(
    prompt: str,
    width: int = 768,
    height: int = 768,
    seed: int = -1,
) -> str:
    """Generate a new image from a text description using Z-Image-Turbo.

    Automatically loads the model if needed and unloads it when done.
    Write a detailed, concrete positive prompt (subject, setting, lighting,
    style). Negative prompts are not supported by this model.
    width/height are snapped to multiples of 64 between 256 and 1024.
    seed: -1 for random. Returns the saved file path.
    """
    w, h = _snap(width), _snap(height)
    seed = _resolve_seed(seed)
    out = _out_path("gen")
    saved = await _do_job("gen", "gen", prompt, seed, out, size=(w, h))
    return f"Image saved to: {saved}  (size {w}x{h}, seed {seed})"


@mcp.tool()
async def edit_image(
    image_path: str,
    instruction: str,
    seed: int = -1,
    steps: int = 20,
) -> str:
    """Edit an existing image with FLUX.1 Kontext using a plain-language instruction.

    Automatically loads the Kontext model (unloading Z-Image first if needed)
    and unloads it when done.
    image_path: full path to an existing png/jpg/webp file (for example one
    returned by generate_image). instruction: what to change, e.g.
    "make the sky a sunset" or "remove the person on the left".
    This is slow on a laptop GPU. Returns the saved file path.
    """
    src = Path(image_path).expanduser()
    if not src.is_file() or src.suffix.lower() not in IMAGE_EXTS:
        raise RuntimeError(f"Not an existing image file: {image_path}")
    steps = max(8, min(40, int(steps)))
    seed = _resolve_seed(seed)
    out = _out_path("edit")
    saved = await _do_job("edit", "edit", instruction, seed, out,
                          src=src, steps=steps)
    return f"Edited image saved to: {saved}  (seed {seed}, {steps} steps)"


@mcp.tool()
async def list_images() -> str:
    """List all images in the output folder, newest first, with size and time."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(OUT_DIR.glob("*.*"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    files = [f for f in files if f.suffix.lower() in IMAGE_EXTS]
    if not files:
        return "No images in the output folder yet."
    lines = [f"{f.name}  ({f.stat().st_size/1024:.0f} KB, "
             f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(f.stat().st_mtime))})"
             for f in files]
    return f"{len(files)} image(s) in {OUT_DIR}:\n" + "\n".join(lines)


@mcp.tool()
async def delete_image(image_path: str) -> str:
    """Delete an image file.

    For safety, only files inside the server's output folder
    (outputs/) can be deleted. Pass the file name (e.g. "gen_20261205_1430.png")
    or its full path. Returns confirmation.
    """
    p = Path(image_path).expanduser()
    if p.is_absolute():
        target = p.resolve()
    else:
        target = (OUT_DIR / p).resolve()
    if target.suffix.lower() not in IMAGE_EXTS:
        raise RuntimeError(f"Refusing to delete non-image file: {image_path}")
    if not str(target).lower().startswith(str(OUT_DIR.resolve()).lower() + os.sep):
        raise RuntimeError(
            f"Refusing to delete outside the output folder ({OUT_DIR}): {image_path}")
    if not target.is_file():
        raise RuntimeError(f"No such image: {image_path}")
    target.unlink()
    return f"Deleted: {target.name}"


# ------------------------------- startup ----------------------------------

def _startup_check() -> None:
    if not SD_CLI.exists():
        print(f"[warn] sd-cli not found at {SD_CLI} — jobs will fail.")
    for key, info in MODELS_REGISTRY.items():
        missing = _missing_files(key)
        if missing:
            print(f"[warn] '{key}' ({info['label']}) missing: " + ", ".join(missing))
            print("       (will try to auto-download on first use)")
        else:
            print(f"[ok]   {key} ({info['label']}) ready "
                  f"(cache: {HF_HUB.name})")


def main(argv: list[str] | None = None) -> None:
    """Entry point: `image-mcp --stdio` for clients, default = HTTP server."""
    import argparse
    ap = argparse.ArgumentParser(description="Local image MCP server")
    ap.add_argument("--stdio", action="store_true",
                    help="run over stdio (for MCP clients / uvx)")
    args = ap.parse_args(argv)
    _startup_check()
    if args.stdio or os.environ.get("IMAGE_MCP_TRANSPORT", "").lower() == "stdio":
        mcp.run(transport="stdio")
    else:
        print(f"Serving MCP at http://{HOST}:{PORT}/mcp")
        mcp.run(transport="streamable-http", **_RUN_KWARGS)


if __name__ == "__main__":
    main()
