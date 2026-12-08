<!-- mcp-name: io.github.bara-eqnaibi/meill -->
# MEILL 🖼️

[![PyPI](https://img.shields.io/pypi/v/meill)](https://pypi.org/project/meill/)

> 🖼️ **MEILL (Make Edit Images Local Light)** — Local MCP server that generates & edits images on your machine
> (Z-Image-Turbo, FLUX.1 Kontext via stable-diffusion.cpp).
> No cloud, no API keys — just ask your AI to make images.

A local **MCP (Model Context Protocol) server** that lets an AI chat model
(e.g. Unsloth Studio's Qwen, Claude, etc.) **generate and edit images** on your
own machine using free, open-source models — no cloud APIs, no subscriptions.

It runs [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
(`sd-cli`) as a subprocess for every job, so image-model RAM/VRAM is fully
released between calls and never fights with your chat model.

## Tools exposed

| Tool | What it does |
|---|---|
| `load_model` | Prepare a model up front (verifies files, auto-downloads missing weights) |
| `unload_model` | Free the image model's RAM/VRAM |
| `generate_image` | Text → image (Z-Image-Turbo, anime/stylized) |
| `edit_image` | Image + instruction → edited image (FLUX.1 Kontext) |
| `list_images` | List generated images, newest first |
| `delete_image` | Delete an image (safely scoped to the outputs folder) |

On `load_model`, `generate_image`, or `edit_image`, MEILL checks the Hugging
Face cache for each required model file and downloads any missing files into
`~/.cache/huggingface`. It also reuses matching files already present in another
cached repository. A fresh machine therefore needs an internet connection for
the initial model download; subsequent runs can use the local cache.

`edit_image` accepts a local `image_path`, an `image_id` from a previous
generation/edit result, base64 `image_data` with a matching `mime_type`, or an
MCP-shaped `image_content` object (`type`, `data`, and `mimeType`). Supported
formats are PNG, JPEG, WebP, and BMP. Input data is written to a temporary
file for `sd-cli`.
Generation and editing return the full-resolution
image inline by default, as well as a local path and resource link. Set
`return_preview=false` to omit the inline image while keeping the saved file.

## New features in this release

### Image ID persistence
Every generated or edited image gets a unique `image_id` that persists across
server restarts. You can reference previous images by their ID in subsequent
edit operations.

### Inline image delivery
Images are returned with:
- **Text metadata**: image_id, absolute path, dimensions, format, transparency, and seed
- **Full-resolution inline image**: Base64-encoded image
- **Resource link**: A properly encoded file:// URI for full-resolution access

### Input validation
- Edit tools accept `image_id`, `image_path`, `image_data`, or `image_content`
- Paths are validated against allowed directories (configurable via `IMAGE_MCP_ALLOWED_DIRS`)
- Input pixel-count limits are enforced
- Spaces and non-ASCII characters in paths are properly handled

### Logging
All server logs and progress updates are written to stderr, keeping stdout
reserved for MCP messages in stdio mode. In an interactive terminal, a live
status bar tracks startup, downloads, backend builds, model preparation, and
image generation/editing. When stderr is not a terminal, progress is reported
as stage updates instead.

## Supported models

| Role | Model | Repo |
|---|---|---|
| Generation (`gen`) | Z-Image-Turbo Q5_K_M | `unsloth/Z-Image-Turbo-GGUF` |
| Generation text encoder | Qwen3-4B-Instruct-2507 Q4_K_M | `unsloth/Qwen3-4B-Instruct-2507-GGUF` |
| Editing (`edit`) | FLUX.1 Kontext dev Q4_K_M | `unsloth/FLUX.1-Kontext-dev-GGUF` |
| Editing text encoders | clip_l + FLUX.1-schnell T5XXL FP8 | `comfyanonymous/flux_text_encoders`, `unsloth/FLUX.1-schnell-FP8` |
| VAE (both) | FLUX VAE | `unsloth/FLUX.1-Kontext-dev` |

## Quick start

### 1. Get `sd-cli` (the image engine)

Download a prebuilt binary for your OS from the
[stable-diffusion.cpp releases](https://github.com/leejet/stable-diffusion.cpp/releases):

- **Windows (NVIDIA GPU):** `sd-master-*-bin-win-cuda12-x64.zip`
- **Windows (AMD/Intel/any GPU):** `sd-master-*-bin-win-vulkan-x64.zip`
- **Linux:** the `.zip` for your distro/GPU

Unzip it and put `sd-cli` (or `sd-cli.exe`) in `image-mcp-home/bin/`, or set the
`SD_CLI` environment variable to its full path.

By default, MEILL detects an NVIDIA GPU with `nvidia-smi`. On Windows it
downloads the latest upstream CUDA 12 `sd-cli` binary and its matching CUDA
runtime archive, regardless of which CUDA toolkit (if any) is installed.
The current upstream Windows CUDA build uses CUDA 12.8.1. On Linux, upstream
does not publish a CUDA release binary, so MEILL builds from source when a CUDA
toolkit (`nvcc`) is installed; that also needs Git, CMake, and Ninja. Build
output is saved to `outputs/sd-cli-build.log`.

CUDA binaries still require a compatible NVIDIA driver. Downloading the CUDA
runtime removes the toolkit dependency, but cannot replace or upgrade the GPU
driver.

The latest upstream matching Windows CUDA 12 or Vulkan release binary is installed
automatically when the default binary is missing or has the wrong backend. The
Windows CUDA runtime libraries are downloaded and placed beside `sd-cli` in
`image-mcp-home/bin/`. If the bundled CUDA runtime cannot be downloaded or
installed, MEILL automatically switches to the Vulkan build. This fallback does
not replace an executable explicitly selected with `SD_CLI`.
To use your own executable,
set `SD_CLI`; explicit overrides are left untouched. `SD_CLI_RELEASE` may be
set to a different stable-diffusion.cpp Git repository URL.

> On a machine **without a dedicated GPU** (e.g. Intel iGPU), use the **Vulkan**
> build — it works on almost anything.

### 2. Install MEILL

The launch scripts create a project-local `.venv` and install MEILL and its
dependencies there automatically. This avoids installing scripts into a
machine-specific Python directory or changing your global `PATH`.

For manual installation, create and activate a virtual environment first:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

On Linux/macOS, activate it with `source .venv/bin/activate` instead.

### 3. Start the server

**Windows:** double-click `run.bat` (creates and uses `.venv` automatically)
**Linux/macOS:** `./run.sh` (creates and uses `.venv` automatically; chmod +x first)
**Manual:** after activating `.venv`, run `meill` or `python -m image_mcp.server`

You should see:

```
Serving MCP at http://127.0.0.1:8765/mcp
```

### 4. Connect it to your AI client

Add it as a **streamable-HTTP** MCP server pointing at:

```
http://127.0.0.1:8765/mcp
```

For example, in Unsloth Desktop / Claude Desktop / any MCP client config:

```json
{
  "mcpServers": {
    "image-tools": {
      "url": "http://127.0.0.1:8765/mcp"
    }
  }
}
```

Then just ask the model: *"generate an image of a cyberpunk cat"* or
*"edit this image: make the sky a sunset."*

## Configuration (environment variables)

Everything is overridable without editing code:

| Variable | Default | Purpose |
|---|---|---|
| `IMAGE_MCP_HOME` | `./image-mcp-home` | Where `sd-cli` + `outputs/` live |
| `SD_CLI` | `IMAGE_MCP_HOME/bin/sd-cli` | Path to the sd-cli executable |
| `HF_HOME` | `~/.cache/huggingface` | Hugging Face cache (models auto-download here) |
| `IMAGE_MCP_HOST` | `127.0.0.1` | Bind address |
| `IMAGE_MCP_PORT` | `8765` | Server port |
| `IMAGE_MCP_ALLOWED_DIRS` | (empty) | Comma-separated list of additional directories to allow for input images |
| `IMAGE_MCP_MAX_INPUT_PIXELS` | `16000000` (16 megapixels) | Maximum pixel count for input images |
| `IMAGE_MCP_TRANSPORT` | (empty) | Set to "stdio" to force stdio transport |

### Allowed directories configuration

By default, only the output directory (`IMAGE_MCP_HOME/outputs/`) is allowed for
input images. To allow additional directories, set `IMAGE_MCP_ALLOWED_DIRS`:

```bash
# Allow images from a specific directory
IMAGE_MCP_ALLOWED_DIRS="/home/user/images,/data/photos" meill

# On Windows
set IMAGE_MCP_ALLOWED_DIRS=C:\Users\username\Documents\Images,D:\Photos
meill
```

Paths are validated after resolving symlinks, so symlinked directories are
properly handled.

### Example configurations

**Run on all interfaces, port 9000, custom model folder:**
```bash
IMAGE_MCP_HOST=0.0.0.0 IMAGE_MCP_PORT=9000 IMAGE_MCP_HOME=/data/images meill
```

**With additional allowed directories:**
```bash
IMAGE_MCP_ALLOWED_DIRS="/home/user/projects/assets,/tmp" meill
```

**Force stdio transport (for MCP clients):**
```bash
meill --stdio
```

## How memory is managed

Each `generate_image` / `edit_image` call spawns `sd-cli` as a separate process
that **exits when done**, so VRAM/RAM is physically freed after every job.
`load_model` / `unload_model` manage explicit state and are mostly a readiness
check (download missing weights, verify paths). Only one image job runs at a
time (protected by a lock).

## Requirements

- Python 3.10+
- A GPU is recommended but **not required** — the Vulkan build of sd-cli runs on
  CPU/iGPU too (just slower). Expect ~1-3 min per image on modest hardware.
- ~15 GB disk for the models (auto-downloaded on first use)

## Troubleshooting

- **"Model ... is not ready. Missing ..."** — MEILL could not download one or
  more model files. Check internet access and the server log for the download
  error, or place the missing files in the Hugging Face cache.
- **CUDA runtime install failed** — MEILL attempts to install the Vulkan
  backend automatically. Check `image-mcp-home/outputs/cuda-runtime-install.log`
  and `sd-cli-install.log` if that fallback also fails.
- **`huggingface_hub not installed`** — run the server with a Python that has
  the deps (`pip install -r requirements.txt`).
- **sd-cli fails / no output** — check `image-mcp-home/outputs/server_errors.log`
  and the server console.
- **Very slow** — expected on iGPU/CPU. Try smaller `width`/`height`, or fewer
  steps.

## License

MIT — see LICENSE.


## Installing from the MCP Registry

Once published, clients can install it directly:

```bash
uvx --from meill meill --stdio
```

or add to your MCP client config (stdio):

```json
{
  "mcpServers": {
    "image-tools": {
      "command": "uvx",
      "args": ["--from", "meill", "meill", "--stdio"]
    }
  }
}
```

## Publishing (maintainers)

1. `pip install build twine && python -m build && twine upload dist/*`
   (PyPI package name must be unique; verify with `twine upload --dry-run`)
2. Install `mcp-publisher`, then:
   ```
   mcp-publisher login github
   mcp-publisher publish
   ```
   `mcp-publisher` reads `server.json`. The registry verifies the PyPI
   README contains `<!-- mcp-name: io.github.<user>/meill -->`.
