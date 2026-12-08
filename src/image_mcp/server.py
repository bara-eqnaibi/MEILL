"""
Local image MCP server for Unsloth Desktop — with explicit model load/unload.
Models are read straight from the Hugging Face hub cache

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
import base64
import fnmatch
import json
import os
import re
import sys
import random
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
import zipfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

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
                           str(Path.cwd() / "image-mcp-home")))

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
MIME_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
}
# MCP requires a positive integer; use the largest supported value to disable
# its Streamable HTTP request-body size cap.
MAX_REQUEST_BODY_BYTES = sys.maxsize
MAX_INPUT_PIXELS = int(os.environ.get("IMAGE_MCP_MAX_INPUT_PIXELS", str(16_000_000)))  # 16 megapixels

# Allowed directories for reading input images (comma-separated paths)
# If empty, only OUT_DIR is allowed by default
ALLOWED_DIRS = [Path(p.strip()).expanduser().resolve() for p in os.environ.get("IMAGE_MCP_ALLOWED_DIRS", "").split(",") if p.strip()]

CUDA_RUNTIME_DLLS = (
    "cudart64", "cublas", "cufft", "curand", "cusolver", "cusparse",
    "nvrtc", "nvjitlink", "nvtx", "nvtv", "nvToolsExt",
)

SD_CLI_RELEASE = os.environ.get(
    "SD_CLI_RELEASE", "https://github.com/leejet/stable-diffusion.cpp.git")
SD_CLI_RELEASE_API = os.environ.get(
    "SD_CLI_RELEASE_API", "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest")
_CUDA_DLL_RE = re.compile(r"^cudart64_(\d+)\.dll$", re.IGNORECASE)
_SD_CLI_OVERRIDE = "SD_CLI" in os.environ
_BUILD_MARKER = SD_CLI.parent / ".sd-cli-backend"


@dataclass(frozen=True)
class BackendSelection:
    backend: str
    runtime_version: tuple[int, ...] | None = None
    runtime_dir: Path | None = None


def _version_tuple(value: str) -> tuple[int, ...] | None:
    match = re.search(r"(?<!\d)(\d+(?:\.\d+)+)(?!\d)", value)
    return tuple(map(int, match.group(1).split("."))) if match else None


def _cuda_runtime_version_from_name(name: str) -> tuple[int, ...] | None:
    """Parse cudart DLL suffixes, including legacy cudart64_110.dll (CUDA 11.0)."""
    match = _CUDA_DLL_RE.match(name)
    if not match:
        return None
    suffix = match.group(1)
    if len(suffix) >= 3 and suffix.startswith("1"):
        return (int(suffix[:2]), int(suffix[2:]))
    return (int(suffix),)


def _cuda_runtime_candidates(env: dict[str, str] | None = None,
                             system_root: Path | None = None,
                             binary_dir: Path | None = None) -> list[tuple[tuple[int, ...], Path]]:
    env = os.environ if env is None else env
    directories: list[Path] = []
    for key, value in env.items():
        if key.upper() == "CUDA_PATH" or key.upper().startswith("CUDA_PATH_V"):
            root = Path(value)
            directories.extend((root, root / "bin", root / "bin" / "x64"))
    for entry in env.get("PATH", "").split(os.pathsep):
        if entry:
            directories.append(Path(entry))
    if binary_dir:
        directories.append(binary_dir)
    if system_root:
        directories.extend((system_root / "System32", system_root / "SysWOW64"))
    found: dict[tuple[int, ...], Path] = {}
    for directory in directories:
        try:
            for dll in directory.glob("cudart64_*.dll"):
                version = _cuda_runtime_version_from_name(dll.name)
                if version:
                    found[version] = dll.parent
        except OSError:
            continue
    return sorted(found.items(), reverse=True)


def _detect_cuda(env: dict[str, str] | None = None,
                 system_root: Path | None = None,
                 binary_dir: Path | None = None,
                 installed_backend: str | None = None) -> BackendSelection:
    candidates = _cuda_runtime_candidates(env, system_root, binary_dir)
    if not candidates:
        # A runtime DLL is not a reliable GPU detector: users often have the
        # NVIDIA driver but no CUDA toolkit installed. The CUDA release binary
        # can run with a staged CUDA runtime, so prefer it when NVIDIA is visible.
        try:
            proc = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                                  text=True, timeout=10)
            if proc.returncode == 0 and "GPU " in proc.stdout:
                return BackendSelection("cuda")
        except (OSError, subprocess.SubprocessError):
            pass
        return BackendSelection("vulkan")
    # Upstream publishes a CUDA 12 Windows binary and a matching runtime
    # archive. Use that known pair regardless of the locally installed toolkit.
    runtime_version = candidates[0][0]
    return BackendSelection("cuda", runtime_version if runtime_version[0] == 12 else None)


def _detect_linux_cuda(env: dict[str, str] | None = None) -> BackendSelection:
    env = os.environ if env is None else env
    roots = [Path(value) for key, value in env.items()
             if (key.upper() == "CUDA_PATH" or key.upper().startswith("CUDA_PATH_V")) and value]
    nvcc = shutil.which("nvcc")
    if nvcc:
        try:
            output = subprocess.run([nvcc, "--version"], capture_output=True, text=True,
                                    timeout=10).stdout
            match = re.search(r"release\s+(\d+)\.(\d+)", output, re.IGNORECASE)
            if match:
                version = (int(match.group(1)), int(match.group(2)))
                return BackendSelection("cuda-source",
                                        version, Path(nvcc).resolve().parent.parent)
        except (OSError, subprocess.SubprocessError):
            pass
    for root in roots:
        if (root / "bin" / "nvcc").is_file():
            return BackendSelection("cuda-source", _version_tuple(root.name), root)
    try:
        proc = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                              text=True, timeout=10)
        if proc.returncode == 0 and "GPU " in proc.stdout:
            _log("[backend] NVIDIA GPU found, but no Linux CUDA toolkit or upstream Linux CUDA binary is available; using Vulkan.")
    except (OSError, subprocess.SubprocessError):
        pass
    return BackendSelection("vulkan")


def _cuda_architecture() -> str | None:
    """Return CMAKE_CUDA_ARCHITECTURES for the first visible NVIDIA GPU."""
    try:
        proc = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap",
                               "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=10)
        for line in proc.stdout.splitlines():
            cap = line.strip().split(".")
            if len(cap) == 2 and all(part.isdigit() for part in cap):
                return "".join(cap)
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _cuda_build_prerequisites(cuda_root: Path) -> tuple[list[str], dict[str, str]]:
    missing = []
    tools = {"Git": "git", "CMake": "cmake", "Ninja": "ninja"}
    paths = {name: shutil.which(command) for name, command in tools.items()}
    missing.extend(name for name, path in paths.items() if not path)
    nvcc = cuda_root / "bin" / "nvcc.exe" if os.name == "nt" else cuda_root / "bin" / "nvcc"
    paths["nvcc"] = str(nvcc) if nvcc.is_file() else shutil.which("nvcc")
    if not paths["nvcc"]:
        missing.append("CUDA nvcc")
    if os.name == "nt":
        vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / \
            "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        vs = subprocess.run([str(vswhere), "-latest", "-products", "*", "-requires",
                             "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                            capture_output=True, text=True) if vswhere.is_file() else None
        if not vs or vs.returncode or not vs.stdout.strip():
            missing.append("Visual Studio C++ Build Tools")
    return missing, paths


def _source_build_sd_cli(cuda_root: Path, architecture: str | None) -> bool:
    missing, tools = _cuda_build_prerequisites(cuda_root)
    if missing:
        _log("[backend] CUDA source build unavailable; missing: " + ", ".join(missing) +
              ". Using Vulkan.")
        return False
    if not architecture:
        _log("[backend] Could not detect NVIDIA compute capability. Using Vulkan.")
        return False
    build_dir = BASE / "stable-diffusion.cpp"
    log_path = OUT_DIR / "sd-cli-build.log"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SD_CLI.parent.mkdir(parents=True, exist_ok=True)
    commands = []
    source_was_present = (build_dir / ".git").exists()
    if not (build_dir / ".git").exists():
        commands.append([tools["Git"], "clone", "--recursive", SD_CLI_RELEASE, str(build_dir)])
    else:
        commands.append([tools["Git"], "-C", str(build_dir), "submodule", "update", "--init", "--recursive"])
    commands.append([tools["CMake"], "-S", str(build_dir), "-B", str(build_dir / "build-cuda"),
                     "-G", "Ninja", "-DSD_CUDA=ON", f"-DCMAKE_CUDA_COMPILER={tools['nvcc']}",
                     f"-DCMAKE_CUDA_ARCHITECTURES={architecture}", "-DCMAKE_BUILD_TYPE=Release",
                     f"-DCMAKE_INSTALL_PREFIX={SD_CLI.parent}"])
    commands.extend(([tools["CMake"], "--build", str(build_dir / "build-cuda"), "--config", "Release"],
                     [tools["CMake"], "--install", str(build_dir / "build-cuda"), "--config", "Release"]))
    try:
        with log_path.open("a", encoding="utf-8") as log:
            for index, command in enumerate(commands, start=1):
                tool_name = Path(command[0]).name
                _cli_progress.update(
                    f"Building sd-cli ({index}/{len(commands)}): {tool_name}",
                    index - 1, len(commands),
                )
                log.write(f"\n$ {' '.join(command)}\n")
                log.flush()
                proc = subprocess.run(command, cwd=(build_dir if source_was_present or "clone" not in command else BASE),
                                      stdout=log, stderr=subprocess.STDOUT, text=True)
                if proc.returncode:
                    raise RuntimeError(f"command exited {proc.returncode}: {' '.join(command)}")
                _cli_progress.update(
                    f"Building sd-cli ({index}/{len(commands)}): {tool_name}",
                    index, len(commands),
                )
        _install_cuda_runtime_libraries(cuda_root)
        _stage_built_sd_cli(build_dir / "build-cuda")
        _BUILD_MARKER.write_text(f"cuda-{architecture}\n", encoding="utf-8")
        _log(f"[backend] CUDA sd-cli build installed; log: {log_path}")
        return True
    except Exception as exc:
        message = f"CUDA source build failed: {exc}. See {log_path}; using the packaged CUDA backend when available."
        _log(f"[backend] {message}")
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n{message}\n")
        return False


def _install_cuda_runtime_libraries(cuda_root: Path) -> None:
    """Copy common CUDA runtime dependencies beside sd-cli for portable launches."""
    search_dirs = [cuda_root / "bin", cuda_root / "bin" / "x64",
                   cuda_root / "lib", cuda_root / "lib64",
                   cuda_root / "targets" / "x86_64-linux" / "lib",
                   cuda_root / "targets" / "x86_64-linux" / "libnv"]
    installed = set()
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for item in directory.iterdir():
            lower = item.name.lower()
            if item.is_file() and any(lower.startswith(name.lower()) for name in CUDA_RUNTIME_DLLS):
                target = SD_CLI.parent / item.name
                if item.resolve() != target.resolve():
                    shutil.copy2(item, target)
                installed.add(item.name)
    if not installed:
        raise RuntimeError(f"No CUDA runtime DLL/shared libraries found under {cuda_root}")
    _log(f"[backend] Installed CUDA runtime libraries: {', '.join(sorted(installed))}")


def _has_staged_cuda_runtime() -> bool:
    if os.name == "nt":
        return any(SD_CLI.parent.glob("cudart64_*.dll"))
    return any(
        path.is_file() and any(path.name.lower().startswith(name.lower())
                               for name in CUDA_RUNTIME_DLLS)
        and (path.name.lower().endswith(".dll") or ".so" in path.name.lower())
        for path in SD_CLI.parent.iterdir()
    ) if SD_CLI.parent.is_dir() else False


def _ensure_prebuilt_cuda_runtime(backend: str) -> bool:
    """Download and stage CUDA runtime DLLs when a prebuilt CUDA binary is used."""
    if backend != "cuda" or _SD_CLI_OVERRIDE:
        return True
    runtime_version = os.environ.get("CUDA_RUNTIME_VERSION", "12")
    runtime_root = BASE / "runtime" / f"cuda-{runtime_version}"
    marker = runtime_root / ".cuda-runtime-version"
    log_path = OUT_DIR / "cuda-runtime-install.log"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    installed_runtime = marker.read_text(encoding="utf-8").strip() if marker.is_file() else ""
    if (installed_runtime == ("upstream-release-12" if os.name == "nt" else runtime_version)):
        return _has_staged_cuda_runtime()
    try:
        _cli_progress.update(f"Installing CUDA {runtime_version} runtime")
        if os.name == "nt":
            request = urllib.request.Request(SD_CLI_RELEASE_API,
                                             headers={"User-Agent": "MEILL-MCP"})
            with urllib.request.urlopen(request, timeout=30) as response:
                release = json.load(response)
            runtime_asset = next((asset for asset in release.get("assets", [])
                                  if asset.get("name", "").lower() ==
                                  "cudart-sd-bin-win-cu12-x64.zip"), None)
            if not runtime_asset:
                raise RuntimeError("Latest release has no CUDA 12 runtime archive")
            with tempfile.TemporaryDirectory(prefix="meill-cuda-runtime-") as temp_dir:
                _download_and_extract_asset(runtime_asset, Path(temp_dir), None)
            if not _has_staged_cuda_runtime():
                raise RuntimeError("CUDA runtime archive contains no usable runtime libraries")
            marker.write_text("upstream-release-12\n", encoding="utf-8")
            _log("[backend] Installed the upstream CUDA 12 runtime archive.")
            return True
        package_name = f"nvidia-cuda-runtime-cu{runtime_version}"
        subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                        "--target", str(runtime_root), package_name],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        staged = set()
        for directory in (runtime_root, runtime_root / "nvidia" / "cuda_runtime" / "bin",
                          runtime_root / "nvidia" / "cuda_runtime" / "lib"):
            if not directory.is_dir():
                continue
            for library in directory.iterdir():
                lower = library.name.lower()
                is_cuda_runtime = any(lower.startswith(name.lower()) for name in CUDA_RUNTIME_DLLS)
                if library.is_file() and is_cuda_runtime and (
                        lower.endswith(".dll") or ".so" in lower):
                    target = SD_CLI.parent / library.name
                    shutil.copy2(library, target)
                    staged.add(library.name)
        if not staged:
            raise RuntimeError(f"No CUDA runtime DLLs found in {package_name}")
        marker.write_text(runtime_version + "\n", encoding="utf-8")
        _log(f"[backend] Installed CUDA {runtime_version} runtime libraries: "
              f"{', '.join(sorted(staged))}")
        return True
    except Exception as exc:
        message = f"Could not install CUDA {runtime_version} runtime: {exc}"
        _log(f"[backend] {message}")
        log_path.write_text(message + "\n", encoding="utf-8")
        return False


def _switch_to_vulkan(reason: str) -> BackendSelection:
    _log(f"[backend] CUDA runtime unavailable ({reason}); switching to Vulkan.")
    _install_prebuilt_backend("vulkan")
    if not SD_CLI.is_file() or _existing_binary_backend(SD_CLI) != "vulkan":
        raise RuntimeError("CUDA runtime installation failed and the Vulkan fallback "
                           "could not be installed.")
    return BackendSelection("vulkan")


def _stage_built_sd_cli(build_dir: Path) -> None:
    """Copy the source-built executable and colocated shared libraries to SD_CLI."""
    candidates = list(build_dir.rglob(SD_CLI.name))
    if not candidates:
        raise RuntimeError(f"Source build did not produce {SD_CLI.name} under {build_dir}")
    executable = candidates[0]
    SD_CLI.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(executable, SD_CLI)
    for item in executable.parent.iterdir():
        lower = item.name.lower()
        if item.is_file() and (lower.endswith(".dll") or ".so" in lower):
            shutil.copy2(item, SD_CLI.parent / item.name)


def _prepare_sd_cli() -> BackendSelection:
    _cli_progress.update("Detecting the best image backend")
    if _SD_CLI_OVERRIDE:
        _cli_progress.update("Using the configured sd-cli executable")
        return BackendSelection("explicit")
    prior_backend = _existing_binary_backend(SD_CLI) if SD_CLI.is_file() else None
    selection = (_detect_cuda(binary_dir=SD_CLI.parent,
                              system_root=Path(os.environ.get("SystemRoot", r"C:\Windows")),
                              installed_backend=prior_backend)
                 if os.name == "nt" else _detect_linux_cuda())
    marker = _BUILD_MARKER.read_text(encoding="utf-8").strip() if _BUILD_MARKER.is_file() else ""
    if selection.backend == "cuda-source":
        arch = _cuda_architecture()
        expected = f"cuda-{arch}" if arch else ""
        if marker != expected or not SD_CLI.is_file():
            cuda_root = _cuda_root_for_runtime(selection.runtime_dir)
            if not cuda_root or not _source_build_sd_cli(cuda_root, arch):
                # Use the upstream CUDA 12 build with a staged runtime rather
                # than silently putting an NVIDIA machine on Vulkan.
                selection = BackendSelection("cuda" if os.name == "nt" else "vulkan")
    detected_binary = _existing_binary_backend(SD_CLI) if SD_CLI.is_file() else None
    if not SD_CLI.is_file() or (detected_binary and detected_binary != selection.backend):
        _install_prebuilt_backend(selection.backend)
    if selection.backend.startswith("cuda") and SD_CLI.is_file():
        try:
            # Prebuilt CUDA always uses the bundled runtime; only source
            # builds take libraries from the installed toolkit.
            cuda_root = (_cuda_root_for_runtime(selection.runtime_dir)
                         if selection.backend == "cuda-source" else None)
            if cuda_root:
                _install_cuda_runtime_libraries(cuda_root)
            elif not _ensure_prebuilt_cuda_runtime(selection.backend):
                raise RuntimeError("bundled CUDA runtime installation did not complete")
        except Exception as exc:
            selection = _switch_to_vulkan(str(exc))
    return selection


def _cuda_root_for_runtime(runtime_dir: Path | None) -> Path | None:
    if not runtime_dir:
        return None
    for candidate in (runtime_dir, *runtime_dir.parents):
        if candidate.name.lower() == "cuda" or candidate.name.lower().startswith("v"):
            if (candidate / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")).is_file():
                return candidate
    for value in (os.environ.get("CUDA_PATH"), *(v for k, v in os.environ.items()
                                                   if k.upper().startswith("CUDA_PATH_V"))):
        if value and (Path(value) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")).is_file():
            return Path(value)
    if runtime_dir and (runtime_dir / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")).is_file():
        return runtime_dir
    return None


def _install_prebuilt_backend(backend: str) -> None:
    """Install the matching upstream release asset into the default binary directory."""
    if _SD_CLI_OVERRIDE:
        return
    _cli_progress.update(f"Checking latest {backend} sd-cli release")
    if os.name == "nt":
        pattern = ("sd-master-*-bin-win-cuda12-x64.zip" if backend == "cuda"
                   else "sd-master-*-bin-win-vulkan-x64.zip")
    else:
        pattern = ("sd-master-*-bin-linux-*-x86_64-vulkan*.zip" if backend == "vulkan"
                   else "sd-master-*-bin-linux-*-x86_64-cuda*.zip")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "sd-cli-install.log"
    try:
        request = urllib.request.Request(SD_CLI_RELEASE_API, headers={"User-Agent": "MEILL-MCP"})
        with urllib.request.urlopen(request, timeout=30) as response:
            release = json.load(response)
        assets = release.get("assets", [])
        asset_info = next((asset for asset in assets
                           if fnmatch.fnmatch(asset.get("name", "").lower(), pattern)), None)
        if not asset_info and os.name != "nt" and backend == "vulkan":
            asset_info = next((asset for asset in assets if fnmatch.fnmatch(
                asset.get("name", "").lower(), "sd-master-*-bin-linux-*-x86_64*.zip")), None)
        if not asset_info:
            raise RuntimeError(f"No asset matching {pattern} in latest release")
        SD_CLI.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="meill-sd-cli-") as temp_dir:
            temp_root = Path(temp_dir)
            _download_and_extract_asset(asset_info, temp_root, SD_CLI.name)
            if backend == "cuda" and os.name == "nt":
                # The upstream release publishes the matching CUDA 12.8.1
                # runtime separately; it is independent of installed toolkit.
                runtime_asset = next((asset for asset in assets
                                      if asset.get("name", "").lower() ==
                                      "cudart-sd-bin-win-cu12-x64.zip"), None)
                if not runtime_asset:
                    raise RuntimeError("Latest release has no matching CUDA 12 runtime archive")
                _download_and_extract_asset(runtime_asset, temp_root, required_executable=None)
                runtime_root = BASE / "runtime" / "cuda-12"
                runtime_root.mkdir(parents=True, exist_ok=True)
                (runtime_root / ".cuda-runtime-version").write_text(
                    "upstream-release-12\n", encoding="utf-8")
        _BUILD_MARKER.write_text(backend + "\n", encoding="utf-8")
        _log(f"[backend] Installed {backend} sd-cli from {asset_info['name']}.")
    except Exception as exc:
        message = f"Could not install {backend} sd-cli: {exc}. See {log_path}."
        _log(f"[backend] {message}")
        log_path.write_text(message + "\n", encoding="utf-8")


def _download_and_extract_asset(asset: dict[str, Any], temp_root: Path,
                                required_executable: str | None) -> None:
    asset_name = asset.get("name", "release asset")
    _cli_progress.update(f"Downloading {asset_name}")
    with urllib.request.urlopen(asset["browser_download_url"], timeout=300) as response:
        archive_path = temp_root / (asset_name + ".download")
        try:
            total = int(response.headers.get("Content-Length", ""))
        except (TypeError, ValueError):
            total = None
        if total is not None and total <= 0:
            total = None
        downloaded = 0
        with archive_path.open("wb") as archive_file:
            while chunk := response.read(1024 * 1024):
                archive_file.write(chunk)
                downloaded += len(chunk)
                _cli_progress.update(f"Downloading {asset_name}", downloaded, total)
    _cli_progress.update(f"Extracting {asset_name}")
    extract_root = temp_root / (asset_name + ".contents")
    extract_root.mkdir()
    with zipfile.ZipFile(archive_path) as bundle:
        bundle.extractall(extract_root)
    if required_executable:
        candidates = list(extract_root.rglob(required_executable))
        if not candidates:
            raise RuntimeError(f"Release archive {asset['name']} has no {required_executable}")
        source_root = candidates[0].parent
    else:
        source_root = extract_root
    for path in source_root.rglob("*"):
        if not path.is_file():
            continue
        replacement = SD_CLI.parent / path.name
        staged = replacement.with_suffix(replacement.suffix + ".new")
        shutil.copy2(path, staged)
        os.replace(staged, replacement)


def _existing_binary_backend(binary: Path) -> str | None:
    marker = _BUILD_MARKER.read_text(encoding="utf-8").strip() if _BUILD_MARKER.is_file() else ""
    if marker.startswith("cuda-"):
        return "cuda-source"
    if marker == "cuda":
        return "cuda"
    if marker == "vulkan":
        return "vulkan"
    try:
        proc = subprocess.run([str(binary), "--help"], capture_output=True, text=True, timeout=15)
        output = (proc.stdout + proc.stderr).lower()
        if "vulkan" in output:
            return "vulkan"
        if "cuda" in output:
            return "cuda"
    except (OSError, subprocess.SubprocessError):
        pass
    return None

AUTO_UNLOAD_AFTER_JOB = True   # unload as soon as a job finishes

# --------------------------------------------------------------------------

# Logging to stderr (stdout is reserved for MCP messages in stdio mode)
def _format_progress_line(description: str, current: int | None,
                          total: int | None, frame: int, columns: int = 100) -> str:
    description = description.replace("\r", " ").replace("\n", " ")[:60]
    bar_width = max(8, min(20, columns - len(description) - 14))
    if total and total > 0:
        fraction = max(0.0, min(1.0, (current or 0) / total))
        filled = round(bar_width * fraction)
        bar = "#" * filled + "-" * (bar_width - filled)
        percent = f"{fraction:3.0%}"
    else:
        bar = ["-"] * bar_width
        marker_width = min(4, bar_width)
        start = frame % (bar_width - marker_width + 1)
        bar[start:start + marker_width] = ["#"] * marker_width
        bar = "".join(bar)
        percent = "   "
    return f"[{bar}] {percent} {description}"


class _CliProgress:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._description = ""
        self._current: int | None = None
        self._total: int | None = None
        self._active = False
        self._ready_message: str | None = None
        self._suspended = False
        self._frame = 0
        self._line_length = 0
        self._last_logged_description: str | None = None
        self._thread: threading.Thread | None = None

    def update(self, description: str, current: int | None = None,
               total: int | None = None) -> None:
        with self._lock:
            self._description = description
            self._current = current
            self._total = total
            self._active = True
            self._ready_message = None
            self._suspended = False
            stream = sys.stderr
            if not stream.isatty():
                if description != self._last_logged_description:
                    print(f"[progress] {description}", file=stream, flush=True)
                    self._last_logged_description = description
                return
            if not self._thread or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._refresh, daemon=True)
                self._thread.start()
            self._render_locked()

    def ready(self, message: str = "Ready - waiting for requests") -> None:
        with self._lock:
            self._active = False
            self._ready_message = message
            self._last_logged_description = None
            if sys.stderr.isatty():
                self._clear_locked()
                self._render_locked()
            else:
                print(f"[ready] {message}", file=sys.stderr, flush=True)

    def log(self, message: str) -> None:
        with self._lock:
            if sys.stderr.isatty():
                self._clear_locked()
            print(message, file=sys.stderr, flush=True)
            if sys.stderr.isatty() and not self._suspended:
                self._render_locked()

    @contextmanager
    def pause_for_external_progress(self):
        with self._lock:
            resume = self._active
            description, current, total = self._description, self._current, self._total
            self._suspended = True
            self._active = False
            self._clear_locked()
        try:
            yield
        finally:
            if resume:
                self.update(description, current, total)
            else:
                with self._lock:
                    self._suspended = False

    def _refresh(self) -> None:
        while True:
            with self._lock:
                if not self._active or self._suspended:
                    return
                self._render_locked()
            time.sleep(0.12)

    def _clear_locked(self) -> None:
        if self._line_length:
            sys.stderr.write("\r" + " " * self._line_length + "\r")
            sys.stderr.flush()
            self._line_length = 0

    def _render_locked(self) -> None:
        if self._suspended:
            return
        if self._active:
            columns = shutil.get_terminal_size(fallback=(100, 20)).columns
            line = _format_progress_line(
                self._description, self._current, self._total, self._frame, columns - 1
            )
            self._frame += 1
        elif self._ready_message:
            line = f"[ready] {self._ready_message}"
        else:
            return
        sys.stderr.write("\r" + line + " " * max(0, self._line_length - len(line)))
        sys.stderr.flush()
        self._line_length = len(line)


_cli_progress = _CliProgress()


@contextmanager
def _progress_operation(description: str):
    _cli_progress.update(description)
    try:
        yield
    except Exception:
        _cli_progress.ready("Request failed - waiting for next request")
        raise
    else:
        _cli_progress.ready()


def _log(message: str) -> None:
    """Log a message to stderr."""
    _cli_progress.log(message)

if _MCP_V1:
    mcp = _ImageServer("local-image-tools", host=HOST, port=PORT)
    _RUN_KWARGS = {}
else:
    mcp = _ImageServer(name="local-image-tools")
    _RUN_KWARGS = {
        "host": HOST,
        "port": PORT,
        "max_request_body_size": MAX_REQUEST_BODY_BYTES,
    }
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


def _find_image_by_id(image_id: str) -> Path | None:
    """Find an image file by its image_id from sidecar metadata files."""
    for meta_file in OUT_DIR.glob("*.json"):
        try:
            metadata = json.loads(meta_file.read_text(encoding="utf-8"))
            if metadata.get("image_id") == image_id:
                image_path = Path(metadata.get("path", ""))
                if image_path.is_file():
                    return image_path
        except (json.JSONDecodeError, OSError, KeyError):
            continue
    return None


def _inline_image_content(path: Path) -> dict[str, str]:
    mime_type = next(
        (mime for mime, extension in MIME_EXT.items() if extension == path.suffix.lower()),
        None,
    )
    if mime_type is None:
        raise RuntimeError(f"Unsupported output image format: {path.suffix}")

    image_bytes = path.read_bytes()

    return {
        "type": "image",
        "data": base64.b64encode(image_bytes).decode("ascii"),
        "mimeType": mime_type,
    }


def _validate_input_path(path: Path) -> Path:
    """Validate that a path is within allowed directories and is a real image."""
    resolved = path.resolve()
    
    # Check if path is within OUT_DIR or any allowed directory
    allowed = [OUT_DIR.resolve()] + ALLOWED_DIRS
    is_allowed = any(
        str(resolved).startswith(str(allowed_dir)) or resolved == allowed_dir
        for allowed_dir in allowed
    )
    
    if not is_allowed:
        raise RuntimeError(
            f"Path not in allowed directories. Allowed: {', '.join(str(d) for d in allowed)}. "
            f"Configure IMAGE_MCP_ALLOWED_DIRS environment variable to add more directories."
        )
    
    if not resolved.is_file():
        raise RuntimeError(f"File does not exist: {path}")
    
    if resolved.suffix.lower() not in IMAGE_EXTS:
        raise RuntimeError(f"Not an image file (expected one of {IMAGE_EXTS}): {path}")
    
    return resolved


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

    Reads refs/main for the current commit, walks snapshots as fallback, then
    searches other cached repos for files shared across model repositories.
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
        # A file (notably a shared VAE) may already exist in another cached repo.
        for repo_dir in sorted(HF_HUB.glob("models--*")):
            if repo_dir.name == repo:
                continue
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
        _log(f"[download] {repo_id}/{filename} ...")
        _cli_progress.update(f"Downloading model file {filename}")
        with _cli_progress.pause_for_external_progress():
            path = hf_hub_download(repo_id=repo_id, filename=filename)
        _log(f"[download] done -> {path}")
    except Exception as e:  # offline / gated / not found
        msg = f"could not download {repo_id}/{filename}: {e}"
        _log(f"[warn] {msg}")
        (OUT_DIR / "server_errors.log").open("a", encoding="utf-8").write(
            f"[{time.strftime('%F %T')}] download failed ({model}/{role}): {msg}\n")


def _ensure_files(model: str) -> None:
    """Make sure all files for a model exist; download what we can.
    
    Uses a two-phase approach:
    1. Check what's missing and attempt downloads
    2. Verify all files exist after downloads complete
    
    Raises RuntimeError if files are still missing after download attempts.
    """
    missing_before = _missing_files(model)
    if not missing_before:
        return
    
    _log(f"[ensure] {model}: {len(missing_before)} file(s) missing, attempting downloads...")
    missing_roles = [
        role for role in MODELS_REGISTRY[model]["files"]
        if not _role_path(model, role).is_file()
    ]
    
    # Phase 1: Download missing files
    download_errors = []
    for index, role in enumerate(missing_roles, start=1):
        _cli_progress.update(
            f"Checking {model} model files ({index - 1}/{len(missing_roles)})",
            index - 1, len(missing_roles),
        )
        try:
            _download(model, role)
        except Exception as e:
            download_errors.append(f"{role}: {e}")
            _log(f"[ensure] Download failed for {role}: {e}")
        _cli_progress.update(
            f"Model file attempts ({index}/{len(missing_roles)})",
            index, len(missing_roles),
        )
    
    # Phase 2: Verify all files exist
    missing_after = _missing_files(model)
    if missing_after:
        error_msg = f"Model '{model}' is not ready. Missing: " + "; ".join(missing_after)
        if download_errors:
            error_msg += f"\nDownload errors: " + "; ".join(download_errors)
        raise RuntimeError(error_msg)
    
    _log(f"[ensure] {model}: all files ready")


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
        child_env = os.environ.copy()
        selection = _detect_cuda(binary_dir=SD_CLI.parent,
                                 system_root=Path(child_env.get("SystemRoot", r"C:\Windows")))
        runtime_dirs = []
        if selection.runtime_dir:
            runtime_dirs.append(selection.runtime_dir)
        runtime_dirs.append(SD_CLI.parent)
        child_env["PATH"] = os.pathsep.join(str(path) for path in runtime_dirs) + os.pathsep + child_env.get("PATH", "")
        if os.name != "nt":
            child_env["LD_LIBRARY_PATH"] = os.pathsep.join(str(path) for path in runtime_dirs) + os.pathsep + child_env.get("LD_LIBRARY_PATH", "")
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, env=child_env)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"sd-cli timed out after {timeout}s")
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-1500:]
        raise RuntimeError(f"sd-cli failed (exit {proc.returncode}):\n{tail}")


async def _do_job(model: str, job: str, prompt: str, seed: int, out: Path,
                  size=None, src=None, steps=None) -> str:
    """Load the model (if needed), run sd-cli, unload afterwards.
    
    Prevents infinite loops by:
    1. Using retry logic with exponential backoff for file downloads
    2. Tracking load state to avoid redundant ensure_files calls
    3. Providing clear error messages when files are missing
    """
    global _loaded
    action = "Generating" if job == "gen" else "Editing"
    async with _job_lock:
        with _progress_operation(f"{action} image"):
            # Only ensure files if model changed or hasn't been loaded
            if _loaded != model:
                _cli_progress.update(f"Preparing {MODELS_REGISTRY[model]['label']}")
                _log(f"[job] Ensuring files for model '{model}'...")
                await asyncio.to_thread(_ensure_files_with_retry, model)
                _loaded = model
                _log(f"[load] {MODELS_REGISTRY[model]['label']}")

            cmd = _build_cmd(model, job, prompt, seed, out, size, src, steps)
            t0 = time.time()
            _cli_progress.update(f"{action} image with sd-cli")
            _log(f"[job] Running sd-cli for {job} job...")
            await asyncio.to_thread(_run, cmd,
                                    GENERATE_TIMEOUT_S if job == "gen" else EDIT_TIMEOUT_S)

            if AUTO_UNLOAD_AFTER_JOB and _loaded:
                _loaded = None
                _log("[unload] image model released (subprocess exited)")

            if not out.exists():
                raise RuntimeError("sd-cli finished but no output file was written.")

            elapsed = time.time() - t0
            _log(f"[job] Completed in {elapsed:.2f}s")
            return str(out)


def _ensure_files_with_retry(model: str, max_retries: int = 3) -> None:
    """Ensure model files exist with retry logic for transient failures."""
    for attempt in range(max_retries):
        try:
            _ensure_files(model)
            return
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            _cli_progress.update(f"Retrying model downloads ({attempt + 1}/{max_retries})")
            _log(f"[retry] _ensure_files failed (attempt {attempt + 1}/{max_retries}): {e}")
            time.sleep(2 ** attempt)  # exponential backoff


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
        with _progress_operation(f"Loading {MODELS_REGISTRY[model]['label']}"):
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
    return_preview: bool = True,
) -> Any:
    """Generate a new image from a text description using Z-Image-Turbo.

    Automatically loads the model if needed and unloads it when done.
    Write a detailed, concrete positive prompt (subject, setting, lighting,
    style). Negative prompts are not supported by this model.
    width/height are snapped to multiples of 64 between 256 and 1024.
    seed: -1 for random. Set return_preview=False to omit the full-resolution
    inline image. Returns the saved file path and resource link.
    """
    w, h = _snap(width), _snap(height)
    seed = _resolve_seed(seed)
    out = _out_path("gen")
    saved = await _do_job("gen", "gen", prompt, seed, out, size=(w, h))
    
    # Generate image ID that persists after restart
    image_id = str(uuid.uuid4())
    
    # Create metadata for the image
    metadata = {
        "image_id": image_id,
        "path": str(Path(saved).resolve()),
        "width": w,
        "height": h,
        "format": Path(saved).suffix.lower(),
        "transparency": False,  # PNG files from sd-cli don't have transparency
        "seed": seed,
        "prompt": prompt,
        "created": time.time()
    }
    
    # Save metadata to a sidecar file
    meta_path = Path(saved).with_suffix(".json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    
    inline_image = None
    if return_preview:
        _cli_progress.update("Preparing generated image")
        try:
            inline_image = _inline_image_content(Path(saved))
        finally:
            _cli_progress.ready()
    
    # Create resource link with properly encoded file:// URI
    file_uri = "file://" + quote(str(Path(saved).resolve()))
    
    # Create text content with metadata
    text_content = f"Image saved to: {saved}  (size {w}x{h}, seed {seed})\n" \
                   f"Image ID: {image_id}\n" \
                   f"Note: The inline image is full resolution. Use the resource link to access the saved file."
    
    # Build the final response
    content_blocks = [
        {"type": "text", "text": text_content}
    ]
    
    if inline_image:
        content_blocks.append(inline_image)
    
    # Add resource link
    content_blocks.append({
        "type": "resource_link",
        "uri": file_uri,
        "name": Path(saved).name,
        "title": f"Generated image {image_id}",
        "description": f"Full resolution image ({w}x{h}) generated from text prompt",
        "mimeType": f"image/{Path(saved).suffix.lower().lstrip('.')}"
    })
    
    return content_blocks


@mcp.tool()
async def edit_image(
    instruction: str,
    image_id: str | None = None,
    image_path: str | None = None,
    seed: int = -1,
    steps: int = 20,
    image_data: str | None = None,
    mime_type: str | None = None,
    image_content: dict[str, str] | None = None,
    return_preview: bool = True,
) -> Any:
    """Edit an existing image with FLUX.1 Kontext using a plain-language instruction.

    Automatically loads the Kontext model (unloading Z-Image first if needed)
    and unloads it when done.
    Provide exactly one of: image_id (from a previous generate/edit result),
    image_path to a local file, image_data as base64-encoded bytes with mime_type,
    or an MCP image_content block. instruction: what to change, e.g.
    "make the sky a sunset" or "remove the person on the left".
    This is slow on a laptop GPU. Set return_preview=False to omit the
    full-resolution inline image. Returns the saved file path and resource link.
    """
    if sum(bool(value) for value in (image_id, image_path, image_data, image_content)) != 1:
        raise RuntimeError("Provide exactly one of image_id, image_path, image_data, or image_content.")
    
    src = None
    temp_path = None
    
    if image_content is not None:
        if image_content.get("type") != "image":
            raise RuntimeError("image_content.type must be 'image'.")
        image_data = image_content.get("data")
        mime_type = image_content.get("mimeType") or image_content.get("mime_type")
    
    if image_data:
        if mime_type not in MIME_EXT:
            raise RuntimeError("Unsupported mime_type. Use image/png, image/jpeg, image/webp, or image/bmp.")
        try:
            raw = base64.b64decode(image_data, validate=True)
        except (ValueError, base64.binascii.Error) as exc:
            raise RuntimeError("image_data must be valid base64-encoded image bytes.") from exc
        if not raw:
            raise RuntimeError("Image must be non-empty.")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix="edit_input_", suffix=MIME_EXT[mime_type], dir=OUT_DIR)
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
        temp_path = Path(temp_name)
        src = temp_path
    elif image_id:
        src = _find_image_by_id(image_id)
        if not src:
            raise RuntimeError(f"Image ID not found: {image_id}. Generate an image first or provide a valid image_id.")
    else:
        src = Path(image_path).expanduser()
        src = _validate_input_path(src)
    
    steps = max(8, min(40, int(steps)))
    seed = _resolve_seed(seed)
    out = _out_path("edit")
    
    try:
        saved = await _do_job("edit", "edit", instruction, seed, out,
                              src=src, steps=steps)
    finally:
        if temp_path:
            temp_path.unlink(missing_ok=True)
    
    # Generate image ID that persists after restart
    image_id = str(uuid.uuid4())
    
    # Create metadata for the image
    metadata = {
        "image_id": image_id,
        "path": str(Path(saved).resolve()),
        "width": None,  # Will be determined after processing
        "height": None,  # Will be determined after processing
        "format": Path(saved).suffix.lower(),
        "transparency": False,  # Will be determined after processing
        "seed": seed,
        "instruction": instruction,
        "source_path": str(src.resolve()) if src else None,
        "created": time.time()
    }
    
    # Save metadata to a sidecar file
    meta_path = Path(saved).with_suffix(".json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    
    inline_image = None
    if return_preview:
        _cli_progress.update("Preparing edited image")
        try:
            from PIL import Image
            with Image.open(saved) as img:
                metadata["width"] = img.width
                metadata["height"] = img.height
                metadata["transparency"] = (
                    img.mode in ("RGBA", "LA")
                    or (img.mode == "P" and "transparency" in img.info)
                )
            meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            inline_image = _inline_image_content(Path(saved))
        finally:
            _cli_progress.ready()
    
    # Create resource link with properly encoded file:// URI
    file_uri = "file://" + quote(str(Path(saved).resolve()))
    
    # Create text content with metadata
    text_content = f"Edited image saved to: {saved}  (seed {seed}, {steps} steps)\n" \
                   f"Image ID: {image_id}\n" \
                   f"Note: The inline image is full resolution. Use the resource link to access the saved file."
    
    # Build the final response
    content_blocks = [
        {"type": "text", "text": text_content}
    ]
    
    if inline_image:
        content_blocks.append(inline_image)
    
    # Add resource link
    content_blocks.append({
        "type": "resource_link",
        "uri": file_uri,
        "name": Path(saved).name,
        "title": f"Edited image {image_id}",
        "description": f"Full resolution edited image",
        "mimeType": f"image/{Path(saved).suffix.lower().lstrip('.')}"
    })
    
    return content_blocks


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
    _cli_progress.update("Checking image backend")
    backend = _prepare_sd_cli()
    _log(f"[backend] selected {backend.backend}"
          + (f" for CUDA {'.'.join(map(str, backend.runtime_version))}"
             if backend.runtime_version else ""))
    if not SD_CLI.exists():
        _log(f"[warn] sd-cli not found at {SD_CLI} — jobs will fail.")
    for index, (key, info) in enumerate(MODELS_REGISTRY.items(), start=1):
        _cli_progress.update(
            f"Checking model cache ({index}/{len(MODELS_REGISTRY)})",
            index - 1, len(MODELS_REGISTRY),
        )
        missing = _missing_files(key)
        if missing:
            _log(f"[warn] '{key}' ({info['label']}) missing: " + ", ".join(missing))
            _log("       (will try to auto-download on first use)")
        else:
            _log(f"[ok]   {key} ({info['label']}) ready "
                  f"(cache: {HF_HUB.name})")
    _cli_progress.update("Startup checks complete")


def main(argv: list[str] | None = None) -> None:
    """Entry point: `image-mcp --stdio` for clients, default = HTTP server."""
    import argparse
    ap = argparse.ArgumentParser(description="Local image MCP server")
    ap.add_argument("--stdio", action="store_true",
                    help="run over stdio (for MCP clients / uvx)")
    args = ap.parse_args(argv)
    with _progress_operation("Starting the image server"):
        _startup_check()
    try:
        if args.stdio or os.environ.get("IMAGE_MCP_TRANSPORT", "").lower() == "stdio":
            _log("Serving MCP over stdio")
            _cli_progress.ready("Ready - waiting for MCP requests")
            mcp.run(transport="stdio")
        else:
            _log(f"Serving MCP at http://{HOST}:{PORT}/mcp")
            _cli_progress.ready("Ready - waiting for MCP requests")
            mcp.run(transport="streamable-http", **_RUN_KWARGS)
    finally:
        _cli_progress.ready("Server stopped")


if __name__ == "__main__":
    main()
