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
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
MIME_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
}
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
        try:
            proc = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                                  text=True, timeout=10)
            if proc.returncode == 0 and "GPU " in proc.stdout:
                return BackendSelection("cuda")
        except (OSError, subprocess.SubprocessError):
            pass
        return BackendSelection("vulkan")
    # Always use the upstream CUDA 12.8.1 binary and its bundled runtime,
    # independent of the CUDA toolkit installed on this machine.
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
        print("[backend] CUDA source build unavailable; missing: " + ", ".join(missing) +
              ". Using Vulkan.", flush=True)
        return False
    if not architecture:
        print("[backend] Could not detect NVIDIA compute capability. Using Vulkan.", flush=True)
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
            for command in commands:
                log.write(f"\n$ {' '.join(command)}\n")
                log.flush()
                proc = subprocess.run(command, cwd=(build_dir if source_was_present or "clone" not in command else BASE),
                                      stdout=log, stderr=subprocess.STDOUT, text=True)
                if proc.returncode:
                    raise RuntimeError(f"command exited {proc.returncode}: {' '.join(command)}")
        _install_cuda_runtime_libraries(cuda_root)
        _stage_built_sd_cli(build_dir / "build-cuda")
        _BUILD_MARKER.write_text(f"cuda-{architecture}\n", encoding="utf-8")
        print(f"[backend] CUDA sd-cli build installed; log: {log_path}", flush=True)
        return True
    except Exception as exc:
        message = f"CUDA source build failed: {exc}. See {log_path}; using Vulkan."
        print(f"[backend] {message}", flush=True)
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
    print(f"[backend] Installed CUDA runtime libraries: {', '.join(sorted(installed))}", flush=True)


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
    if installed_runtime == ("upstream-release-12" if os.name == "nt" else runtime_version):
        return _has_staged_cuda_runtime()
    try:
        if os.name == "nt":
            request = urllib.request.Request(SD_CLI_RELEASE_API,
                                             headers={"User-Agent": "MEILL-MCP"})
            with urllib.request.urlopen(request, timeout=30) as response:
                release = json.load(response)
            asset = next((item for item in release.get("assets", [])
                          if item.get("name", "").lower() ==
                          "cudart-sd-bin-win-cu12-x64.zip"), None)
            if not asset:
                raise RuntimeError("Latest release has no CUDA 12 runtime archive")
            with tempfile.TemporaryDirectory(prefix="meill-cuda-runtime-") as temp_dir:
                archive_path = Path(temp_dir) / "cuda-runtime.zip"
                request = urllib.request.Request(asset["browser_download_url"],
                                                 headers={"User-Agent": "MEILL-MCP"})
                with urllib.request.urlopen(request, timeout=300) as response:
                    with archive_path.open("wb") as archive_file:
                        shutil.copyfileobj(response, archive_file)
                with zipfile.ZipFile(archive_path) as archive:
                    archive.extractall(temp_dir)
                dlls = [path for path in Path(temp_dir).rglob("*.dll") if path.is_file()]
                if not dlls:
                    raise RuntimeError("CUDA runtime archive contains no DLLs")
                for dll in dlls:
                    shutil.copy2(dll, SD_CLI.parent / dll.name)
            if not _has_staged_cuda_runtime():
                raise RuntimeError("CUDA runtime archive contains no usable runtime libraries")
            runtime_root.mkdir(parents=True, exist_ok=True)
            marker.write_text("upstream-release-12\n", encoding="utf-8")
            print("[backend] Installed the upstream CUDA 12 runtime archive.", flush=True)
            return True
        package_name = f"nvidia-cuda-runtime-cu{runtime_version}"
        subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                        "--target", str(runtime_root), package_name],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        staged = set()
        for directory in (runtime_root, runtime_root / "nvidia" / "cuda_runtime" / "bin"):
            if not directory.is_dir():
                continue
            for dll in directory.glob("*.dll"):
                if any(dll.name.lower().startswith(name.lower()) for name in CUDA_RUNTIME_DLLS):
                    target = SD_CLI.parent / dll.name
                    shutil.copy2(dll, target)
                    staged.add(dll.name)
        if not staged:
            raise RuntimeError(f"No CUDA runtime DLLs found in {package_name}")
        marker.write_text(runtime_version + "\n", encoding="utf-8")
        print(f"[backend] Installed CUDA {runtime_version} runtime libraries: "
              f"{', '.join(sorted(staged))}", flush=True)
        return True
    except Exception as exc:
        message = f"Could not install CUDA {runtime_version} runtime: {exc}"
        print(f"[backend] {message}", flush=True)
        log_path.write_text(message + "\n", encoding="utf-8")
        return False


def _switch_to_vulkan(reason: str) -> BackendSelection:
    print(f"[backend] CUDA runtime unavailable ({reason}); switching to Vulkan.", flush=True)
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
    if _SD_CLI_OVERRIDE:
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
    if os.name == "nt":
        pattern = ("sd-master-*-bin-win-cuda12-x64.zip" if backend == "cuda"
                   else "sd-master-*-bin-win-vulkan-x64.zip")
    else:
        pattern = ("sd-master-*-bin-linux-cuda*.zip" if backend.startswith("cuda")
                   else "sd-master-*-bin-linux-vulkan*.zip")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "sd-cli-install.log"
    try:
        request = urllib.request.Request(SD_CLI_RELEASE_API, headers={"User-Agent": "MEILL-MCP"})
        with urllib.request.urlopen(request, timeout=30) as response:
            release = json.load(response)
        asset_info = next((asset for asset in release.get("assets", [])
                           if fnmatch.fnmatch(asset.get("name", "").lower(), pattern)), None)
        if not asset_info:
            raise RuntimeError(f"No asset matching {pattern} in latest release")
        with urllib.request.urlopen(asset_info["browser_download_url"], timeout=180) as response:
            archive = response.read()
        SD_CLI.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="meill-sd-cli-") as temp_dir:
            archive_path = Path(temp_dir) / "release.zip"
            archive_path.write_bytes(archive)
            with zipfile.ZipFile(archive_path) as bundle:
                bundle.extractall(temp_dir)
            exe_name = SD_CLI.name
            candidates = [path for path in Path(temp_dir).rglob(exe_name)]
            if not candidates:
                raise RuntimeError(f"Release archive has no {exe_name}")
            root = candidates[0].parent
            for path in root.iterdir():
                if path.is_file():
                    replacement = SD_CLI.parent / path.name
                    staged = replacement.with_suffix(replacement.suffix + ".new")
                    shutil.copy2(path, staged)
                    os.replace(staged, replacement)
        _BUILD_MARKER.write_text(backend + "\n", encoding="utf-8")
        print(f"[backend] Installed {backend} sd-cli from {asset_info['name']}.", flush=True)
    except Exception as exc:
        message = f"Could not install {backend} sd-cli: {exc}. See {log_path}."
        print(f"[backend] {message}", flush=True)
        log_path.write_text(message + "\n", encoding="utf-8")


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
        print(f"[download] {repo_id}/{filename} ...", flush=True)
        path = hf_hub_download(repo_id=repo_id, filename=filename)
        print(f"[download] done -> {path}", flush=True)
    except Exception as e:  # offline / gated / not found
        msg = f"could not download {repo_id}/{filename}: {e}"
        print(f"[warn] {msg}", flush=True)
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
    
    print(f"[ensure] {model}: {len(missing_before)} file(s) missing, attempting downloads...", flush=True)
    
    # Phase 1: Download missing files
    download_errors = []
    for role in MODELS_REGISTRY[model]["files"]:
        if not _role_path(model, role).is_file():
            try:
                _download(model, role)
            except Exception as e:
                download_errors.append(f"{role}: {e}")
                print(f"[ensure] Download failed for {role}: {e}", flush=True)
    
    # Phase 2: Verify all files exist
    missing_after = _missing_files(model)
    if missing_after:
        error_msg = f"Model '{model}' is not ready. Missing: " + "; ".join(missing_after)
        if download_errors:
            error_msg += f"\nDownload errors: " + "; ".join(download_errors)
        raise RuntimeError(error_msg)
    
    print(f"[ensure] {model}: all files ready", flush=True)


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
    async with _job_lock:
        # Only ensure files if model changed or hasn't been loaded
        if _loaded != model:
            print(f"[job] Ensuring files for model '{model}'...", flush=True)
            await asyncio.to_thread(_ensure_files_with_retry, model)
            _loaded = model
            print(f"[load] {MODELS_REGISTRY[model]['label']}")
        
        cmd = _build_cmd(model, job, prompt, seed, out, size, src, steps)
        t0 = time.time()
        print(f"[job] Running sd-cli for {job} job...", flush=True)
        await asyncio.to_thread(_run, cmd,
                                GENERATE_TIMEOUT_S if job == "gen" else EDIT_TIMEOUT_S)
        
        if AUTO_UNLOAD_AFTER_JOB and _loaded:
            _loaded = None
            print("[unload] image model released (subprocess exited)")
    
    if not out.exists():
        raise RuntimeError("sd-cli finished but no output file was written.")
    
    elapsed = time.time() - t0
    print(f"[job] Completed in {elapsed:.2f}s", flush=True)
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
            print(f"[retry] _ensure_files failed (attempt {attempt + 1}/{max_retries}): {e}", flush=True)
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
) -> Any:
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
    note = f"Image saved to: {saved}  (size {w}x{h}, seed {seed})"
    return note


@mcp.tool()
async def edit_image(
    instruction: str,
    image_path: str | None = None,
    seed: int = -1,
    steps: int = 20,
    image_data: str | None = None,
    mime_type: str | None = None,
    image_content: dict[str, str] | None = None,
) -> Any:
    """Edit an existing image with FLUX.1 Kontext using a plain-language instruction.

    Automatically loads the Kontext model (unloading Z-Image first if needed)
    and unloads it when done.
    Provide either image_path to a local file, image_data as base64-encoded
    bytes with mime_type, or an MCP image_content block. instruction: what to change, e.g.
    "make the sky a sunset" or "remove the person on the left".
    This is slow on a laptop GPU. Returns the saved file path.
    """
    if sum(bool(value) for value in (image_path, image_data, image_content)) != 1:
        raise RuntimeError("Provide exactly one of image_path, image_data, or image_content.")
    if image_content is not None:
        if image_content.get("type") != "image":
            raise RuntimeError("image_content.type must be 'image'.")
        image_data = image_content.get("data")
        mime_type = image_content.get("mimeType") or image_content.get("mime_type")
    temp_path = None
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
    else:
        src = Path(image_path).expanduser()
        if not src.is_file() or src.suffix.lower() not in IMAGE_EXTS:
            raise RuntimeError(f"Not an existing image file: {image_path}")
    steps = max(8, min(40, int(steps)))
    seed = _resolve_seed(seed)
    out = _out_path("edit")
    try:
        saved = await _do_job("edit", "edit", instruction, seed, out,
                              src=src, steps=steps)
    finally:
        if temp_path:
            temp_path.unlink(missing_ok=True)
    note = f"Edited image saved to: {saved}  (seed {seed}, {steps} steps)"
    return note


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
    backend = _prepare_sd_cli()
    print(f"[backend] selected {backend.backend}"
          + (f" for CUDA {'.'.join(map(str, backend.runtime_version))}"
             if backend.runtime_version else ""), flush=True)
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


if __name__ == "__main__":
    _startup_check()
    print(f"Serving MCP at http://{HOST}:{PORT}/mcp")
    mcp.run(transport="streamable-http", **_RUN_KWARGS)
