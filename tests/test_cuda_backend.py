import tempfile
import unittest
from pathlib import Path
from unittest import mock

import image_mcp.server as server


class CudaBackendTests(unittest.TestCase):
    def test_legacy_and_current_runtime_dll_suffixes(self):
        self.assertEqual(server._cuda_runtime_version_from_name("cudart64_110.dll"), (11, 0))
        self.assertEqual(server._cuda_runtime_version_from_name("cudart64_12.dll"), (12,))
        self.assertEqual(server._cuda_runtime_version_from_name("cudart64_130.dll"), (13, 0))
        self.assertIsNone(server._cuda_runtime_version_from_name("cudart64.dll"))

    def test_cuda12_runtime_keeps_prebuilt_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "cuda" / "bin"
            bin_dir.mkdir(parents=True)
            (bin_dir / "cudart64_12.dll").touch()
            selected = server._detect_cuda(
                env={"CUDA_PATH": str(root / "cuda"), "PATH": ""},
                system_root=root / "windows", binary_dir=root / "sd-bin")
            self.assertEqual(selected.backend, "cuda")
            self.assertEqual(selected.runtime_version, (12,))

    def test_cuda13_runtime_still_uses_downloadable_cuda12_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "cuda" / "bin"
            bin_dir.mkdir(parents=True)
            (bin_dir / "cudart64_13.dll").touch()
            selected = server._detect_cuda(
                env={"CUDA_PATH_V13_2": str(root / "cuda"), "PATH": ""},
                system_root=root / "windows")
            self.assertEqual(selected.backend, "cuda")
            self.assertIsNone(selected.runtime_dir)

    def test_missing_build_prerequisites_select_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(server, "_cuda_build_prerequisites",
                                   return_value=(["CMake", "Ninja"], {})):
                self.assertFalse(server._source_build_sd_cli(root, "86"))

    def test_prebuilt_backend_uses_bundled_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "bin" / "sd-cli.exe"
            binary.parent.mkdir(parents=True)
            binary.touch()
            with mock.patch.object(server, "_SD_CLI_OVERRIDE", False), \
                    mock.patch.object(server, "_detect_linux_cuda", return_value=server.BackendSelection("cuda", (12,), root / "cuda")), \
                    mock.patch.object(server, "_install_cuda_runtime_libraries") as copy_local, \
                    mock.patch.object(server, "SD_CLI", binary), \
                    mock.patch.object(server, "_BUILD_MARKER", root / "bin" / ".sd-cli-backend"), \
                    mock.patch.object(server, "_existing_binary_backend", return_value="cuda"), \
                    mock.patch.object(server, "_detect_cuda", return_value=server.BackendSelection(
                        "cuda", (12,), root / "cuda")), \
                    mock.patch.object(server, "_install_prebuilt_backend") as install, \
                    mock.patch.object(server, "_ensure_prebuilt_cuda_runtime") as ensure_runtime:
                server._prepare_sd_cli()
            install.assert_not_called()
            copy_local.assert_not_called()
            ensure_runtime.assert_called_once_with("cuda")

    def test_mismatched_existing_binary_is_replaced_for_detected_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "sd-cli.exe"
            binary.touch()
            selection = server.BackendSelection("cuda", (12,), Path(tmp))
            with mock.patch.object(server, "_detect_linux_cuda", return_value=server.BackendSelection("cuda", (12,), Path(tmp))), \
                    mock.patch.object(server, "_cuda_root_for_runtime", return_value=None), \
                    mock.patch.object(server, "_ensure_prebuilt_cuda_runtime", return_value=True), \
                    mock.patch.object(server, "_SD_CLI_OVERRIDE", False), \
                    mock.patch.object(server, "SD_CLI", binary), \
                    mock.patch.object(server, "_existing_binary_backend", side_effect=["vulkan", "vulkan"]), \
                    mock.patch.object(server, "_detect_cuda", return_value=selection), \
                    mock.patch.object(server, "_BUILD_MARKER", Path(tmp) / ".sd-cli-backend"), \
                    mock.patch.object(server, "_install_prebuilt_backend") as install:
                server._prepare_sd_cli()
                install.assert_called_once_with("cuda")

    def test_failed_cuda_runtime_install_switches_to_vulkan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "sd-cli.exe"
            binary.touch()
            selection = server.BackendSelection("cuda")
            with mock.patch.object(server, "_detect_linux_cuda", return_value=server.BackendSelection("cuda")), \
                    mock.patch.object(server, "_SD_CLI_OVERRIDE", False), \
                    mock.patch.object(server, "SD_CLI", binary), \
                    mock.patch.object(server, "_existing_binary_backend",
                                      side_effect=["cuda", "cuda", "vulkan"]), \
                    mock.patch.object(server, "_detect_cuda", return_value=selection), \
                    mock.patch.object(server, "_BUILD_MARKER", root / ".sd-cli-backend"), \
                    mock.patch.object(server, "_ensure_prebuilt_cuda_runtime",
                                      return_value=False), \
                    mock.patch.object(server, "_install_prebuilt_backend") as install:
                selected = server._prepare_sd_cli()

            self.assertEqual(selected.backend, "vulkan")
            install.assert_called_once_with("vulkan")

    def test_failed_source_build_runtime_copy_switches_to_vulkan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "sd-cli.exe"
            binary.touch()
            (root / ".sd-cli-backend").write_text("cuda-86\n", encoding="utf-8")
            selection = server.BackendSelection("cuda-source", (12,), root)
            with mock.patch.object(server, "_detect_linux_cuda", return_value=server.BackendSelection("cuda-source", (12,), root)), \
                    mock.patch.object(server, "_SD_CLI_OVERRIDE", False), \
                    mock.patch.object(server, "SD_CLI", binary), \
                    mock.patch.object(server, "_existing_binary_backend",
                                      side_effect=["cuda-source", "cuda-source", "vulkan"]), \
                    mock.patch.object(server, "_detect_cuda", return_value=selection), \
                    mock.patch.object(server, "_BUILD_MARKER", root / ".sd-cli-backend"), \
                    mock.patch.object(server, "_cuda_architecture", return_value="86"), \
                    mock.patch.object(server, "_cuda_root_for_runtime", return_value=root), \
                    mock.patch.object(server, "_install_cuda_runtime_libraries",
                                      side_effect=RuntimeError("copy failed")), \
                    mock.patch.object(server, "_ensure_prebuilt_cuda_runtime") as ensure_runtime, \
                    mock.patch.object(server, "_install_prebuilt_backend") as install:
                selected = server._prepare_sd_cli()

            self.assertEqual(selected.backend, "vulkan")
            ensure_runtime.assert_not_called()
            install.assert_called_once_with("vulkan")

    def test_model_files_are_downloaded_when_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.gguf"
            registry = {"gen": {"files": {"diffusion_model": "model.gguf"}}}
            sources = {("gen", "diffusion_model"): ("org/model", "model.gguf")}

            def download_missing(model, role):
                self.assertEqual((model, role), ("gen", "diffusion_model"))
                model_path.write_bytes(b"model")

            with mock.patch.object(server, "MODELS_REGISTRY", registry), \
                    mock.patch.object(server, "HF_SOURCES", sources), \
                    mock.patch.object(server, "MODELS", Path(tmp)), \
                    mock.patch.object(server, "_role_path", return_value=model_path), \
                    mock.patch.object(server, "_download", side_effect=download_missing) as download:
                server._ensure_files("gen")

            download.assert_called_once_with("gen", "diffusion_model")

    def test_model_cache_searches_other_repositories_when_declared_repo_is_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            expected_repo = cache / "models--org--declared"
            (expected_repo / "snapshots" / "commit-a").mkdir(parents=True)
            alternate_file = (
                cache / "models--org--alternate" / "snapshots" / "commit-b" / "model.gguf"
            )
            alternate_file.parent.mkdir(parents=True)
            alternate_file.touch()
            with mock.patch.object(server, "HF_HUB", cache), \
                    mock.patch.object(server, "MODELS", cache / "local"), \
                    mock.patch.object(server, "MODELS_REGISTRY",
                                      {"gen": {"files": {"diffusion_model": "model.gguf"}}}), \
                    mock.patch.object(server, "HF_SOURCES",
                                      {("gen", "diffusion_model"): ("org/declared", "model.gguf")}):
                self.assertEqual(server._role_path("gen", "diffusion_model"), alternate_file)


if __name__ == "__main__":
    unittest.main()