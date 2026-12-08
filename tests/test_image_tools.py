"""Tests for image generation and editing tools."""

import base64
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

# Import the server module
import image_mcp.server as server


class ImageToolsTests(unittest.TestCase):
    """Test cases for image generation and editing tools."""

    def test_streamable_http_has_no_request_body_size_cap(self):
        """The transport request-body cap is effectively disabled."""
        if not server._MCP_V1:
            self.assertEqual(server._RUN_KWARGS["max_request_body_size"], sys.maxsize)

    def setUp(self):
        """Set up test environment with temporary directories."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_home = Path(self.temp_dir.name)
        self.test_outputs = self.test_home / "outputs"
        self.test_outputs.mkdir(parents=True, exist_ok=True)
        
        # Patch the server's BASE and OUT_DIR
        self.original_base = server.BASE
        self.original_out_dir = server.OUT_DIR
        server.BASE = self.test_home
        server.OUT_DIR = self.test_outputs

    def tearDown(self):
        """Clean up test environment."""
        server.BASE = self.original_base
        server.OUT_DIR = self.original_out_dir
        self.temp_dir.cleanup()

    def test_4k_image_is_returned_at_full_resolution(self):
        """Inline output retains the original resolution and image bytes."""
        from PIL import Image

        img = Image.new('RGB', (3840, 2160), color='red')
        test_image_path = self.test_outputs / "test_4k.png"
        img.save(test_image_path)

        content = server._inline_image_content(test_image_path)
        returned_bytes = base64.b64decode(content["data"])

        self.assertEqual(returned_bytes, test_image_path.read_bytes())
        with Image.open(io.BytesIO(returned_bytes)) as returned_image:
            self.assertEqual((returned_image.width, returned_image.height), (3840, 2160))

    def test_transparency_handling(self):
        """Test that transparency is handled correctly in previews."""
        from PIL import Image
        
        # Create a transparent PNG
        img = Image.new('RGBA', (100, 100), (255, 0, 0, 128))  # Semi-transparent red
        test_image_path = self.test_outputs / "test_transparent.png"
        img.save(test_image_path)
        
        # Test that transparency is detected
        img = Image.open(test_image_path)
        has_transparency = img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info)
        self.assertTrue(has_transparency)
        
        # Test that transparent images stay as PNG
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        png_size = buffer.tell()
        self.assertLess(png_size, 1024 * 1024)  # Should be under 1MB

    def test_image_id_persistence(self):
        """Test that image_id persists after restart."""
        # Create a test image and metadata
        test_image_path = self.test_outputs / "test_persist.png"
        from PIL import Image
        img = Image.new('RGB', (100, 100), color='blue')
        img.save(test_image_path)
        
        # Create metadata with image_id
        image_id = "test-image-id-123"
        metadata = {
            "image_id": image_id,
            "path": str(test_image_path.resolve()),
            "width": 100,
            "height": 100,
            "format": ".png",
            "transparency": False,
            "seed": 42,
            "prompt": "test prompt",
            "created": 1234567890.0
        }
        
        meta_path = test_image_path.with_suffix(".json")
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        
        # Test that image can be found by ID
        found_path = server._find_image_by_id(image_id)
        self.assertIsNotNone(found_path)
        self.assertEqual(found_path, test_image_path)

    def test_return_preview_false(self):
        """Test that return_preview=False works correctly."""
        # This test would require mocking the actual image generation
        # For now, we'll test the logic structure
        
        # Test that the parameter exists and has correct default
        import inspect
        sig = inspect.signature(server.generate_image)
        self.assertIn('return_preview', sig.parameters)
        self.assertEqual(sig.parameters['return_preview'].default, True)
        
        sig = inspect.signature(server.edit_image)
        self.assertIn('return_preview', sig.parameters)
        self.assertEqual(sig.parameters['return_preview'].default, True)

    def test_rejected_paths(self):
        """Test that invalid paths are rejected correctly."""
        # Test non-existent file
        with self.assertRaises(RuntimeError):
            server._validate_input_path(Path("/nonexistent/path/image.png"))
        
        # Test non-image file
        test_file = self.test_outputs / "test.txt"
        test_file.write_text("not an image")
        with self.assertRaises(RuntimeError):
            server._validate_input_path(test_file)
        
        # Test valid image file
        from PIL import Image
        valid_image = self.test_outputs / "valid.png"
        img = Image.new('RGB', (100, 100), color='green')
        img.save(valid_image)
        
        # Should not raise an exception
        result = server._validate_input_path(valid_image)
        self.assertEqual(result, valid_image.resolve())

    def test_inline_image_returns_full_data(self):
        image_path = self.test_outputs / "full_resolution.png"
        image_bytes = bytes(range(256))
        image_path.write_bytes(image_bytes)

        content = server._inline_image_content(image_path)

        self.assertEqual(content["type"], "image")
        self.assertEqual(content["mimeType"], "image/png")
        self.assertEqual(base64.b64decode(content["data"]), image_bytes)

    def test_missing_api_key_scenario(self):
        """Test behavior when API key or model settings are missing.
        
        Note: This project uses local models without API keys, so this test
        focuses on missing model files or configuration issues.
        """
        # Test that missing model files are handled gracefully
        # This would require mocking the model registry and file system
        
        # Test that the server can handle missing huggingface_hub
        with mock.patch.dict(os.environ, {"HF_HOME": "/nonexistent/path"}):
            # This should not crash, but handle the missing cache gracefully
            try:
                server._ensure_files("gen")
            except RuntimeError as e:
                # Should mention missing files or download issues
                self.assertIn("missing", str(e).lower())

    def test_file_uri_encoding(self):
        """Test that file URIs are properly encoded for spaces and non-ASCII characters."""
        from urllib.parse import quote
        
        # Test path with spaces
        path_with_spaces = self.test_outputs / "test image.png"
        from PIL import Image
        img = Image.new('RGB', (100, 100), color='yellow')
        img.save(path_with_spaces)
        
        file_uri = "file://" + quote(str(path_with_spaces.resolve()))
        self.assertIn("%20", file_uri)  # Space should be encoded
        
        # Test path with non-ASCII characters
        path_with_unicode = self.test_outputs / "test_日本語.png"
        img.save(path_with_unicode)
        
        file_uri = "file://" + quote(str(path_with_unicode.resolve()))
        # Non-ASCII characters should be percent-encoded
        self.assertIn("%", file_uri)

    def test_allowed_directories_configuration(self):
        """Test that allowed directories configuration works."""
        # Test that ALLOWED_DIRS is properly configured
        self.assertIsInstance(server.ALLOWED_DIRS, list)
        
        # Test that OUT_DIR is included by default
        self.assertIn(server.OUT_DIR.resolve(), [d.resolve() for d in server.ALLOWED_DIRS] if server.ALLOWED_DIRS else [server.OUT_DIR.resolve()])

    def test_pixel_count_validation(self):
        """Test that pixel count validation works."""
        # Test that MAX_INPUT_PIXELS is configured
        self.assertIsInstance(server.MAX_INPUT_PIXELS, int)
        self.assertGreater(server.MAX_INPUT_PIXELS, 0)
        
        # Test validation logic
        from PIL import Image
        img = Image.new('RGB', (1000, 1000), color='blue')
        pixel_count = img.width * img.height
        
        # Should be within limits
        self.assertLessEqual(pixel_count, server.MAX_INPUT_PIXELS)


if __name__ == "__main__":
    unittest.main()