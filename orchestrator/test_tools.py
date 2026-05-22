"""Focused tests for filesystem tool behavior."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools import ToolError, ToolExecutor


class ToolExecutorTest(unittest.TestCase):
    """Validate core tool executor behaviors."""

    def setUp(self) -> None:
        """Create isolated workspace for each test."""
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name)
        self.tools = ToolExecutor(self.workspace)

    def tearDown(self) -> None:
        """Clean up temporary workspace."""
        self.tmp.cleanup()

    def test_write_read_patch_delete_cycle(self) -> None:
        """Write, read, patch, and delete a file successfully."""
        self.tools.write_file("a.txt", "hello")
        content = self.tools.read_file("a.txt")
        self.assertEqual(content["content"], "hello")

        self.tools.patch_file("a.txt", "hello", "world")
        patched = self.tools.read_file("a.txt")
        self.assertEqual(patched["content"], "world")

        self.tools.delete_file("a.txt")
        with self.assertRaises(ToolError):
            self.tools.read_file("a.txt")

    def test_path_traversal_is_rejected(self) -> None:
        """Reject path traversal attempts escaping workspace."""
        with self.assertRaises(ToolError):
            self.tools.write_file("../escape.txt", "bad")

    def test_run_cmd_allowlist(self) -> None:
        """Allow safe commands and block non-allowlisted commands."""
        ok = self.tools.run_cmd("pwd")
        self.assertEqual(ok["code"], 0)

        with self.assertRaises(ToolError):
            self.tools.run_cmd("")
        with self.assertRaises(ToolError):
            self.tools.run_cmd("   ")
        with self.assertRaises(ToolError):
            self.tools.run_cmd("rm -rf .")


if __name__ == "__main__":
    unittest.main()
