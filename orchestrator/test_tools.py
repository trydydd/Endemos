"""Tests for filesystem tool behaviour and conversation pruning."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from tools import ToolError, ToolExecutor

# Make main importable when running from the orchestrator directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from main import MAX_HISTORY_CHARS, prune_conversation


# ── ToolExecutor tests ────────────────────────────────────────────────────────


class ToolExecutorTest(unittest.TestCase):
    """Validate core tool executor behaviours."""

    def setUp(self) -> None:
        """Create an isolated workspace for each test."""
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name)
        self.tools = ToolExecutor(self.workspace)

    def tearDown(self) -> None:
        """Clean up temporary workspace."""
        self.tmp.cleanup()

    # ── original tests (preserved) ───────────────────────────────────────────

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
            self.tools.run_cmd("rm -rf .")

    # ── patch_file edge cases ─────────────────────────────────────────────────

    def test_patch_file_replaces_only_first_occurrence(self) -> None:
        """patch_file must replace exactly the first match, not all of them."""
        self.tools.write_file("dup.txt", "foo foo foo")
        self.tools.patch_file("dup.txt", "foo", "bar")
        result = self.tools.read_file("dup.txt")
        self.assertEqual(result["content"], "bar foo foo")

    def test_patch_file_missing_old_str_raises(self) -> None:
        """patch_file raises ToolError when old_str is not present."""
        self.tools.write_file("x.txt", "hello")
        with self.assertRaises(ToolError):
            self.tools.patch_file("x.txt", "missing", "replacement")

    # ── read_file edge cases ──────────────────────────────────────────────────

    def test_read_empty_file(self) -> None:
        """Read a zero-byte file returns an empty content string."""
        self.tools.write_file("empty.txt", "")
        result = self.tools.read_file("empty.txt")
        self.assertEqual(result["content"], "")

    # ── list_dir ──────────────────────────────────────────────────────────────

    def test_list_dir_flat(self) -> None:
        """list_dir returns immediate children only when recursive=False."""
        self.tools.write_file("a.txt", "a")
        self.tools.write_file("b.txt", "b")
        self.tools.write_file("sub/c.txt", "c")  # nested — should NOT appear flat
        result = self.tools.list_dir(".", recursive=False)
        names = result["entries"]
        self.assertIn("a.txt", names)
        self.assertIn("b.txt", names)
        self.assertIn("sub", names)
        self.assertNotIn("sub/c.txt", names)

    def test_list_dir_recursive(self) -> None:
        """list_dir with recursive=True includes nested entries."""
        self.tools.write_file("a.txt", "a")
        self.tools.write_file("sub/b.txt", "b")
        self.tools.write_file("sub/deep/c.txt", "c")
        result = self.tools.list_dir(".", recursive=True)
        names = result["entries"]
        self.assertIn("sub/b.txt", names)
        self.assertIn("sub/deep/c.txt", names)

    def test_list_dir_not_found_raises(self) -> None:
        """list_dir raises ToolError for a non-existent directory."""
        with self.assertRaises(ToolError):
            self.tools.list_dir("does_not_exist")

    def test_list_dir_cap_truncates(self) -> None:
        """list_dir caps output at MAX_LIST_ENTRIES and sets truncated flag."""
        self.tools.MAX_LIST_ENTRIES = 3
        for i in range(5):
            self.tools.write_file(f"f{i}.txt", "x")
        result = self.tools.list_dir(".", recursive=False)
        self.assertEqual(len(result["entries"]), 3)
        self.assertTrue(result.get("truncated"))
        self.assertIn("note", result)

    def test_list_dir_no_truncation_flag_when_under_cap(self) -> None:
        """truncated flag is absent when entry count is within the cap."""
        self.tools.write_file("only.txt", "x")
        result = self.tools.list_dir(".", recursive=False)
        self.assertNotIn("truncated", result)

    # ── move_file ─────────────────────────────────────────────────────────────

    def test_move_file_into_subdir(self) -> None:
        """move_file creates missing destination directories."""
        self.tools.write_file("src.txt", "data")
        self.tools.move_file("src.txt", "nested/dir/dst.txt")
        self.assertFalse((self.workspace / "src.txt").exists())
        result = self.tools.read_file("nested/dir/dst.txt")
        self.assertEqual(result["content"], "data")

    def test_move_file_missing_source_raises(self) -> None:
        """move_file raises ToolError when the source file does not exist."""
        with self.assertRaises(ToolError):
            self.tools.move_file("ghost.txt", "dest.txt")

    # ── mkdir ─────────────────────────────────────────────────────────────────

    def test_mkdir_creates_directory(self) -> None:
        """mkdir creates a directory and all missing parents."""
        result = self.tools.make_dir("a/b/c")
        self.assertTrue((self.workspace / "a" / "b" / "c").is_dir())
        self.assertEqual(result["created"], True)

    def test_mkdir_is_idempotent(self) -> None:
        """mkdir does not raise when the directory already exists."""
        self.tools.make_dir("existing")
        self.tools.make_dir("existing")  # should not raise

    def test_mkdir_traversal_rejected(self) -> None:
        """mkdir rejects paths that escape the workspace."""
        with self.assertRaises(ToolError):
            self.tools.make_dir("../outside")

    # ── execute dispatcher ────────────────────────────────────────────────────

    def test_execute_mkdir_dispatch(self) -> None:
        """execute() routes mkdir payloads to make_dir."""
        self.tools.execute({"tool": "mkdir", "path": "dispatched_dir"})
        self.assertTrue((self.workspace / "dispatched_dir").is_dir())

    def test_execute_unknown_tool_raises(self) -> None:
        """execute() raises ToolError for unrecognised tool names."""
        with self.assertRaises(ToolError):
            self.tools.execute({"tool": "explode"})


# ── prune_conversation tests ──────────────────────────────────────────────────


class PruneConversationTest(unittest.TestCase):
    """Validate conversation history pruning in the orchestrator."""

    @staticmethod
    def _make_msg(role: str, chars: int) -> dict[str, str]:
        return {"role": role, "content": "x" * chars}

    def test_no_prune_when_under_limit(self) -> None:
        """Conversation under the char limit is left intact."""
        conv = [
            self._make_msg("user", 100),
            self._make_msg("assistant", 100),
        ]
        prune_conversation(conv)
        self.assertEqual(len(conv), 2)

    def test_prune_drops_oldest_pair(self) -> None:
        """The oldest user+assistant pair is dropped when over the limit."""
        # Build a conversation that is just over the cap.
        pair_chars = MAX_HISTORY_CHARS // 2 + 1  # two pairs will exceed the limit
        conv = [
            self._make_msg("user", pair_chars),
            self._make_msg("assistant", pair_chars),
            self._make_msg("user", 10),
            self._make_msg("assistant", 10),
        ]
        original_last = conv[-1]
        prune_conversation(conv)
        # The first pair should have been dropped; the last message must survive.
        self.assertLessEqual(len(conv), 2)
        self.assertIs(conv[-1], original_last)

    def test_prune_leaves_last_message_intact(self) -> None:
        """The most recent message is never removed by pruning."""
        chars_per = MAX_HISTORY_CHARS // 4
        conv = [self._make_msg("user" if i % 2 == 0 else "assistant", chars_per) for i in range(8)]
        last = conv[-1]
        prune_conversation(conv)
        self.assertIs(conv[-1], last)

    def test_prune_is_noop_on_empty(self) -> None:
        """prune_conversation does not crash on an empty list."""
        conv: list[dict[str, str]] = []
        prune_conversation(conv)
        self.assertEqual(conv, [])

    def test_prune_is_noop_on_single_message(self) -> None:
        """A single oversized message is not dropped (nothing to pair with)."""
        conv = [self._make_msg("user", MAX_HISTORY_CHARS + 1)]
        prune_conversation(conv)
        self.assertEqual(len(conv), 1)


if __name__ == "__main__":
    unittest.main()
