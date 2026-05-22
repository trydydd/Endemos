"""Filesystem tool implementations for Endemos."""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import Any


class ToolError(Exception):
    """Raised when a tool invocation fails."""


class ToolExecutor:
    """Executes filesystem and command tools within a confined workspace."""

    # git is intentionally excluded: all git operations go through GitManager.
    # Allowing raw `git` here would let the model run `git push`, `git remote add`, etc.
    ALLOWLIST = {
        "cat",
        "echo",
        "find",
        "head",
        "ls",
        "pwd",
        "python",
        "python3",
        "pytest",
        "tail",
        "wc",
    }

    def __init__(self, workspace: Path) -> None:
        """Create a tool executor bound to a workspace directory."""
        self.workspace = workspace.resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

    def _resolve_workspace_path(self, raw_path: str) -> Path:
        """Resolve a path and reject traversal outside workspace."""
        candidate = (self.workspace / raw_path).resolve()
        try:
            candidate.relative_to(self.workspace)
        except ValueError:
            raise ToolError("Path traversal detected: path escapes workspace boundary")
        return candidate

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        """Write content to a file in the workspace."""
        target = self._resolve_workspace_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"path": str(target.relative_to(self.workspace)), "bytes": len(content.encode("utf-8"))}

    def read_file(self, path: str) -> dict[str, Any]:
        """Read and return UTF-8 file content."""
        target = self._resolve_workspace_path(path)
        if not target.exists() or not target.is_file():
            raise ToolError(f"File not found: {path}")
        return {"path": str(target.relative_to(self.workspace)), "content": target.read_text(encoding="utf-8")}

    def patch_file(self, path: str, old_str: str, new_str: str) -> dict[str, Any]:
        """Patch file content by replacing one required substring."""
        target = self._resolve_workspace_path(path)
        if not target.exists() or not target.is_file():
            raise ToolError(f"File not found: {path}")
        content = target.read_text(encoding="utf-8")
        if old_str not in content:
            raise ToolError(f"Substring '{old_str}' not found in {path}")
        updated = content.replace(old_str, new_str, 1)
        target.write_text(updated, encoding="utf-8")
        return {"path": str(target.relative_to(self.workspace)), "replaced": 1}

    def delete_file(self, path: str) -> dict[str, Any]:
        """Delete a file from the workspace."""
        target = self._resolve_workspace_path(path)
        if not target.exists() or not target.is_file():
            raise ToolError(f"File not found: {path}")
        target.unlink()
        return {"path": str(target.relative_to(self.workspace)), "deleted": True}

    def list_dir(self, path: str, recursive: bool = False) -> dict[str, Any]:
        """List directory entries with optional recursive traversal."""
        target = self._resolve_workspace_path(path)
        if not target.exists() or not target.is_dir():
            raise ToolError(f"Directory not found: {path}")

        if recursive:
            entries = sorted(
                str(item.relative_to(self.workspace))
                for item in target.rglob("*")
            )
        else:
            entries = sorted(
                str(item.relative_to(self.workspace))
                for item in target.iterdir()
            )

        return {"path": str(target.relative_to(self.workspace)), "entries": entries}

    def move_file(self, src: str, dst: str) -> dict[str, Any]:
        """Move a file from source path to destination path."""
        source = self._resolve_workspace_path(src)
        target = self._resolve_workspace_path(dst)
        if not source.exists() or not source.is_file():
            raise ToolError(f"Source file not found: {src}")
        src_rel = str(source.relative_to(self.workspace))
        dst_rel = str(target.relative_to(self.workspace))
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
        return {
            "src": src_rel,
            "dst": dst_rel,
        }

    def run_cmd(self, command: str, workdir: str | None = None) -> dict[str, Any]:
        """Run an allowlisted command with a timeout."""
        parts = shlex.split(command)
        if not parts:
            raise ToolError("Empty command")
        if parts[0] not in self.ALLOWLIST:
            raise ToolError(f"Command '{parts[0]}' is not allowlisted")

        cwd = self.workspace if workdir is None else self._resolve_workspace_path(workdir)
        if not cwd.is_dir():
            raise ToolError("workdir is not a directory")

        completed = subprocess.run(
            parts,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return {
            "command": command,
            "workdir": str(cwd.relative_to(self.workspace)) if cwd != self.workspace else ".",
            "code": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a parsed tool payload to the matching implementation."""
        tool = payload.get("tool")
        if tool == "write_file":
            return self.write_file(path=payload["path"], content=payload["content"])
        if tool == "read_file":
            return self.read_file(path=payload["path"])
        if tool == "patch_file":
            return self.patch_file(path=payload["path"], old_str=payload["old_str"], new_str=payload["new_str"])
        if tool == "delete_file":
            return self.delete_file(path=payload["path"])
        if tool == "list_dir":
            return self.list_dir(path=payload["path"], recursive=bool(payload.get("recursive", False)))
        if tool == "move_file":
            return self.move_file(src=payload["src"], dst=payload["dst"])
        if tool == "run_cmd":
            return self.run_cmd(command=payload["command"], workdir=payload.get("workdir"))
        raise ToolError(f"Unknown tool '{tool}'")
