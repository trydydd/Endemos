"""Git state management for Endemos workspace operations."""

from __future__ import annotations

import subprocess
from pathlib import Path


class GitManager:
    """Wraps local git commands for commit, history, and rollback."""

    def __init__(self, repo_path: Path) -> None:
        """Initialize and bootstrap a git repository if needed."""
        self.repo_path = repo_path.resolve()
        self.repo_path.mkdir(parents=True, exist_ok=True)
        initialized = (self.repo_path / ".git").exists()
        if not initialized:
            self._run(["git", "init"])
        self._run(["git", "config", "user.name", "endemos"])
        self._run(["git", "config", "user.email", "endemos@local"])
        self._run(["git", "config", "commit.gpgsign", "false"])
        if not initialized:
            (self.repo_path / ".gitkeep").touch(exist_ok=True)
            self._run(["git", "add", "-A"])
            self._run(["git", "commit", "-m", "Initialize workspace"])

    def _run(self, args: list[str]) -> str:
        """Run a git command in the workspace repo."""
        completed = subprocess.run(
            args,
            cwd=self.repo_path,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError((completed.stderr or completed.stdout).strip())
        return completed.stdout.strip()

    def status_short(self) -> str:
        """Return compact git status output."""
        return self._run(["git", "status", "--short"])

    def diff_stat(self) -> str:
        """Return git diff stat output."""
        return self._run(["git", "diff", "--stat"])

    def current_hash(self) -> str:
        """Return the current short commit hash."""
        return self._run(["git", "rev-parse", "--short", "HEAD"])

    def commit_all(self, message: str) -> str:
        """Stage all changes and commit if needed, returning the active hash."""
        self._run(["git", "add", "-A"])
        no_changes = subprocess.run(
            ["git", "diff", "--cached", "--quiet"],
            cwd=self.repo_path,
            check=False,
        )
        if no_changes.returncode == 0:
            return self.current_hash()
        self._run(["git", "commit", "-m", message])
        return self.current_hash()

    def history(self, limit: int = 20) -> str:
        """Return git history in one-line form."""
        return self._run(["git", "--no-pager", "log", "--oneline", f"-{limit}"])

    def rollback(self, steps: int = 1) -> str:
        """Reset history back by N commits and return resulting hash."""
        self._run(["git", "reset", "--hard", f"HEAD~{steps}"])
        return self.current_hash()
