"""Token usage logging for llama.cpp responses."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TokenLogger:
    """Appends token usage records to a JSONL file (one record per line)."""

    def __init__(self, log_path: Path) -> None:
        """Create a logger for the given log file path."""
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # Touch the file so it exists; appending is O(1) — no full-rewrite.
        if not self.log_path.exists():
            self.log_path.touch()

    def log(self, usage: dict[str, Any], mode: str, turn: int) -> None:
        """Append one usage record as a JSON line to the log."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "mode": mode,
            "turn": turn,
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
