"""Token usage logging for llama.cpp responses."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TokenLogger:
    """Appends token usage records to a JSON file."""

    def __init__(self, log_path: Path) -> None:
        """Create a logger for the given log file path."""
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_path.exists():
            self.log_path.write_text("[]", encoding="utf-8")

    def log(self, usage: dict[str, Any], mode: str, turn: int) -> None:
        """Append one usage record to the JSON log."""
        records = json.loads(self.log_path.read_text(encoding="utf-8"))
        records.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "mode": mode,
                "turn": turn,
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
            }
        )
        self.log_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
