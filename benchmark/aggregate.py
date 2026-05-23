"""Aggregate benchmark result files into a unified report.

Reads up to three JSON files from a results directory:

  scenarios_endemos.json   — written by scenario_tests.py --mode endemos
  scenarios_harness.json   — written by scenario_tests.py --mode harness
  compare_summary.json     — written by compare.py

All three are optional.  Missing files are noted as skipped in the output.
This lets a CI run (endemos + compare, no harness) produce a valid partial report.

Writes:
  report.json   machine-readable merged view
  report.md     human-readable markdown (also used as GitHub Actions step summary)

Usage
-----
  python3 benchmark/aggregate.py
  python3 benchmark/aggregate.py --results-dir benchmark/results
  python3 benchmark/aggregate.py --results-dir /tmp/results --report-dir /tmp/out
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path


# ── helpers ──────────────────────────────────────────────────────────────────


def load_json(path: Path) -> dict | None:
    """Load a JSON file, returning None if the file is absent or malformed."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        print(f"[aggregate] warning: could not read {path}: {exc}", file=sys.stderr)
        return None


# ── report builders ───────────────────────────────────────────────────────────


def build_report_json(
    endemos: dict | None,
    harness: dict | None,
    compare: dict | None,
) -> dict:
    """Merge the three result files into a single machine-readable dict."""
    suites_skipped = []
    if endemos is None:
        suites_skipped.append("scenarios_endemos")
    if harness is None:
        suites_skipped.append("scenarios_harness")
    if compare is None:
        suites_skipped.append("compare")

    return {
        "schema_version": 1,
        "generated_at": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "suites_skipped": suites_skipped,
        "scenarios_endemos": endemos,
        "scenarios_harness": harness,
        "compare": compare,
    }


def build_report_md(
    endemos: dict | None,
    harness: dict | None,
    compare: dict | None,
) -> str:
    """Render a human-readable markdown report."""
    lines: list[str] = []
    ts = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    lines.append(f"# Endemos Benchmark Report\n\n_Generated {ts}_\n")

    # ── scenario results ──────────────────────────────────────────────────────
    lines.append("## Scenario Tests\n")

    if endemos is None and harness is None:
        lines.append("_No scenario results available._\n")
    else:
        # Summary table header
        lines.append(
            "| Scenario | Endemos | Harness | Prompt ↓ | Compl ↓ | Total ↓ |"
        )
        lines.append("|---|---|---|---|---|---|")

        # Build scenario name union
        endemos_map: dict[str, dict] = {}
        harness_map: dict[str, dict] = {}
        if endemos:
            endemos_map = {s["name"]: s for s in endemos.get("scenarios", [])}
        if harness:
            harness_map = {s["name"]: s for s in harness.get("scenarios", [])}

        all_names = sorted(set(endemos_map) | set(harness_map))

        for name in all_names:
            e = endemos_map.get(name)
            h = harness_map.get(name)

            e_status = ("✅" if e and e["passed"] else "❌") if e else "*skip*"
            h_status = ("✅" if h and h["passed"] else "❌") if h else "*skip*"

            # Token diff columns: endemos vs harness (endemos baseline)
            if e and h:
                pdiff = e["prompt_tokens"] - h["prompt_tokens"]
                cdiff = e["completion_tokens"] - h["completion_tokens"]
                tdiff = e["total_tokens"] - h["total_tokens"]

                def fmt(v: int) -> str:
                    return f"+{v}" if v > 0 else str(v)

                pdiff_s = fmt(pdiff)
                cdiff_s = fmt(cdiff)
                tdiff_s = fmt(tdiff)
            else:
                pdiff_s = cdiff_s = tdiff_s = "—"

            lines.append(
                f"| `{name}` | {e_status} | {h_status} | {pdiff_s} | {cdiff_s} | {tdiff_s} |"
            )

        lines.append("")

        # Totals row per mode
        for label, data in (("Endemos", endemos), ("Harness", harness)):
            if data:
                t = data["totals"]
                passed = t["passed"]
                failed = t["failed"]
                model = data.get("model", "—")
                mode = data.get("mode", "—")
                lines.append(
                    f"**{label}** ({model}, mode=`{mode}`): "
                    f"{passed} passed / {failed} failed — "
                    f"prompt {t['prompt_tokens']:,} · "
                    f"compl {t['completion_tokens']:,} · "
                    f"total {t['total_tokens']:,}\n"
                )

    # ── token efficiency comparison ───────────────────────────────────────────
    lines.append("## Token Efficiency (Traditional vs Endemos)\n")

    if compare is None:
        lines.append("_No compare results available._\n")
    else:
        trad = compare["traditional"]
        end_ = compare["endemos"]
        sav = compare["savings"]
        model = compare.get("model", "—")

        lines.append(f"Model: `{model}`\n")
        lines.append("| Mode | Prompt | Completion | Total |")
        lines.append("|---|---|---|---|")
        lines.append(
            f"| Traditional | {trad['prompt_tokens']:,} | {trad['completion_tokens']:,} | {trad['total_tokens']:,} |"
        )
        lines.append(
            f"| Endemos | {end_['prompt_tokens']:,} | {end_['completion_tokens']:,} | {end_['total_tokens']:,} |"
        )
        lines.append(
            f"| **Saved** | — | — | **{sav['total_tokens']:,} ({sav['percent']}%)** |"
        )
        lines.append("")

    return "\n".join(lines)


# ── entry point ───────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate benchmark result files into report.json and report.md.",
    )
    parser.add_argument(
        "--results-dir",
        metavar="PATH",
        default="benchmark/results",
        help="Directory containing scenario/compare JSON result files (default: benchmark/results).",
    )
    parser.add_argument(
        "--report-dir",
        metavar="PATH",
        default=None,
        help="Directory to write report.json and report.md (default: same as --results-dir).",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    report_dir = Path(args.report_dir) if args.report_dir else results_dir
    report_dir.mkdir(parents=True, exist_ok=True)

    endemos = load_json(results_dir / "scenarios_endemos.json")
    harness = load_json(results_dir / "scenarios_harness.json")
    compare = load_json(results_dir / "compare_summary.json")

    found = sum(x is not None for x in (endemos, harness, compare))
    if found == 0:
        print(
            f"[aggregate] no result files found in {results_dir}. "
            "Run scenario_tests.py or compare.py with --results-file / --summary-file first.",
            file=sys.stderr,
        )
        sys.exit(1)

    skipped = [
        name
        for name, data in (
            ("scenarios_endemos", endemos),
            ("scenarios_harness", harness),
            ("compare_summary", compare),
        )
        if data is None
    ]
    if skipped:
        print(f"[aggregate] note: missing files (will appear as skipped): {skipped}")

    report_json = build_report_json(endemos, harness, compare)
    report_md = build_report_md(endemos, harness, compare)

    json_path = report_dir / "report.json"
    md_path = report_dir / "report.md"

    json_path.write_text(
        json.dumps(report_json, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(report_md, encoding="utf-8")

    print(f"[aggregate] wrote {json_path}")
    print(f"[aggregate] wrote {md_path}")
    print(f"\n--- report ---\n{report_md}")


if __name__ == "__main__":
    main()
