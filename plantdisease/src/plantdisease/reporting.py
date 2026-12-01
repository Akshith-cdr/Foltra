"""Small stable CSV/JSON outputs and source/class arithmetic."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def write_json(path: Path, data: Any) -> None:
    """Write reviewable JSON into a newly allocated report directory."""
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    """Write quoted UTF-8 CSV, including a header when the result has no rows."""
    columns = fields or list(dict.fromkeys(key for row in rows for key in row))
    if not columns:
        columns = ["status"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def class_counts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Count objects and distinct sources separately for every role/original label."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["role"], row["original_label"]].append(row)
    return [
        {
            "role": role,
            "original_label": label,
            "mapped_label": values[0]["mapped_label"],
            "status": values[0]["status"],
            "objects": len(values),
            "source_images": len({r["source_id"] for r in values}),
        }
        for (role, label), values in sorted(grouped.items())
    ]


def totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize both object and source totals by origin and role."""
    result: dict[str, Any] = {}
    for origin in sorted({r["origin"] for r in rows}):
        selected = [r for r in rows if r["origin"] == origin]
        result[origin] = {
            "objects_by_role": dict(Counter(r["role"] for r in selected)),
            "sources_by_role": dict(
                Counter(role for _, role in {(r["source_id"], r["role"]) for r in selected})
            ),
        }
    return result
