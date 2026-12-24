"""Schema helpers, label normalization, and XML judgment parsing."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any


XML_TAG_RE_CACHE: dict[str, re.Pattern[str]] = {}


def normalize_task_id(task_id: str) -> str:
    """Normalize AgentRewardBench task_id to match data/splits.csv.

    Strips `.resized` and `.improved` suffixes while leaving raw file IDs untouched
    for dataset downloads.
    """
    out = task_id.strip()
    for suffix in (".resized", ".improved"):
        out = out.replace(suffix, "")
    return out


def clean_label(label: Any) -> str | int | None:
    if label is None:
        return None
    if isinstance(label, bool):
        return 1 if label else 0
    if isinstance(label, (int, float)):
        return int(label)
    text = str(label).strip().lower().replace("'", "").replace('"', "")
    if not text:
        return None
    return text


def is_unsure(label: Any) -> bool:
    if label is None:
        return True
    cleaned = clean_label(label)
    return cleaned in (None, "unsure", "unknown", "n/a", "none")


def numerize_label(label: Any) -> int | None:
    """Map AgentRewardBench / judge labels to integers.

    - Binary fields (success, side_effect, looping): 1 for Successful/Yes/True,
      0 for Unsuccessful/No/False.
    - Optimality: 1..4.
    - Unsure / empty / unparseable: None.
    """
    cleaned = clean_label(label)
    if cleaned is None:
        return None
    if isinstance(cleaned, int):
        if cleaned in (0, 1, 2, 3, 4):
            return cleaned
        return None
    if cleaned in ("unsure", "unknown", "n/a", "none"):
        return None
    if cleaned in (
        "successful",
        "success",
        "yes",
        "true",
        "pass",
        "passed",
        "completed",
    ):
        return 1
    if cleaned in (
        "unsuccessful",
        "unsuccesful",
        "failure",
        "failed",
        "fail",
        "no",
        "false",
    ):
        return 0
    # Handle verbose prefixes like "yes, ..." or "1. complete failure"
    if cleaned.startswith("1.") or "complete failure" in cleaned:
        return 1
    if cleaned.startswith("2.") or "suboptimal" in cleaned:
        return 2
    if (
        cleaned.startswith("3.")
        or "somewhat optimal" in cleaned
        or "somewhat successful" in cleaned
        or "partially successful" in cleaned
    ):
        return 3
    if cleaned.startswith("4.") or "completely optimal" in cleaned:
        return 4
    if cleaned.startswith(("yes", "true", "successful")):
        return 1
    if cleaned.startswith(("no", "false", "unsuccessful", "unsuccesful", "fail")):
        return 0
    # Extract standalone digit 1..4 if present
    m = re.match(r"^([1-4])\b", cleaned)
    if m:
        return int(m.group(1))
    return None


def _get_tag_content(tag: str, text: str) -> str | None:
    if tag not in XML_TAG_RE_CACHE:
        XML_TAG_RE_CACHE[tag] = re.compile(
            rf"<{tag}>(.*?)</{tag}>", re.IGNORECASE | re.DOTALL
        )
    match = XML_TAG_RE_CACHE[tag].search(text)
    if match:
        return match.group(1).strip()
    return None


def parse_confidence(raw: str | None) -> int | None:
    """Parse optional `<confidence>` integer clamped to [0, 100]."""
    if not raw:
        return None
    m = re.search(r"-?\d+", raw)
    if not m:
        return None
    val = int(m.group(0))
    return max(0, min(100, val))


def parse_judge_xml(text: str | None) -> dict[str, Any]:
    """Parse XML-tagged judge output (`<reasoning>`, `<success>`, `<side>`, `<optimal>`, `<loop>`, optional `<confidence>`)."""
    if not text:
        return {
            "reasoning": None,
            "trajectory_success": None,
            "trajectory_side_effect": None,
            "trajectory_optimality": None,
            "trajectory_looping": None,
            "confidence": None,
            "success_bin": None,
            "side_effect_bin": None,
            "optimality_int": None,
            "looping_bin": None,
            "parse_ok": False,
        }

    reasoning = _get_tag_content("reasoning", text)
    success = _get_tag_content("success", text)
    side = _get_tag_content("side", text)
    optimal = _get_tag_content("optimal", text)
    loop = _get_tag_content("loop", text)
    conf_raw = _get_tag_content("confidence", text)

    success_bin = numerize_label(success)
    side_bin = numerize_label(side)
    opt_int = numerize_label(optimal)
    loop_bin = numerize_label(loop)
    conf_int = parse_confidence(conf_raw)

    return {
        "reasoning": reasoning,
        "trajectory_success": success,
        "trajectory_side_effect": side,
        "trajectory_optimality": optimal,
        "trajectory_looping": loop,
        "confidence": conf_int,
        "success_bin": success_bin if success_bin in (0, 1) else None,
        "side_effect_bin": side_bin if side_bin in (0, 1) else None,
        "optimality_int": opt_int if opt_int in (1, 2, 3, 4) else None,
        "looping_bin": loop_bin if loop_bin in (0, 1) else None,
        "parse_ok": success_bin in (0, 1),
    }


def extract_judge_response_text(judgment: dict[str, Any]) -> str | None:
    """Extract raw assistant message text from an AgentRewardBench judgment JSON."""
    resp = judgment.get("response")
    if isinstance(resp, dict):
        choices = resp.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [
                    p.get("text", "") for p in content if isinstance(p, dict)
                ]
                return "\n".join(parts)
    if isinstance(judgment.get("raw_response"), str):
        return judgment["raw_response"]
    return None


def parse_judgment_record(judgment: dict[str, Any], judge_name: str | None = None) -> dict[str, Any]:
    """Normalize a cloud/local judgment JSON record into a flat verdict dict."""
    jname = judge_name or judgment.get("judge") or "unknown"
    cost_obj = judgment.get("cost")
    if isinstance(cost_obj, dict):
        cost_usd = float(cost_obj.get("total_price") or 0.0)
    elif isinstance(cost_obj, (int, float)):
        cost_usd = float(cost_obj)
    else:
        cost_usd = 0.0

    if jname == "functional":
        summary = (
            (judgment.get("trajectory_info") or {}).get("summary_info") or {}
        )
        cum_reward = summary.get("cum_reward")
        cum_raw = summary.get("cum_raw_reward")
        reward_val = cum_reward if cum_reward is not None else cum_raw
        try:
            succ_bin = 1 if float(reward_val) >= 1.0 else 0
        except (TypeError, ValueError):
            succ_bin = None
        return {
            "judge": jname,
            "reasoning": f"functional cum_reward={reward_val}",
            "success_bin": succ_bin,
            "side_effect_bin": None,
            "optimality_int": None,
            "looping_bin": None,
            "cost_usd": 0.0,
            "parse_ok": succ_bin is not None,
        }

    text = extract_judge_response_text(judgment)
    parsed = parse_judge_xml(text)
    parsed["judge"] = jname
    parsed["cost_usd"] = cost_usd
    return parsed


def load_annotations(csv_path: Path) -> list[dict[str, str]]:
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_splits(csv_path: Path) -> dict[str, str]:
    """Return mapping from normalized task_id -> split ('dev' or 'test')."""
    mapping: dict[str, str] = {}
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            tid = normalize_task_id(row["task_id"])
            mapping[tid] = row["split"].strip().lower()
    return mapping


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def traj_rel_path(row: dict[str, str]) -> str:
    """Exact remote/local relative path for a raw cleaned trajectory JSON."""
    return (
        f"cleaned/{row['benchmark']}/{row['model_name']}/"
        f"{row['exp_name']}/{row['task_id']}.json"
    )


def judgment_rel_path(row: dict[str, str], judge: str) -> str:
    """Exact remote/local relative path for a raw published judgment JSON."""
    return (
        f"judgments/{row['benchmark']}/{row['model_name']}/"
        f"{judge}/{row['task_id']}.json"
    )


def unique_annotated_trajectories(
    annotations: list[dict[str, str]],
    splits: dict[str, str] | None = None,
    split_filter: str | None = None,
) -> list[dict[str, str]]:
    """Return deduplicated trajectory rows (preserving first occurrence order).

    Each dict keeps raw `benchmark`, `model_name`, `exp_name`, `task_id` plus
    `norm_task_id` and `split`.
    """
    seen: set[tuple[str, str, str]] = set()
    out: list[dict[str, str]] = []
    for row in annotations:
        key = (row["benchmark"], row["model_name"], row["task_id"])
        if key in seen:
            continue
        seen.add(key)
        norm_tid = normalize_task_id(row["task_id"])
        sp = splits.get(norm_tid, "unknown") if splits else "unknown"
        if split_filter and sp != split_filter:
            continue
        enriched = dict(row)
        enriched["norm_task_id"] = norm_tid
        enriched["split"] = sp
        out.append(enriched)
    return out


def get_primary_annotations(
    annotations: list[dict[str, str]],
    splits: dict[str, str] | None = None,
    split_filter: str | None = None,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Return one canonical primary human annotation per unique trajectory.

    Matches AgentRewardBench practice: uses the first annotator encountered for
    each `(benchmark, model_name, task_id)` key.
    """
    primaries: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in annotations:
        key = (row["benchmark"], row["model_name"], row["task_id"])
        if key in primaries:
            continue
        norm_tid = normalize_task_id(row["task_id"])
        sp = splits.get(norm_tid, "unknown") if splits else "unknown"
        if split_filter and sp != split_filter:
            continue
        primaries[key] = {
            **row,
            "norm_task_id": norm_tid,
            "split": sp,
            "success_bin": numerize_label(row.get("trajectory_success")),
            "side_effect_bin": numerize_label(row.get("trajectory_side_effect")),
            "optimality_int": numerize_label(row.get("trajectory_optimality")),
            "looping_bin": numerize_label(row.get("trajectory_looping")),
        }
    return primaries


def parse_action_target_bid(action: str | None) -> str | None:
    """Extract target element bid from actions like click('123'), fill('45', 'abc')."""
    if not action:
        return None
    m = re.search(
        r"\b(?:click|dblclick|hover|fill|type|select_option|clear|focus|press|drag_and_drop)\s*\(\s*['\"]?([A-Za-z0-9_-]+)['\"]?",
        action,
    )
    if m:
        return m.group(1)
    return None
