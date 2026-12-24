"""Resumable, bandwidth-efficient downloader for McGill-NLP/agent-reward-bench."""

from __future__ import annotations

import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

from .l1_rules import audit_trajectory_l1
from .schema import (
    judgment_rel_path,
    load_annotations,
    load_json,
    load_splits,
    save_json,
    traj_rel_path,
    unique_annotated_trajectories,
)

REPO_ID = "McGill-NLP/agent-reward-bench"
# huggingface.co serves Content-Encoding: gzip (dramatically smaller & faster for JSON)
MIRRORS = [
    f"https://huggingface.co/datasets/{REPO_ID}/resolve/main",
    f"https://hf-mirror.com/datasets/{REPO_ID}/resolve/main",
]
API_MIRRORS = [
    f"https://huggingface.co/api/datasets/{REPO_ID}/tree/main",
    f"https://hf-mirror.com/api/datasets/{REPO_ID}/tree/main",
]

METADATA_FILES = [
    "data/annotations.csv",
    "data/splits.csv",
    "data/complete_task_ids.csv",
]

# Compact AXTree judges (3-45 KB each vs. 2.6 MB screenshot-embedded judges),
# and noscreen AXTree judges outperform noaxtree screenshot-only judges on AgentRewardBench.
DEFAULT_JUDGES = [
    "functional",
    "gpt-4o-mini-noscreen",
    "gpt-4o-noscreen",
    "claude-3.7-sonnet-noscreen",
]

BLOAT_STEP_FIELDS = ("axtree_obj", "extra_element_properties", "chat_messages")


def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": "agent-trace-qa/0.1",
            "Accept-Encoding": "gzip, deflate",
        }
    )
    return s


def compact_trajectory_dict(traj: dict[str, Any]) -> dict[str, Any]:
    """Strip bloated unused fields from each step while preserving all QA/UI fields."""
    out = dict(traj)
    steps = traj.get("steps")
    if isinstance(steps, list):
        compact_steps = []
        for s in steps:
            if isinstance(s, dict):
                cs = {k: v for k, v in s.items() if k not in BLOAT_STEP_FIELDS}
                compact_steps.append(cs)
            else:
                compact_steps.append(s)
        out["steps"] = compact_steps
    return out


def compact_existing_file(path: Path) -> bool:
    """Compact an already-downloaded cleaned trajectory JSON in place if bloated."""
    if not path.exists() or path.stat().st_size < 1_000_000:
        return False
    try:
        data = load_json(path)
        steps = data.get("steps") or []
        has_bloat = any(
            isinstance(s, dict) and any(f in s for f in BLOAT_STEP_FIELDS)
            for s in steps
        )
        if not has_bloat:
            return False
        compacted = compact_trajectory_dict(data)
        tmp = path.with_suffix(".compact.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(compacted, f, ensure_ascii=False)
        tmp.replace(path)
        return True
    except Exception:
        return False


def download_file(
    rel_path: str,
    dest_root: Path,
    timeout: int = 45,
    overwrite: bool = False,
    compact_json: bool = False,
    retries: int = 2,
    session: requests.Session | None = None,
) -> tuple[str, str]:
    """Download a single relative file with mirror fallback & transient-error retries."""
    dest = dest_root / rel_path
    if not overwrite and dest.exists() and dest.stat().st_size > 0:
        if compact_json and rel_path.startswith("cleaned/") and rel_path.endswith(".json"):
            compact_existing_file(dest)
        return (rel_path, "cached")

    sess = session or _make_session()
    last_err = ""
    not_found_count = 0
    for base in MIRRORS:
        url = f"{base}/{rel_path}"
        for attempt in range(retries + 1):
            try:
                resp = sess.get(url, timeout=timeout)
                if resp.status_code == 200:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dest.with_suffix(dest.suffix + ".tmp")
                    if compact_json and rel_path.startswith("cleaned/") and rel_path.endswith(".json"):
                        data = resp.json()
                        compacted = compact_trajectory_dict(data)
                        with open(tmp, "w", encoding="utf-8") as f:
                            json.dump(compacted, f, ensure_ascii=False)
                    else:
                        tmp.write_bytes(resp.content)
                    tmp.replace(dest)
                    return (rel_path, "downloaded")
                if resp.status_code == 404:
                    not_found_count += 1
                    last_err = "404"
                    break
                last_err = f"HTTP {resp.status_code}"
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                break
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue

    if not_found_count >= len(MIRRORS):
        return (rel_path, "not_found")
    return (rel_path, f"error:{last_err[:120]}")


def resolve_screenshot_rel_path(
    row: dict[str, str],
    step_screenshot_path: str | None,
    step_index: int | None = None,
) -> str | None:
    """Resolve exact remote relative path for a trajectory screenshot.

    Verified against real AgentRewardBench JSONs:
    - Raw `step["screenshot_path"]` looks like:
      `trajectories/screenshots/{benchmark}/{model_name}/{task_id}/screenshot_step_0.png`
      (NO `{exp_name}` subdirectory!).
    """
    if step_screenshot_path:
        p_norm = step_screenshot_path.replace("\\", "/").lstrip("./")
        if p_norm.startswith("trajectories/"):
            p_norm = p_norm[len("trajectories/") :]
        if p_norm.startswith("screenshots/"):
            return p_norm
        fname = p_norm.split("/")[-1]
    elif step_index is not None:
        fname = f"screenshot_step_{step_index}.png"
    else:
        return None
    return f"screenshots/{row['benchmark']}/{row['model_name']}/{row['task_id']}/{fname}"


def _screenshot_candidates_for_step(
    row: dict[str, str],
    step: dict[str, Any],
    step_idx: int,
    layout_mode: str = "direct_no_exp",
) -> str | None:
    """Keep compatibility wrapper accepting optional `layout_mode`."""
    return resolve_screenshot_rel_path(row, step.get("screenshot_path"), step_idx)


def _download_batch(
    rel_paths: list[str],
    dest_root: Path,
    max_workers: int = 12,
    timeout: int = 45,
    compact_json: bool = False,
) -> dict[str, int]:
    counts: dict[str, int] = {"downloaded": 0, "cached": 0, "not_found": 0, "error": 0}
    if not rel_paths:
        return counts

    def worker(rp: str) -> str:
        _, st = download_file(
            rp, dest_root, timeout=timeout, compact_json=compact_json
        )
        return st

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(worker, rp): rp for rp in rel_paths}
        for fut in as_completed(futures):
            st = fut.result()
            if st in ("downloaded", "cached", "not_found"):
                counts[st] += 1
            else:
                counts["error"] += 1
    return counts


def select_stratified_rows(
    rows: list[dict[str, str]],
    per_benchmark: int = 0,
) -> list[dict[str, str]]:
    """Deterministically sample up to `per_benchmark` trajectories per benchmark.

    Round-robins across agents sorted by `(model_name, norm_task_id)` for balanced coverage.
    """
    if per_benchmark <= 0:
        return list(rows)
    by_bench: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by_bench.setdefault(r["benchmark"], []).append(r)

    chosen: list[dict[str, str]] = []
    for bench in sorted(by_bench.keys()):
        by_model: dict[str, list[dict[str, str]]] = {}
        for r in by_bench[bench]:
            by_model.setdefault(r["model_name"], []).append(r)
        for m in by_model:
            by_model[m].sort(key=lambda r: (r["norm_task_id"], r["task_id"]))
        picked: list[dict[str, str]] = []
        idx = 0
        models_sorted = sorted(by_model.keys())
        while len(picked) < per_benchmark:
            added = False
            for m in models_sorted:
                bucket = by_model[m]
                if idx < len(bucket) and len(picked) < per_benchmark:
                    picked.append(bucket[idx])
                    added = True
            if not added:
                break
            idx += 1
        chosen.extend(picked)
    return chosen


def select_stratified_task_rows(
    rows: list[dict[str, str]],
    tasks_per_benchmark: int,
    seed: int = 20261225,
    exclude_task_ids: set[str] | None = None,
) -> list[dict[str, str]]:
    """Deterministically sample `tasks_per_benchmark` unique tasks per benchmark.

    Preserves ALL agent trajectories belonging to every selected task so multi-agent
    Best-of-K groups stay completely intact. Supports `exclude_task_ids` for strictly
    disjoint follow-up cohorts (e.g. `test_v2_fresh` excluding `test_v1`).
    """
    if tasks_per_benchmark <= 0:
        return list(rows)
    excl = exclude_task_ids or set()
    rng = random.Random(seed)
    by_bench_task: dict[str, dict[str, list[dict[str, str]]]] = {}
    for r in rows:
        if r["norm_task_id"] in excl:
            continue
        by_bench_task.setdefault(r["benchmark"], {}).setdefault(r["norm_task_id"], []).append(r)

    chosen: list[dict[str, str]] = []
    for bench in sorted(by_bench_task.keys()):
        task_ids = sorted(by_bench_task[bench].keys())
        rng.shuffle(task_ids)
        picked_tids = sorted(task_ids[:tasks_per_benchmark])
        for tid in picked_tids:
            chosen.extend(sorted(by_bench_task[bench][tid], key=lambda x: (x["model_name"], x["task_id"])))
    return chosen


def _pick_diverse_screenshot_rows(
    rows: list[dict[str, str]],
    data_root: Path,
    max_cases: int,
) -> list[dict[str, str]]:
    if max_cases <= 0:
        return []
    existing = [r for r in rows if (data_root / traj_rel_path(r)).exists()]
    by_bench: dict[str, list[dict[str, str]]] = {}
    for r in existing:
        by_bench.setdefault(r["benchmark"], []).append(r)
    for b in by_bench:
        by_bench[b].sort(key=lambda r: (data_root / traj_rel_path(r)).stat().st_size)

    chosen: list[dict[str, str]] = []
    idx = 0
    while len(chosen) < max_cases:
        added_any = False
        for b in sorted(by_bench.keys()):
            bucket = by_bench[b]
            if idx < len(bucket) and len(chosen) < max_cases:
                chosen.append(bucket[idx])
                added_any = True
        if not added_any:
            break
        idx += 1
    return chosen


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def cleanup_tmp_files(data_root: Path) -> int:
    removed = 0
    for tmp in data_root.rglob("*.tmp"):
        try:
            tmp.unlink()
            removed += 1
        except Exception:
            pass
    return removed


def fetch_agent_reward_bench(
    data_root: Path,
    split: str = "dev",
    judges: list[str] | None = None,
    sample_screenshots: int = 12,
    screenshots_for_non_rejected: bool = False,
    max_workers: int = 12,
    per_benchmark: int = 0,
    tasks_per_benchmark: int = 0,
    seed: int = 20261225,
    exclude_seed: int | None = None,
    compact_json: bool = True,
    max_trajs: int | None = None,
) -> dict[str, Any]:
    """Download metadata, all split judge baselines, stratified trajectories, and keyframe screenshots."""
    data_root.mkdir(parents=True, exist_ok=True)
    cleaned_tmp = cleanup_tmp_files(data_root)
    if cleaned_tmp:
        print(f"      cleaned {cleaned_tmp} stale .tmp file(s)")

    judges = judges if judges is not None else list(DEFAULT_JUDGES)

    print(f"[1/4] Downloading metadata CSVs into {data_root} ...")
    meta_counts = _download_batch(METADATA_FILES, data_root, max_workers=4)
    print(f"      metadata: {meta_counts}")

    annotations = load_annotations(data_root / "data" / "annotations.csv")
    splits = load_splits(data_root / "data" / "splits.csv")
    split_filter = None if split == "all" else split
    all_rows = unique_annotated_trajectories(annotations, splits, split_filter=split_filter)

    # Task-grouped cohort sampling keeps ALL agent trajectories per task intact (for Best-of-K)
    if tasks_per_benchmark > 0:
        excl_ids: set[str] = set()
        if exclude_seed is not None:
            prev_rows = select_stratified_task_rows(all_rows, tasks_per_benchmark=tasks_per_benchmark, seed=exclude_seed)
            excl_ids = {r["norm_task_id"] for r in prev_rows}
            print(f"      excluding {len(excl_ids)} tasks from prior seed={exclude_seed}")
        target_rows = select_stratified_task_rows(
            all_rows, tasks_per_benchmark=tasks_per_benchmark, seed=seed, exclude_task_ids=excl_ids
        )
        overlap = excl_ids & {r["norm_task_id"] for r in target_rows}
        assert len(overlap) == 0, f"Cohort overlap detected: {overlap}"
        judge_target_rows = target_rows
    else:
        target_rows = select_stratified_rows(all_rows, per_benchmark=per_benchmark)
        judge_target_rows = all_rows

    if max_trajs is not None:
        target_rows = target_rows[:max_trajs]

    print(
        f"[2/4] Downloading judge baselines {judges} for {len(judge_target_rows)} '{split}' rows ..."
    )
    judge_counts: dict[str, dict[str, int]] = {}
    for j in judges:
        j_paths = [judgment_rel_path(r, j) for r in judge_target_rows]
        jc = _download_batch(j_paths, data_root, max_workers=max_workers, timeout=30)
        judge_counts[j] = jc
        print(f"      judge={j}: {jc}")

    # Compact any already-downloaded cleaned JSONs first
    existing_compacted = 0
    if compact_json and (data_root / "cleaned").exists():
        for p in (data_root / "cleaned").rglob("*.json"):
            if compact_existing_file(p):
                existing_compacted += 1
        if existing_compacted:
            print(f"      compacted {existing_compacted} existing cleaned trajectory JSON(s)")

    traj_rows = target_rows
    print(
        f"[3/4] Downloading {len(traj_rows)}/{len(all_rows)} '{split}' trajectories "
        f"(tasks_per_benchmark={tasks_per_benchmark}, per_benchmark={per_benchmark}, seed={seed}, compact={compact_json}) ..."
    )
    traj_paths = [traj_rel_path(r) for r in traj_rows]
    traj_counts = _download_batch(
        traj_paths, data_root, max_workers=max_workers, timeout=90, compact_json=compact_json
    )
    print(f"      trajectories: {traj_counts}")

    ss_info: dict[str, Any] = {
        "layout_mode": "direct_no_exp",
        "counts": {},
        "selected_cases": [],
    }
    if (screenshots_for_non_rejected or sample_screenshots > 0) and traj_rows:
        if screenshots_for_non_rejected:
            from .schema import numerize_label

            chosen = []
            for r in traj_rows:
                tp = data_root / traj_rel_path(r)
                if not tp.exists():
                    continue
                t = load_json(tp)
                l1 = audit_trajectory_l1(t)
                human_succ = numerize_label(r.get("trajectory_success"))
                if (not l1["auto_reject_candidate"]) or human_succ == 1:
                    chosen.append(r)
            print(
                f"[4/4] Downloading keyframe screenshots for {len(chosen)} non-rejected / human-success cases ..."
            )
        else:
            print(
                f"[4/4] Downloading keyframe screenshots for {sample_screenshots} showcase cases ..."
            )
            chosen = _pick_diverse_screenshot_rows(traj_rows, data_root, sample_screenshots)

        ss_paths: list[str] = []
        for r in chosen:
            t = load_json(data_root / traj_rel_path(r))
            steps = t.get("steps") or []
            l1 = audit_trajectory_l1(t)
            kf_idxs = l1.get("keyframe_indices") or ([0, len(steps) - 1] if steps else [])
            if steps:
                kf_idxs = list(kf_idxs) + [0, len(steps) - 1]
            kf_idxs = sorted(set(i for i in kf_idxs if 0 <= i < len(steps)))
            for idx in kf_idxs:
                cand = resolve_screenshot_rel_path(r, steps[idx].get("screenshot_path"), idx)
                if cand:
                    ss_paths.append(cand)
            ss_info["selected_cases"].append(
                {
                    "benchmark": r["benchmark"],
                    "model_name": r["model_name"],
                    "task_id": r["task_id"],
                    "n_steps": len(steps),
                    "keyframes": kf_idxs,
                }
            )
        ss_counts = _download_batch(ss_paths, data_root, max_workers=max_workers, timeout=30)
        ss_info["counts"] = ss_counts
        print(f"      screenshots ({len(ss_paths)} keyframes): {ss_counts}")

    manifest = {
        "dataset": REPO_ID,
        "split": split,
        "per_benchmark": per_benchmark,
        "tasks_per_benchmark": tasks_per_benchmark,
        "seed": seed,
        "exclude_seed": exclude_seed,
        "compact_json": compact_json,
        "judges": judges,
        "metadata_counts": meta_counts,
        "metadata_sha256": {
            f: sha256_file(data_root / f)
            for f in METADATA_FILES
            if (data_root / f).exists()
        },
        "n_all_split_trajectories": len(all_rows),
        "n_selected_trajectories": len(traj_rows),
        "trajectory_counts": traj_counts,
        "judge_counts": judge_counts,
        "screenshots": ss_info,
    }
    save_json(data_root / "manifest.json", manifest)
    return manifest
