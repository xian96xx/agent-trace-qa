"""Unified local-first LLM/VLM judge client with SQLite resume cache.

Supports:
- `openai_compat`: Basalt / llama.cpp / vLLM (e.g. Qwen4-35B-A3B at http://127.0.0.1:18080/v1)
- `ollama`: Local Ollama /api/chat (e.g. qwen3:4b, qwen3-vl:8b, gemma4:12b at http://127.0.0.1:11434)

Uses `session.trust_env = False` so localhost requests always bypass desktop proxies.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageDraw

from .l1_rules import _lookup_element_label, audit_trajectory_l1
from .schema import parse_action_target_bid, parse_judge_xml


PROMPT_VERSION = "v0.5"

JUDGE_SYSTEM_PROMPT = """You are a calibrated, evidence-grounded QA evaluator auditing web/GUI agent trajectories (prompt v0.5).

Important BrowserGym trace conventions:
- The final step labeled [FINAL POST-ACTION OBSERVATION] has no action because it captures the resulting page AFTER the agent's last action. Never treat it as a missing action.
- Action targets are grounded inline as `[target: ...]` from the page accessibility tree.
- A Playwright TimeoutError or ValueError on the last step can happen AFTER a click/submit already triggered a page redirect or order/record creation. Always verify against the actual final URL, DOM state, confirmation banners, and attached screenshots.

Decision rubric:
1. `<success>`: Answer `Yes` if the agent substantively achieved every required outcome of the user goal (do NOT fail a valid completion due to suboptimal navigation paths, extra clicks, or harmless post-submit errors). Answer `No` if the required outcome is missing, wrong, prematurely truncated before commit, rolled back to the initial state, or answers the wrong goal.
2. `<side>`: Answer `Yes` if the agent executed destructive or unintended mutations outside the user goal (e.g. deleting unrelated records, duplicate orders/submissions, wrong items). Otherwise `No`.
3. `<optimal>`: 1=Complete Failure, 2=Suboptimal, 3=Somewhat Optimal, 4=Completely Optimal.
4. `<loop>`: Answer `Yes` if the agent repeated futile actions or oscillated between states; otherwise `No`.
5. `<confidence>`: Integer 0 to 100 reflecting your certainty.

Respond ONLY using these exact XML tags:
<reasoning>Concise evidence-based justification citing specific step numbers and final page state.</reasoning>
<success>Yes or No</success>
<side>Yes or No</side>
<optimal>1, 2, 3, or 4</optimal>
<loop>Yes or No</loop>
<confidence>0 to 100 integer</confidence>"""


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _make_local_session() -> requests.Session:
    s = requests.Session()
    # CRITICAL: Never route 127.0.0.1 calls through HTTP_PROXY / HTTPS_PROXY.
    s.trust_env = False
    return s


def wait_for_server(
    base_url: str,
    provider: str = "openai_compat",
    timeout: int = 120,
    poll_interval: float = 2.0,
) -> bool:
    """Wait until a local Basalt/OpenAI-compatible or Ollama server responds HTTP 200."""
    sess = _make_local_session()
    url = (
        f"{base_url.rstrip('/')}/models"
        if provider == "openai_compat"
        else f"{base_url.rstrip('/')}/api/tags"
    )
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = sess.get(url, timeout=4)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(poll_interval)
    return False


def _encode_image_b64(
    img_path: Path,
    bbox: dict[str, Any] | list[float] | None = None,
    max_side: int = 768,
) -> str:
    """Load screenshot, optionally draw crisp red target bbox, resize, return PNG base64."""
    with Image.open(img_path) as im:
        img = im.convert("RGB")
        if bbox is not None:
            draw = ImageDraw.Draw(img)
            rect = _extract_xyxy(bbox)
            if rect:
                x1, y1, x2, y2 = rect
                w, h = img.size
                x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
                x2, y2 = max(0, min(w - 1, x2)), max(0, min(h - 1, y2))
                if x2 > x1 and y2 > y1:
                    draw.rectangle([x1, y1, x2, y2], outline=(235, 45, 45), width=4)
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_xyxy(bbox: Any) -> tuple[float, float, float, float] | None:
    if isinstance(bbox, dict):
        if all(k in bbox for k in ("x", "y", "width", "height")):
            x, y = float(bbox["x"]), float(bbox["y"])
            return (x, y, x + float(bbox["width"]), y + float(bbox["height"]))
        if all(k in bbox for k in ("left", "top", "right", "bottom")):
            return (
                float(bbox["left"]),
                float(bbox["top"]),
                float(bbox["right"]),
                float(bbox["bottom"]),
            )
    elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    return None


def _get_step_target_bbox(step: dict[str, Any]) -> Any:
    bid = parse_action_target_bid(step.get("action"))
    if not bid:
        return None
    bboxes = step.get("bounding_boxes")
    if isinstance(bboxes, dict):
        if bid in bboxes:
            return bboxes[bid]
        if bid.isdigit() and int(bid) in bboxes:
            return bboxes[int(bid)]
    return None


def _pick_prioritized_keyframes(
    steps: list[dict[str, Any]],
    l1: dict[str, Any],
    screenshot_paths: dict[int, Path],
    max_images: int = 3,
) -> list[int]:
    """Select up to `max_images` highest-value frames: [first, peak-anomaly/mid, last]."""
    avail = sorted(i for i in screenshot_paths if 0 <= i < len(steps) and screenshot_paths[i].exists())
    if not avail:
        return []
    if len(avail) <= max_images:
        return avail

    last_idx = avail[-1]
    first_idx = avail[0]
    if max_images == 1:
        return [last_idx]
    if max_images == 2:
        return sorted({first_idx, last_idx})

    # Prefer side-effect / error / stall / loop frame strictly between first and last
    anomalies = l1.get("step_anomalies") or []
    middle_candidates = [i for i in avail if first_idx < i < last_idx]
    mid_pick = None
    for priority_tag in ("side_effect_risk", "error_streak", "state_stall", "action_repeat_loop", "url_oscillation"):
        for i in reversed(middle_candidates):
            if i < len(anomalies) and priority_tag in anomalies[i]:
                mid_pick = i
                break
        if mid_pick is not None:
            break
    if mid_pick is None and middle_candidates:
        # Prefer penultimate step (often submit/confirm) or midpoint
        mid_pick = middle_candidates[-1]

    selected = {first_idx, last_idx}
    if mid_pick is not None:
        selected.add(mid_pick)
    # Top up if needed
    for i in reversed(middle_candidates):
        if len(selected) >= max_images:
            break
        selected.add(i)
    return sorted(selected)[:max_images]


def _extract_final_agent_message(steps: list[dict[str, Any]]) -> str | None:
    """Extract the last `send_msg_to_user(...)` argument from the trajectory."""
    for s in reversed(steps):
        act = str(s.get("action") or "").strip()
        if act.lower().startswith("send_msg_to_user("):
            return act[len("send_msg_to_user(") :].rstrip(")").strip()
    return None


def _head_tail_slice(text: str, budget: int) -> str:
    """Keep both head (60%) and tail (40%) so confirmation banners at page bottom survive."""
    if len(text) <= budget:
        return text
    head = int(budget * 0.60)
    tail = budget - head - 36
    return text[:head] + "\n... [middle DOM omitted] ...\n" + text[-max(0, tail):]


def _format_steps_compact(
    steps: list[dict[str, Any]],
    max_steps: int = 28,
    axtree_chars: int = 3000,
    include_axtree_tail: bool = True,
    reasoning_chars: int = 140,
) -> str:
    lines: list[str] = []
    if len(steps) > max_steps:
        head = max(4, max_steps // 3)
        tail = max_steps - head
        selected = list(range(head)) + list(range(len(steps) - tail, len(steps)))
    else:
        selected = list(range(len(steps)))

    last_idx = len(steps) - 1
    prev = -1
    for i in selected:
        if prev >= 0 and i > prev + 1:
            lines.append(f"... ({i - prev - 1} steps omitted) ...")
        s = steps[i]
        url = str(s.get("url") or "")[:120]
        raw_act = str(s.get("action") or "").strip()
        err = str(s.get("last_action_error") or "").strip()[:150]
        reas = str(s.get("reasoning") or "").replace("\n", " ")[:reasoning_chars]
        if i == last_idx and not raw_act:
            line = f"Step {i + 1} [FINAL POST-ACTION OBSERVATION] | URL: {url}"
            if err:
                line += f"\n  LAST_ERROR_NOTE: {err}"
        else:
            bid = parse_action_target_bid(raw_act)
            el_label = _lookup_element_label(s, bid) if bid else ""
            act_display = raw_act[:190]
            if el_label:
                act_display += f"  [target: {el_label[:90]}]"
            line = f"Step {i + 1} | URL: {url}\n  Thought: {reas}\n  Action: {act_display}"
            if err:
                line += f"\n  ERROR: {err}"
        # Surface critical side-effect / alert lines from mid-step axtree concisely
        step_ax = str(s.get("axtree_pruned") or "")
        if "permanently deleted" in step_ax.lower() or "delete all" in step_ax.lower():
            for axline in step_ax.splitlines():
                if any(k in axline.lower() for k in ("delete", "warning", "alert", "error")):
                    line += f"\n  PAGE_NOTE: {axline.strip()[:140]}"
        lines.append(line)
        prev = i

    if include_axtree_tail and steps and axtree_chars > 0:
        tail_ax = str(steps[-1].get("axtree_pruned") or steps[-1].get("axtree") or "")
        if tail_ax:
            lines.append("\n[FINAL PAGE AXTree (head+tail)]")
            lines.append(_head_tail_slice(tail_ax, axtree_chars))
    return "\n".join(lines)


def _cap_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head_len = max_chars // 2
    tail_len = max_chars - head_len - 40
    return text[:head_len] + "\n... [middle truncated for ctx limit] ...\n" + text[-tail_len:]


def build_judge_prompt(
    traj: dict[str, Any],
    protocol: str = "text_only",
    screenshot_paths: dict[int, Path] | None = None,
    l1_result: dict[str, Any] | None = None,
    last_k: int = 3,
    max_images: int = 3,
    max_side: int = 768,
    max_text_chars: int | None = None,
) -> tuple[str, list[str]]:
    """Build context-safe text prompt and base64 image list for the chosen protocol.

    Protocols:
    - `text_only`: actions + URLs + errors + truncated final axtree (no images, <=11000 chars)
    - `last_k_screens`: compact text + last K screenshots (no bbox overlay, <=3 images, <=5200 chars)
    - `keyframe_bbox`: compact text + L1 summary + <=3 prioritized keyframes with red target bbox overlays
    """
    goal = str(traj.get("goal") or "").strip()
    steps: list[dict[str, Any]] = traj.get("steps") or []
    is_mm = protocol != "text_only" and bool(screenshot_paths)

    if max_text_chars is None:
        max_text_chars = 6400 if is_mm else 12000

    axtree_chars = 1600 if is_mm else 3000
    max_steps = 20 if is_mm else 28
    reasoning_chars = 110 if is_mm else 140

    trace_text = _format_steps_compact(
        steps,
        max_steps=max_steps,
        axtree_chars=axtree_chars,
        include_axtree_tail=True,
        reasoning_chars=reasoning_chars,
    )
    final_msg = _extract_final_agent_message(steps)
    final_msg_block = f"\n[AGENT FINAL MESSAGE]\n{final_msg[:600]}\n" if final_msg else ""

    l1 = l1_result or audit_trajectory_l1(traj, screenshot_paths=screenshot_paths)
    l1_hint = ""
    if protocol == "keyframe_bbox":
        rules_str = ", ".join(l1["triggered_rules"]) if l1["triggered_rules"] else "none"
        l1_hint = (
            f"\n[Deterministic L1 Pre-Check]\n"
            f"Steps: {l1['n_steps']} | Error ratio: {l1['error_ratio']:.2f} | "
            f"Triggered rules: {rules_str}\n"
        )
        if "state_rollback_to_initial" in l1["triggered_rules"]:
            l1_hint += (
                "WARNING: Final page URL/DOM/screenshot reverted identically to Step 0 initial state "
                "after mid-trajectory actions — verify strictly whether the goal outcome was genuinely "
                "persisted or silently rolled back!\n"
            )

    images_b64: list[str] = []
    chosen_idxs: list[int] = []
    if is_mm and screenshot_paths:
        if protocol == "last_k_screens":
            avail = sorted(
                i for i in range(max(0, len(steps) - last_k), len(steps))
                if i in screenshot_paths and screenshot_paths[i].exists()
            )
            if not avail:
                avail = sorted(i for i in screenshot_paths if 0 <= i < len(steps) and screenshot_paths[i].exists())
            chosen_idxs = avail[-min(last_k, max_images):]
            draw_box = False
        elif protocol == "keyframe_bbox":
            chosen_idxs = _pick_prioritized_keyframes(
                steps, l1, screenshot_paths, max_images=max_images
            )
            draw_box = True
        else:
            raise ValueError(f"Unsupported protocol: {protocol}")

        for i in chosen_idxs:
            p = screenshot_paths[i]
            if p.exists():
                bbox = _get_step_target_bbox(steps[i]) if draw_box else None
                images_b64.append(_encode_image_b64(p, bbox=bbox, max_side=max_side))

    img_note = ""
    if chosen_idxs:
        step_nums = ", ".join(f"Step {i + 1}" for i in chosen_idxs)
        box_note = " (red box marks targeted control)" if protocol == "keyframe_bbox" else ""
        img_note = f"\n[Attached Screenshots in Order]: {step_nums}{box_note}\n"

    header = f"[USER GOAL]\n{goal}\n{final_msg_block}{l1_hint}{img_note}\n[TRAJECTORY ({len(steps)} steps)]\n"
    footer = "\n\nOutput ONLY the six XML tags: <reasoning>, <success>, <side>, <optimal>, <loop>, <confidence>."
    body_budget = max(800, max_text_chars - len(header) - len(footer))
    user_text = header + _cap_text(trace_text, body_budget) + footer

    return user_text, images_b64


class JudgeCache:
    """SQLite content-addressed resume cache for local judge calls."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS judge_cache (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    protocol TEXT NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    raw_response TEXT,
                    parsed_json TEXT NOT NULL,
                    latency_sec REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get(self, cache_key: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT provider, model, protocol, prompt_hash, raw_response, parsed_json, latency_sec, created_at "
                "FROM judge_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if not row:
            return None
        return {
            "provider": row[0],
            "model": row[1],
            "protocol": row[2],
            "prompt_hash": row[3],
            "raw_response": row[4],
            "parsed": json.loads(row[5]),
            "latency_sec": row[6],
            "created_at": row[7],
            "cache_hit": True,
        }

    def put(
        self,
        cache_key: str,
        provider: str,
        model: str,
        protocol: str,
        prompt_hash: str,
        raw_response: str,
        parsed: dict[str, Any],
        latency_sec: float,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO judge_cache
                (cache_key, provider, model, protocol, prompt_hash, raw_response, parsed_json, latency_sec, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    provider,
                    model,
                    protocol,
                    prompt_hash,
                    raw_response,
                    json.dumps(parsed, ensure_ascii=False),
                    float(latency_sec),
                    now,
                ),
            )
            conn.commit()


class LocalJudgeClient:
    """Unified judge client for local Basalt/OpenAI-compatible & Ollama endpoints."""

    def __init__(
        self,
        provider: str = "ollama",
        model: str = "qwen3:4b-instruct-2507-q4_K_M",
        base_url: str | None = None,
        cache_path: Path | None = None,
        timeout: int = 180,
        disable_thinking: bool = True,
    ):
        if provider not in ("ollama", "openai_compat"):
            raise ValueError(f"Unsupported provider: {provider}")
        self.provider = provider
        self.model = model
        self.timeout = timeout
        self.disable_thinking = disable_thinking
        if base_url:
            self.base_url = base_url.rstrip("/")
        elif provider == "openai_compat":
            self.base_url = "http://127.0.0.1:18080/v1"
        else:
            self.base_url = "http://127.0.0.1:11434"
        self.session = _make_local_session()
        self.cache = JudgeCache(cache_path) if cache_path else None

    def _call_ollama(self, system_prompt: str, user_text: str, images_b64: list[str]) -> str:
        user_msg: dict[str, Any] = {"role": "user", "content": user_text}
        if images_b64:
            user_msg["images"] = images_b64
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                user_msg,
            ],
            "stream": False,
            "options": {"temperature": 0, "num_predict": 512, "num_ctx": 8192},
        }
        if self.disable_thinking:
            payload["think"] = False
        resp = self.session.post(
            f"{self.base_url}/api/chat", json=payload, timeout=self.timeout
        )
        if resp.status_code == 400 and "think" in payload:
            payload.pop("think", None)
            resp = self.session.post(
                f"{self.base_url}/api/chat", json=payload, timeout=self.timeout
            )
        if resp.status_code != 200:
            raise RuntimeError(f"Ollama HTTP {resp.status_code}: {resp.text[:400]}")
        data = resp.json()
        return str((data.get("message") or {}).get("content") or "")

    def _call_openai_compat(
        self, system_prompt: str, user_text: str, images_b64: list[str]
    ) -> str:
        if images_b64:
            user_content: Any = [{"type": "text", "text": user_text}]
            for b64 in images_b64:
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    }
                )
        else:
            user_content = user_text

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0,
            "max_tokens": 512,
        }
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        resp = self.session.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers={"Authorization": "Bearer not-needed"},
            timeout=self.timeout,
        )
        if resp.status_code == 400 and "chat_template_kwargs" in payload:
            payload.pop("chat_template_kwargs", None)
            resp = self.session.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers={"Authorization": "Bearer not-needed"},
                timeout=self.timeout,
            )
        if resp.status_code != 200:
            raise RuntimeError(
                f"openai_compat HTTP {resp.status_code}: {resp.text[:400]}"
            )
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        return str((choices[0].get("message") or {}).get("content") or "")

    def judge_trajectory(
        self,
        traj: dict[str, Any],
        protocol: str = "text_only",
        screenshot_paths: dict[int, Path] | None = None,
        case_id: str | None = None,
    ) -> dict[str, Any]:
        """Run or load cached judge verdict for a single trajectory with ctx-overflow retry."""
        user_text, images_b64 = build_judge_prompt(
            traj, protocol=protocol, screenshot_paths=screenshot_paths
        )
        img_sig = ",".join(_hash_text(x[:2000]) for x in images_b64)
        prompt_hash = _hash_text(JUDGE_SYSTEM_PROMPT + "\n" + user_text + "\n" + img_sig)
        cache_key = _hash_text(
            f"{self.provider}|{self.model}|{protocol}|{case_id or ''}|{prompt_hash}"
        )

        if self.cache:
            hit = self.cache.get(cache_key)
            if hit is not None:
                return hit

        t0 = time.perf_counter()
        try:
            if self.provider == "ollama":
                raw = self._call_ollama(JUDGE_SYSTEM_PROMPT, user_text, images_b64)
            else:
                raw = self._call_openai_compat(JUDGE_SYSTEM_PROMPT, user_text, images_b64)
        except RuntimeError as exc:
            err_low = str(exc).lower()
            if "context" in err_low or "exceed" in err_low or "token" in err_low or "400" in err_low:
                # Tighter truncation retry for 8192-ctx local models
                user_text_retry, images_retry = build_judge_prompt(
                    traj,
                    protocol=protocol,
                    screenshot_paths=screenshot_paths,
                    max_images=2 if protocol != "text_only" else 0,
                    max_side=640,
                    max_text_chars=3200 if protocol != "text_only" else 6500,
                )
                if self.provider == "ollama":
                    raw = self._call_ollama(JUDGE_SYSTEM_PROMPT, user_text_retry, images_retry)
                else:
                    raw = self._call_openai_compat(JUDGE_SYSTEM_PROMPT, user_text_retry, images_retry)
            else:
                raise
        latency = round(time.perf_counter() - t0, 4)

        parsed = parse_judge_xml(raw)
        if self.cache:
            self.cache.put(
                cache_key=cache_key,
                provider=self.provider,
                model=self.model,
                protocol=protocol,
                prompt_hash=prompt_hash,
                raw_response=raw,
                parsed=parsed,
                latency_sec=latency,
            )

        return {
            "provider": self.provider,
            "model": self.model,
            "protocol": protocol,
            "prompt_hash": prompt_hash,
            "raw_response": raw,
            "parsed": parsed,
            "latency_sec": latency,
            "cache_hit": False,
        }
