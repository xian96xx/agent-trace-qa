from pathlib import Path

from PIL import Image

from agent_trace_qa.local_judge import (
    JudgeCache,
    LocalJudgeClient,
    build_judge_prompt,
)


def test_build_judge_prompt_keyframe_bbox(tmp_path: Path):
    img_path = tmp_path / "s0.png"
    Image.new("RGB", (640, 480), color=(240, 240, 240)).save(img_path)

    traj = {
        "goal": "Click submit button",
        "steps": [
            {
                "url": "https://example.test",
                "reasoning": "Submit form",
                "action": "click('10')",
                "bounding_boxes": {"10": {"x": 50, "y": 60, "width": 120, "height": 40}},
                "axtree_pruned": "[10] button 'Submit'",
            }
        ],
    }
    prompt, imgs = build_judge_prompt(
        traj, protocol="keyframe_bbox", screenshot_paths={0: img_path}
    )
    assert "Click submit button" in prompt
    assert "Deterministic L1 Pre-Check" in prompt
    assert len(imgs) == 1
    assert len(imgs[0]) > 50


def test_judge_cache_and_proxy_bypass(tmp_path: Path):
    db = tmp_path / "cache.sqlite"
    cache = JudgeCache(db)
    cache.put(
        cache_key="k1",
        provider="ollama",
        model="m1",
        protocol="text_only",
        prompt_hash="ph",
        raw_response="<success>Yes</success>",
        parsed={"success_bin": 1, "parse_ok": True},
        latency_sec=0.42,
    )
    hit = cache.get("k1")
    assert hit is not None
    assert hit["cache_hit"] is True
    assert hit["parsed"]["success_bin"] == 1

    client = LocalJudgeClient(provider="ollama", cache_path=db)
    assert client.session.trust_env is False
    client_b = LocalJudgeClient(provider="openai_compat", cache_path=db)
    assert client_b.base_url == "http://127.0.0.1:18080/v1"
    assert client_b.session.trust_env is False
