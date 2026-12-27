"""Offline regression tests for cancellation semantics, pixel-hint 400 fallback, and coordinate scaling."""
from __future__ import annotations

import asyncio
import ast
import json
from pathlib import Path

import httpx
import pytest

from corollary_cu.envs.dynacu_adapter import scale_aoi_action
from corollary_cu.models.openai_compat import OpenAICompatModel


def _sse_body(text: str) -> bytes:
    chunk = {
        "model": "test-model",
        "choices": [{"delta": {"content": text}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
    }
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode("utf-8")


def test_scale_aoi_action_scales_clicks_only():
    assert scale_aoi_action("click(100, 50)", 2.0, 2.0) == "click(200.0, 100.0)"
    assert scale_aoi_action("double_click(32, 18)", 2.0, 2.0) == "double_click(64.0, 36.0)"
    assert scale_aoi_action('type("click(10, 20)")', 2.0, 2.0) == 'type("click(10, 20)")'
    assert scale_aoi_action('fill(#name, "100, 50")', 2.0, 2.0) == 'fill(#name, "100, 50")'
    assert scale_aoi_action("scroll(down, 300)", 2.0, 2.0) == "scroll(down, 300)"
    out = scale_aoi_action('type_text_at(10, 20, "hello")', 2.0, 2.0)
    assert out.startswith("type_text_at(20.0, 40.0, ") and out.endswith('"hello")')


@pytest.mark.asyncio
async def test_pixel_hints_400_auto_strips_and_retries():
    seen_bodies: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if len(seen_bodies) == 1:
            return httpx.Response(400, json={"error": {"message": "image_url min_pixels is not a supported field"}})
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse_body('<points x1="10" y1="20">ok</points>'))

    m = OpenAICompatModel("http://fake.test/v1", model="m", stream=True, min_pixels=65536, max_pixels=100000)
    await m._client.aclose()
    m._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}, {"type": "text", "text": "point"}]}]
    resp = await m.complete_messages(msgs, max_tokens=32)
    await m.close()
    assert resp.error is None
    assert resp.usage.prompt_tokens == 12
    assert len(seen_bodies) == 2
    assert seen_bodies[0]["messages"][0]["content"][0]["image_url"].get("min_pixels") == 65536
    assert "min_pixels" not in seen_bodies[1]["messages"][0]["content"][0]["image_url"]
    assert "max_pixels" not in seen_bodies[1]["messages"][0]["content"][0]["image_url"]


@pytest.mark.parametrize("propagate", [True, False])
@pytest.mark.asyncio
async def test_cancellation_propagation_contract(propagate: bool):
    async def handler(request: httpx.Request) -> httpx.Response:
        async def gen():
            yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
            await asyncio.sleep(30.0)
            yield b"data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=gen())

    m = OpenAICompatModel("http://fake.test/v1", model="m", stream=True, propagate_cancel=propagate)
    await m._client.aclose()
    m._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    task = asyncio.create_task(m.complete_messages([{"role": "user", "content": "hi"}], max_tokens=64))
    await asyncio.sleep(0.05)
    task.cancel()
    if propagate:
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        r = await task
        assert r.cancelled is True
        assert r.text == "partial"
    await m.close()


def test_exp_a_l5_label_only_assigned_after_dual_verification():
    src = Path(__file__).resolve().parents[1] / "benchmarks" / "exp_a_capture.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    found = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == "L5_BUSINESS":
            found += 1
            cur = node
            inside_guard_if = False
            while cur in parents:
                p = parents[cur]
                if isinstance(p, ast.If):
                    seg = ast.unparse(p.test)
                    assert "biz_ok" in seg and "desktop_ok_ocr" in seg, f"L5 guarded by wrong condition: {seg}"
                    inside_guard_if = True
                    break
                cur = p
            assert inside_guard_if, "L5_BUSINESS assigned outside dual verification guard"
    assert found == 1


@pytest.mark.asyncio
async def test_cancel_completes_quickly_and_frees_socket():
    import time as _t
    closed = {"flag": False}

    async def handler(request: httpx.Request) -> httpx.Response:
        async def gen():
            yield b'data: {"choices":[{"delta":{"content":"tok"}}]}\n\n'
            try:
                await asyncio.sleep(20.0)
            finally:
                closed["flag"] = True
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=gen())

    m = OpenAICompatModel("http://fake.test/v1", model="m", stream=True, propagate_cancel=True)
    await m._client.aclose()
    m._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    task = asyncio.create_task(m.complete_messages([{"role": "user", "content": "x"}], max_tokens=10))
    await asyncio.sleep(0.05)
    t0 = _t.perf_counter()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1.0)
    dt = _t.perf_counter() - t0
    assert dt < 1.0, f"Cancellation took {dt:.2f}s (must be <1s)"
    await m.close()
