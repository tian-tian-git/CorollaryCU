"""Regression test for VLMObserverRouter missing asyncio import and timeout handling."""
import asyncio
import pytest
from corollary_cu.cognition.router import VLMObserverRouter
from corollary_cu.models.base import ModelResponse


class _StubModel:
    def __init__(self, text: str = '{"b":"B2","c":0.85}', hang: bool = False):
        self.text = text
        self.hang = hang

    async def complete_messages(self, messages, max_tokens=64, temperature=0.0):
        if self.hang:
            await asyncio.sleep(5.0)
        return ModelResponse(text=self.text, model="stub")


@pytest.mark.asyncio
async def test_vlm_observer_router_parses_and_handles_timeout():
    r1 = await VLMObserverRouter(_StubModel()).choose("popup shown", [("B1", "accept"), ("B2", "dismiss")])
    assert r1.branch_id == "B2" and r1.method == "vlm_observer"

    r2 = await VLMObserverRouter(_StubModel(hang=True)).choose("popup shown", [("B1", "accept")], timeout_s=0.05)
    assert r2.branch_id == "NONE" and r2.error == "timeout"
