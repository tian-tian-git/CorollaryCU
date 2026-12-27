from __future__ import annotations

from typing import Any, Optional

from ..types import Action, Frame
from ..motor.driver import ActionDriver, DriverReceipt
from .corolla_world import CorollaWorld


class SimWorldDriver(ActionDriver):
    """Action driver for CorollaWorld; advances virtual time by dispatch duration if specified."""

    name = "corolla_sim"
    capabilities = {"click": True, "type": True, "key": True, "scroll": True}

    def __init__(self, world: CorollaWorld):
        self.world = world
        self.actions_dispatched = 0

    async def execute(self, action: Action, frame: Optional[Frame] = None) -> DriverReceipt:
        if action.kind == "wait":
            ms = action.duration_ms or action.amount or 200.0
            if self.world.clock_mode == "virtual":
                async with self.world.lock:
                    self.world.advance_vt(ms)
            else:
                import asyncio
                await asyncio.sleep(min(10.0, max(0.0, ms / 1000.0)))
            self.actions_dispatched += 1
            return DriverReceipt(True, True, effect_observed=False, info={"wait_ms": ms}, duration_ms=ms)
        async with self.world.lock:
            self.actions_dispatched += 1
            rec = self.world.apply_action(action)
            return DriverReceipt(True, True, effect_observed=rec.get("effect") not in ("no_match",), info={"world_receipt": rec}, duration_ms=1.0)
