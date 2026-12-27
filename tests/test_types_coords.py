import pytest
from corollary_cu.types import BBox, Action, Point, RiskClass
from corollary_cu.coords import AffineMap, CoordinateSpace


def test_bbox_ops():
    a = BBox(0, 0, 10, 10)
    b = BBox(5, 5, 15, 15)
    assert abs(a.iou(b) - 25 / 175) < 1e-6
    assert a.center == Point(5, 5)
    assert a.union(b) == BBox(0, 0, 15, 15)
    assert a.translate(3, -2) == BBox(3, -2, 13, 8)
    assert a.contains((5, 5)) and not a.contains((11, 5))
    assert BBox(-5, -5, 200, 300).clamp(100, 200) == BBox(0, 0, 100, 200)
    with pytest.raises(ValueError):
        BBox(10, 0, 5, 10)


def test_action_roundtrip_and_hash():
    a = Action("scroll", direction="up", amount=320, risk=RiskClass.REVERSIBLE)
    d = a.to_dict()
    b = Action.from_dict(d)
    assert b.kind == "scroll" and b.direction == "up" and b.amount == 320
    k = Action.from_dict({"kind": "key", "keys": "ctrl+shift+s"})
    assert k.keys == ("ctrl", "shift", "s")
    assert a.canonical_id() != b.with_updates(amount=321).canonical_id()
    with pytest.raises(ValueError):
        Action("launch_nukes")


def test_affine_and_dpr_mapping():
    # 1920x1080 screen captured into 960x540 image, norm1000
    amap = AffineMap(0, 0, 1920, 1080, 960, 540)
    p = amap.model_to_screen(500, 500, "norm1000")
    assert abs(p.x - 960) < 1e-6 and abs(p.y - 540) < 1e-6
    # Retina CSS scale 2x: frame pixels are 2560 wide for 1280 CSS viewport
    cs = CoordinateSpace(0, 0, 2560, 1600, dpr=2.0)
    css = cs.to_viewport_css(1280, 800)
    assert css.x == 640 and css.y == 400
    back = cs.from_viewport_css(css.x, css.y)
    assert back == Point(1280, 800)
