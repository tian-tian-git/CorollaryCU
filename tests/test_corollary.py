import numpy as np
from corollary_cu.perception.corollary import CorollaryEngine, MotorEvent
from corollary_cu.config import PerceptionConfig
from corollary_cu.types import Frame, BBox, now_ms


def textured(t, seq, shift_y=0):
    rng = np.random.default_rng(1234 + t)  # deterministic pattern offset via roll
    base = np.zeros((360, 640), dtype=np.uint8)
    base[:] = 40
    for y in range(0, 340, 40):
        for x in range(0, 640, 50):
            if (x // 50 + y // 40) % 3 != 0:
                base[y:y + 18, x:x + 22] = 210
    shifted = np.roll(base, shift_y, axis=0)
    rgb = np.repeat(shifted[:, :, None], 3, axis=2)
    return Frame(rgb, now_ms() + seq * 16.7, seq)


def test_self_scroll_reafference_suppressed_only_with_motor_command():
    # Engine A gets explicit corollary discharge (motor scroll command)
    cfg = PerceptionConfig(orienting_reflex_enabled=False)
    eng_cd = CorollaryEngine(cfg)
    eng_raw = CorollaryEngine(cfg)
    t_base = now_ms()
    f0 = textured(0, 1, 0); f0.timestamp_ms = t_base
    eng_cd.process(f0)
    eng_raw.process(f0)
    # Scroll content UP 25px
    f1 = textured(1, 2, -25); f1.timestamp_ms = t_base + 33.0
    eng_cd.post_motor(MotorEvent("scroll", t_base + 5.0, 500.0, expected_dy=-25.0, magnitude=25.0))
    sig_cd = eng_cd.process(f1)
    sig_raw = eng_raw.process(f1)
    assert sig_cd.applied_translation is True
    # Aligned exafference residual is dramatically smaller than unaligned raw change
    assert sig_cd.exafference_frac < max(0.002, sig_raw.exafference_frac * 0.35), (sig_cd.exafference_frac, sig_raw.exafference_frac, sig_cd.reafferent_frac)


def test_external_shift_without_motor_is_not_cancelled():
    cfg = PerceptionConfig(orienting_reflex_enabled=False)
    eng = CorollaryEngine(cfg)
    eng.process(textured(0, 1, 0))
    # Camera/window jumps externally without our motor command
    sig = eng.process(textured(1, 2, -40))
    assert sig.applied_translation is False
    assert sig.raw_change_frac > 0.05


def test_modal_popup_during_background_activity_triggers_orienting():
    cfg = PerceptionConfig(orienting_reflex_enabled=True)
    eng = CorollaryEngine(cfg)
    eng.process(textured(0, 1, 0))
    f2 = textured(2, 2, 0)
    # Overlay crisp high-contrast modal rectangle center
    f2.rgb[120:280, 200:440] = 255
    f2.rgb[135:165, 230:410] = 25
    sig2 = eng.process(f2)
    assert sig2.modal_suspect is True
    assert sig2.orienting_reflex is True
    assert sig2.epoch >= 1


def test_global_brightness_adaptation():
    cfg = PerceptionConfig(orienting_reflex_enabled=False)
    eng = CorollaryEngine(cfg)
    f0 = textured(0, 1, 0)
    eng.process(f0)
    f1 = textured(2, 2, 0)
    f1.rgb = np.clip(f1.rgb.astype(int) - 35, 0, 255).astype(np.uint8)
    sig = eng.process(f1)
    assert sig.exafference_frac < 0.01


def test_motor_ttl_follows_sensor_timestamp_not_wall_clock():
    from corollary_cu.perception.corollary import MotorEvent
    eng = CorollaryEngine(PerceptionConfig())
    base = now_ms() * 0  # use explicit small timestamp domain
    eng.process(textured(0, 1, 0))
    # Force frame timestamps into clean domain starting at 10000ms
    eng._prev_small = None
    eng.last_external_change_ms = 0
    f_a = textured(0, 1, 0); f_a.timestamp_ms = 10000.0
    eng.process(f_a)
    eng.post_motor(MotorEvent("scroll", issued_ms=10000.0, ttl_ms=500.0, expected_dy=-100.0, magnitude=150.0))
    # Process instantly in wall time but frame ts advances 100ms -> motor active
    f_b = textured(1, 2, -20); f_b.timestamp_ms = 10100.0
    s_b = eng.process(f_b)
    assert s_b.applied_translation is True
    # Frame ts advances 700ms (> TTL 500ms) instantly in wall clock -> motor must expire
    f_c = textured(2, 3, -20); f_c.timestamp_ms = 10800.0
    s_c = eng.process(f_c)
    assert s_c.applied_translation is False
