from animal_guard.confirm import TemporalConfirmer
from animal_guard.deterrent import Deterrent, Output


class Recorder(Output):
    def __init__(self, classes=None):
        super().__init__({"type": "rec", "classes": classes})
        self.events = []

    def start(self, label, conf, snapshot):
        self.events.append(("start", label))

    def stop(self):
        self.events.append(("stop",))


CFG = {"classes": ["bear", "tiger", "elephant"], "duration_s": 10, "max_continuous_s": 30, "cooldown_s": 20,
       "max_per_hour": 3}


def test_start_extend_and_stop():
    rec = Recorder()
    d = Deterrent(CFG, [rec])
    assert d.trigger("bear", 0.9, 100) == "started"
    assert d.trigger("bear", 0.9, 105) == "extended"  # end -> 115
    d.update(114)
    assert d.active
    d.update(115)
    assert not d.active
    assert rec.events == [("start", "bear"), ("stop",)]


def test_max_continuous_cap_then_cooldown():
    d = Deterrent(CFG, [Recorder()])
    d.trigger("tiger", 0.8, 0)
    for t in range(1, 40):
        d.trigger("tiger", 0.8, t)
        d.update(t)
    assert not d.active  # capped at 30 s
    assert d.cooldown_until == 30 + 20
    assert d.trigger("tiger", 0.8, 45) == "cooldown"
    assert d.trigger("tiger", 0.8, 51) == "started"


def test_rate_limit_per_hour():
    d = Deterrent(dict(CFG, max_per_hour=2, cooldown_s=0), [Recorder()])
    t = 0
    for _ in range(2):
        assert d.trigger("bear", 0.9, t) == "started"
        d.update(t + 10)
        t += 20
    assert d.trigger("bear", 0.9, t) == "rate_limited"
    assert d.trigger("bear", 0.9, 3601) == "started"


def test_per_class_outputs():
    general, elephant_only = Recorder(), Recorder(classes=["elephant"])
    d = Deterrent(CFG, [general, elephant_only])
    d.trigger("bear", 0.9, 0)
    d.update(11)
    assert elephant_only.events == []
    d.trigger("elephant", 0.9, 100)
    assert elephant_only.events == [("start", "elephant")]


def test_close_silences_everything():
    rec = Recorder()
    d = Deterrent(CFG, [rec])
    d.trigger("bear", 0.9, 0)
    d.close()
    assert ("stop",) in rec.events and not d.active


def test_one_broken_output_does_not_block_others():
    class Broken(Output):
        def __init__(self):
            super().__init__({"type": "broken"})

        def start(self, *a):
            raise RuntimeError("boom")

    rec = Recorder()
    d = Deterrent(CFG, [Broken(), rec])
    assert d.trigger("bear", 0.9, 0) == "started"
    assert rec.events == [("start", "bear")]


def test_temporal_confirmer():
    c = TemporalConfirmer(min_hits=2, window=4, max_age_s=4)
    assert c.update({"deer"}, 0.0) == set()
    assert c.update(set(), 0.5) == set()
    assert c.update({"deer"}, 1.0) == {"deer"}
    # old hits age out
    assert c.update({"deer"}, 10.0) == set()


def test_gpio_and_audio_outputs_in_dry_run(tmp_path, caplog):
    import logging

    from animal_guard.deterrent import build_outputs

    (tmp_path / "s.wav").write_bytes(b"RIFF")
    outs = build_outputs([{"type": "gpio", "pin": 17, "pattern": "pulse"},
                          {"type": "audio", "files": ["s.wav"]},
                          {"type": "command", "cmd": "echo {label}"}], tmp_path, dry_run=True)
    d = Deterrent(CFG, outs)
    with caplog.at_level(logging.INFO):
        d.trigger("bear", 0.9, 0)
        d.update(5)
        d.update(11)
    text = caplog.text
    assert "BLINK" in text and "play s.wav" in text and "command: echo bear" in text and "OFF" in text
