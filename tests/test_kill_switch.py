"""Unit tests for the double-Esc kill switch."""

from src.execution.kill_switch import DoubleEscDetector, KillSwitch


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_single_esc_does_not_trigger():
    clock = FakeClock()
    det = DoubleEscDetector(window_s=0.6, clock=clock)
    assert det.register_esc() is False
    assert det.triggered is False


def test_double_esc_within_window_triggers():
    clock = FakeClock()
    det = DoubleEscDetector(window_s=0.6, clock=clock)
    assert det.register_esc() is False
    clock.advance(0.25)
    assert det.register_esc() is True
    assert det.triggered is True


def test_double_esc_outside_window_does_not_trigger():
    clock = FakeClock()
    det = DoubleEscDetector(window_s=0.6, clock=clock)
    assert det.register_esc() is False
    clock.advance(0.9)
    assert det.register_esc() is False
    assert det.triggered is False


def test_kill_switch_runs_callbacks_once():
    called = []
    ks = KillSwitch(window_s=0.6, hard_exit=False, on_kill=lambda: called.append(1))
    ks.trip()
    ks.trip()
    assert ks.stopped.is_set() is True
    assert called == [1]
