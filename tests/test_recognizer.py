import numpy as np

from asl_translator.config import RecognizerConfig
from asl_translator.landmarks import HandObservation
from asl_translator.recognizer import SignRecognizer
from tests.synthetic import clip, observation

FPS = 30.0


def _feed(rec, observations, t0=0.0):
    """Posle snimky rozpoznavacu a vrati zoznam potvrdenych znakov a posledny cas."""
    committed, t = [], t0
    for obs in observations:
        state = rec.update(obs, t)
        if state.committed:
            committed.append(state.committed)
        t += 1 / FPS
    return committed, t


def _hold(shape, seconds, rng):
    """Rovnaky tvar ruky drzany dany pocet sekund (pri 30 snimkach za sekundu)."""
    return [observation(shape, rng, noise=0.01) for _ in range(int(seconds * FPS))]


def test_static_letter_committed_after_hold(static_clf):
    """Pismeno sa zapise az po podrzani hold_seconds."""
    rec = SignRecognizer(static_clf, None, RecognizerConfig(hold_seconds=0.5, repeat_extra_seconds=0.5))
    rng = np.random.default_rng(0)
    out, _ = _feed(rec, _hold("L", 0.4, rng))
    assert out == []  # este nie dost dlho
    out, _ = _feed(rec, _hold("L", 0.3, rng), t0=0.4)
    assert out == ["L"]


def test_holding_longer_repeats_letter_and_hand_drop_resets(static_clf):
    """Dlhsie podrzanie zdvoji pismeno; stiahnutie ruky stav vynuluje."""
    rec = SignRecognizer(static_clf, None, RecognizerConfig(hold_seconds=0.5, repeat_extra_seconds=0.5))
    rng = np.random.default_rng(1)
    out, t = _feed(rec, _hold("A", 1.7, rng))
    assert out == ["A", "A"]  # 0.5 s + 1.0 s
    assert rec.update(None, t).hand_present is False
    out, _ = _feed(rec, _hold("A", 0.6, rng) + _hold("V", 0.7, rng), t0=t + 0.1)
    assert out == ["A", "V"]


def test_short_interruption_does_not_reset_hold(static_clf):
    """Kratke zachvenie ruky (0,1 s pohybu) pocas drzania znaku odpocet nevynuluje."""
    rec = SignRecognizer(static_clf, None, RecognizerConfig(hold_seconds=1.0))
    rng = np.random.default_rng(4)
    still = _hold("V", 0.6, rng)
    shaky = [observation("V", center=(0.5 + 0.03 * i, 0.6)) for i in range(1, 4)]
    out, t = _feed(rec, still + shaky)
    assert out == []
    out, _ = _feed(rec, _hold("V", 0.5, rng), t0=t)
    assert out == ["V"]  # bez tolerancie by bolo treba drzat znova celu sekundu


def test_long_hold_reports_remaining_time(static_clf):
    """Stav rozpoznavania ukazuje, kolko sekund este treba znak drzat."""
    rec = SignRecognizer(static_clf, None, RecognizerConfig(hold_seconds=2.5))
    rng = np.random.default_rng(5)
    state = None
    for i, obs in enumerate(_hold("L", 1.0, rng)):
        state = rec.update(obs, i / FPS)
    assert state.committed is None and 1.4 < state.hold_remaining < 1.7


def test_moving_hand_does_not_commit_static(static_clf):
    """Pocas pohybu ruky sa staticke pismeno nezapise."""
    rec = SignRecognizer(static_clf, None, RecognizerConfig(hold_seconds=0.3))
    obs = [observation("B", center=(0.3 + 0.02 * i, 0.5)) for i in range(40)]
    out, _ = _feed(rec, obs)
    assert out == []


def test_dynamic_sign_detected_at_end_of_motion(static_clf, dynamic_clf):
    """Pohybovy znak J alebo Z sa rozpozna, ked sa pohyb skonci."""
    cfg = RecognizerConfig(hold_seconds=0.5)
    rec = SignRecognizer(static_clf, dynamic_clf, cfg)
    rng = np.random.default_rng(3)
    for kind in ("J", "Z"):
        rec.reset()
        pts, hands = clip(kind, rng, frames=34)
        frames = [HandObservation(points=p, image_points=p[:, :2], handedness=h) for p, h in zip(pts, hands)]
        # po pohybe ruka chvilu stoji v koncovej polohe
        frames += [frames[-1]] * 6
        out, _ = _feed(rec, frames)
        assert out[:1] == [kind], (kind, out)
