import numpy as np
import pytest

from asl_translator.features import (
    DYNAMIC_FEATURE_DIM, STATIC_FEATURE_DIM, augment_batch, frame_motion, resample_sequence,
    sequence_features, static_features, static_features_batch,
)
from tests.synthetic import hand_points


def test_static_features_shape_and_wrist_origin():
    """Priznak ma 63 cisel a zapastie je v pociatku suradnic."""
    f = static_features(hand_points("B"))
    assert f.shape == (STATIC_FEATURE_DIM,)
    assert np.allclose(f[:3], 0.0)  # zapastie je pociatok


def test_static_features_invariant_to_position_and_scale():
    """Rovnaky tvar ruky na inom mieste a v inej velkosti da rovnake priznaky."""
    a = static_features(hand_points("L", center=(0.3, 0.4), size=0.08))
    b = static_features(hand_points("L", center=(1.1, 0.7), size=0.2))
    assert np.allclose(a, b, atol=1e-5)


def test_left_hand_is_mirrored_to_right():
    """Lava ruka sa zrkadlovo prevedie na pravu - priznaky su rovnake."""
    right = hand_points("Y")
    left = right.copy()
    left[:, 0] = 2 * left[0, 0] - left[:, 0]
    assert np.allclose(static_features(right, "Right"), static_features(left, "Left"), atol=1e-5)


def test_batch_matches_single():
    """Davkovy vypocet priznakov dava rovnake vysledky ako po jednom."""
    pts = np.stack([hand_points(s, size=0.1 + 0.02 * i) for i, s in enumerate("ABILVY")])
    left = np.array([False, True, False, True, False, False])
    batch = static_features_batch(pts, left)
    single = np.stack([static_features(p, "Left" if l else "Right") for p, l in zip(pts, left)])
    assert np.allclose(batch, single, atol=1e-6)


def test_different_shapes_give_different_features():
    """Rozne tvary ruky maju vyrazne odlisne priznaky."""
    assert np.linalg.norm(static_features(hand_points("A")) - static_features(hand_points("B"))) > 0.5


def test_sequence_features_track_wrist_motion():
    """Pohybove priznaky zachytia posun zapastia oproti zaciatku."""
    frames = [(hand_points("I", center=(0.5, 0.5 + 0.01 * i)), "Right") for i in range(10)]
    seq = sequence_features(frames)
    assert seq.shape == (10, DYNAMIC_FEATURE_DIM)
    assert np.allclose(seq[0, -3:], 0.0)
    assert seq[-1, -2] > seq[0, -2]  # zapastie islo nadol (os y rastie)


def test_resample_sequence():
    """Prevzorkovanie sekvencie zachova zaciatok, koniec a linearne doplni medzikroky."""
    seq = np.arange(10, dtype=np.float32)[:, None]
    out = resample_sequence(seq, 19)
    assert out.shape == (19, 1)
    assert out[0, 0] == 0 and out[-1, 0] == 9 and np.isclose(out[1, 0], 0.5)
    assert resample_sequence(seq[:1], 5).shape == (5, 1)
    with pytest.raises(ValueError):
        resample_sequence(seq[:0], 5)


def test_frame_motion_is_scale_relative():
    """Pohyb sa meria vo velkostiach ruky - nezavisi od vzdialenosti od kamery."""
    a = hand_points("B", center=(0.5, 0.5), size=0.1)
    b = hand_points("B", center=(0.55, 0.5), size=0.1)
    assert frame_motion(a, a) == 0
    big_a = hand_points("B", center=(0.5, 0.5), size=0.2)
    big_b = hand_points("B", center=(0.6, 0.5), size=0.2)
    assert np.isclose(frame_motion(a, b), frame_motion(big_a, big_b), rtol=1e-3)


def test_augment_batch_keeps_shape_and_changes_points():
    """Augmentacia zmeni body, ale nie ich tvar pola; klip dostane jednu transformaciu."""
    rng = np.random.default_rng(0)
    pts = np.stack([hand_points("V")] * 4)
    out = augment_batch(pts, rng)
    assert out.shape == pts.shape and not np.allclose(out, pts)
    clip = augment_batch(pts, rng, per_sample=False, noise=0.0)
    assert np.allclose(clip[0], clip[1], atol=1e-6)  # rovnaka transformacia pre cely klip
