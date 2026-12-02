"""Integracne testy linky a modulov bez kamery (falosny detektor namiesto MediaPipe)."""

from pathlib import Path

import numpy as np
import pytest

from asl_translator.collect import Recorder
from asl_translator.config import RecognizerConfig
from asl_translator.dataset import append_static_rows, load_clips, load_static, save_clip
from asl_translator.extract import normalize_label
from asl_translator.landmarks import HandObservation
from asl_translator.pipeline import TranslatorPipeline
from asl_translator.preprocessing import Preprocessor, PreprocessorConfig
from asl_translator.recognizer import SignRecognizer
from asl_translator.text_builder import SentenceBuilder
from asl_translator.ui import CANVAS_H, CANVAS_W, TranslatorUI, ViewModel
from tests.synthetic import hand_points, observation


class ScriptedDetector:
    """Vracia vopred pripravene ruky - nahradza MediaPipe v testoch."""

    def __init__(self, hands):
        """Ulozi zoznam ruk, ktore bude detektor postupne vracat."""
        self.hands = list(hands)
        self.seen_shapes = []

    def detect(self, frame_rgb, timestamp_ms=None):
        """Vrati dalsiu pripravenu ruku (alebo None) a zapamata si rozmer snimky."""
        self.seen_shapes.append(frame_rgb.shape)
        return self.hands.pop(0) if self.hands else None


def test_preprocessor_resizes_mirrors_and_converts():
    """Predspracovanie zmensi, zrkadlovo otoci a prevedie snimku do RGB."""
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :10] = (255, 0, 0)  # modry pruh vlavo (BGR)
    display, rgb = Preprocessor(PreprocessorConfig(max_width=640)).process(frame)
    assert display.shape == (360, 640, 3)
    assert tuple(display[0, -1]) == (255, 0, 0)  # po zrkadleni je pruh vpravo
    assert tuple(rgb[0, -1]) == (0, 0, 255)  # RGB poradie
    light = Preprocessor(PreprocessorConfig(enhance_light=True, denoise=True)).process(frame)[0]
    assert light.shape == (720, 960, 3) or light.shape[1] <= 960


def test_full_pipeline_translates_letters(static_clf):
    """Cela linka prelozi postupnost ruk L, A, V, A na slovo LAVA."""
    rng = np.random.default_rng(5)
    word = ["L", "A", "V", "A"]
    hands = []
    for letter in word:
        hands += [observation(letter, rng, noise=0.01) for _ in range(25)]
        hands += [None] * 3  # ruka na chvilu zmizne
    detector = ScriptedDetector(hands)
    pipeline = TranslatorPipeline(Preprocessor(), detector,
                                  SignRecognizer(static_clf, None, RecognizerConfig(hold_seconds=0.5)))
    builder = SentenceBuilder()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    t = 0.0
    for _ in range(len(hands)):
        result = pipeline.process(frame, t)
        if result.state.committed:
            builder.add(result.state.committed)
        builder.tick(result.hand is not None, t)
        t += 1 / 30
    assert builder.text == "LAVA"
    assert detector.seen_shapes[0] == (480, 640, 3)


def test_ui_renders_all_states(static_clf):
    """Okno sa vykresli v rezime prekladu, bez ruky aj v precvicovani."""
    ui = TranslatorUI()
    rec = SignRecognizer(static_clf, None)
    frame = np.full((480, 640, 3), 90, dtype=np.uint8)
    hand = observation("V")
    hand.image_points = np.clip(hand.points[:, :2] / [640 / 480, 1], 0, 1)
    from asl_translator.practice import PracticeSession
    practice = PracticeSession(static_clf.labels, seed=0)
    practice.submit("A")
    for h, p in ((hand, None), (None, None), (hand, practice)):
        state = rec.update(h, 0.0)
        img = ui.render(ViewModel(frame=frame, hand=h, state=state, text="HELLO ASL", last_sentence="AHOJ",
                                  fps=29.7, static_accuracy=0.97, dynamic_accuracy=0.9, practice=p,
                                  message="Model nie je natrénovaný."))
        assert img.shape == (CANVAS_H, CANVAS_W, 3)


def test_static_csv_roundtrip(tmp_path):
    """Staticke vzorky ulozene do CSV sa nacitaju bez zmeny."""
    path = tmp_path / "s.csv"
    p = hand_points("B")
    append_static_rows(path, [("B", "Right", p), ("A", "Left", p * 2)])
    append_static_rows(path, [("B", "Right", p)])
    ds = load_static(path)
    assert len(ds) == 3 and ds.counts() == {"A": 1, "B": 2}
    assert ds.is_left.tolist() == [False, True, False]
    assert np.allclose(ds.points[0], p, atol=1e-5)
    assert len(ds.filter(["a"])) == 2


def test_clip_roundtrip(tmp_path):
    """Pohybovy klip ulozeny do .npz sa nacita bez zmeny."""
    pts = np.stack([hand_points("I")] * 12)
    save_clip(tmp_path, "J", pts, ["Right"] * 12)
    (label, loaded, hands), = load_clips(tmp_path)
    assert label == "J" and loaded.shape == (12, 21, 3) and hands == ["Right"] * 12


def test_normalize_kaggle_labels():
    """Nazvy priecinkov datasetu Kaggle sa spravne prevedu na znaky."""
    assert normalize_label("a") == "A"
    assert normalize_label("space") == "SPACE"
    assert normalize_label("del") == "DEL"
    assert normalize_label("nothing") is None


def test_static_recorder(tmp_path):
    """Nahravanie statickych vzoriek uklada len snimky s rukou a prepina znaky."""
    rec = Recorder("static", ["a", "b"], samples=3, static_path=tmp_path / "s.csv", every_n=1)
    hand = observation("A")
    rec.update(hand, 0)  # neaktivny -> nic sa neuklada
    rec.toggle(0)
    for i in range(5):
        rec.update(hand, i)
    assert rec.counts == {"A": 3, "B": 0} and rec.label == "B" and not rec.active
    rec.toggle(0)
    for i in range(3):
        rec.update(None if i == 0 else hand, i)
    assert rec.counts["B"] == 2 and not rec.done  # snimka bez ruky sa neulozi
    rec.flush()
    assert load_static(tmp_path / "s.csv").counts() == {"A": 3, "B": 2}


def test_dynamic_recorder(tmp_path):
    """Nahravanie klipov prebehne cez odpocet, nahravanie a pauzu az do pozadovaneho poctu."""
    rec = Recorder("dynamic", ["J"], samples=2, dynamic_dir=tmp_path, clip_seconds=0.5,
                   countdown_seconds=0.2, pause_seconds=0.1)
    hand = observation("I")
    rec.toggle(0.0)
    t = 0.0
    while not rec.done and t < 5:
        t += 1 / 30
        rec.update(hand, t)
    assert rec.done and len(load_clips(tmp_path)) == 2


def test_dynamic_recorder_discards_clip_without_hand(tmp_path):
    """Klip bez viditelnej ruky sa neulozi."""
    rec = Recorder("dynamic", ["Z"], samples=1, dynamic_dir=tmp_path, clip_seconds=0.5, countdown_seconds=0.1)
    rec.toggle(0.0)
    t = 0.0
    for _ in range(25):
        t += 1 / 30
        rec.update(None, t)
    assert rec.counts["Z"] == 0 and "zahodený" in rec.message


def test_recorder_rejects_bad_mode():
    """Neznamy rezim nahravania vyhodi chybu."""
    with pytest.raises(ValueError):
        Recorder("video", ["A"], 1)


def test_cli_label_ranges():
    """Zapis A-C v prikazovom riadku sa rozvinie na A, B, C."""
    from asl_translator.cli import _labels
    assert _labels(["A-C", "hello,NONE"]) == ["A", "B", "C", "HELLO", "NONE"]


@pytest.mark.skipif(not Path(__file__).resolve().parent.parent.joinpath("models", "hand_landmarker.task").exists(),
                    reason="model MediaPipe nie je stiahnutý")
def test_mediapipe_detector_on_empty_frame():
    """Skutocny MediaPipe na prazdnom obraze ruku nenajde a nespadne pri rovnakom case."""
    from asl_translator.landmarks import HandDetector
    with HandDetector(video=True) as det:
        assert det.detect(np.zeros((480, 640, 3), dtype=np.uint8), 0) is None
        assert det.detect(np.zeros((480, 640, 3), dtype=np.uint8), 0) is None  # rovnaky cas nevadi


def test_hand_observation_aspect_correction():
    """Suradnica x sa prenasobi pomerom sirka/vyska obrazu."""
    norm = np.tile([[0.5, 0.5, 0.1]], (21, 1))
    obs = HandObservation.from_normalized(norm, 1280, 720)
    assert np.isclose(obs.points[0, 0], 0.5 * 1280 / 720) and np.isclose(obs.image_points[0, 0], 0.5)
