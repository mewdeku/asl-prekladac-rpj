"""Testy uvodnej obrazovky (povolenie kamery) a nastavenia casu podrzania - bez skutocnej kamery."""

import numpy as np

from asl_translator.app import adjust_hold, open_camera_with_consent
from asl_translator.config import RecognizerConfig
from asl_translator.ui import CANVAS_H, CANVAS_W, TranslatorUI, render_start_screen, seconds_text


class FakeCamera:
    """Falosna kamera: pri vytvoreni moze zlyhat alebo neposielat obraz."""

    opened: list = []

    def __init__(self, source, fail=False, frames=True):
        """Zapamata si zdroj; fail=True simuluje kameru, ktoru sa neda otvorit."""
        if fail:
            raise RuntimeError("kamera nedostupna")
        self.source, self.frames, self.released = source, frames, False
        FakeCamera.opened.append(self)

    def read(self):
        """Vrati prazdnu snimku alebo None (kamera neposiela obraz)."""
        return np.zeros((4, 4, 3), np.uint8) if self.frames else None

    def release(self):
        """Oznaci kameru ako uvolnenu."""
        self.released = True


def _factory(*behaviours):
    """Vytvori tovaren na kamery, ktora pri kazdom pokuse pouzije dalsie spravanie zo zoznamu."""
    queue = list(behaviours)

    def make(source):
        """Vytvori dalsiu falosnu kameru podla poradia v zozname."""
        return FakeCamera(source, **queue.pop(0))
    return make


def test_video_file_opens_without_asking():
    """Videosubor (testy, CI) sa otvori hned - otazka na kameru sa nezobrazi."""
    asked = []
    cam = open_camera_with_consent("video.avi", lambda e: asked.append(e) or True, lambda: None, _factory({}))
    assert cam.source == "video.avi" and asked == []


def test_quit_does_not_open_camera():
    """Ked pouzivatel zvoli Ukoncit, ku kamere sa vobec nepristupuje."""
    FakeCamera.opened = []
    cam = open_camera_with_consent(0, lambda e: False, lambda: None, _factory({}))
    assert cam is None and FakeCamera.opened == []


def test_failed_camera_asks_again_with_explanation():
    """Ak sa kamera neda otvorit alebo neposiela obraz, otazka sa zopakuje aj s vysvetlenim chyby."""
    errors, busy = [], []
    factory = _factory({"fail": True}, {"frames": False}, {})
    cam = open_camera_with_consent(0, lambda e: errors.append(e) or True, lambda: busy.append(1), factory)
    assert cam is not None and cam.frames
    assert errors[0] == "" and "nepodarilo otvoriť" in errors[1] and "neposiela obraz" in errors[2]
    assert "Fotoaparát" in errors[1] and len(busy) == 3


def test_adjust_hold_stays_in_range():
    """Klavesy +/- menia cas podrzania po krokoch, ale len v povolenom rozsahu."""
    cfg = RecognizerConfig()
    assert cfg.hold_seconds == 2.5
    assert adjust_hold(cfg, 0.5) == 3.0
    for _ in range(20):
        adjust_hold(cfg, -0.5)
    assert cfg.hold_seconds == cfg.min_hold_seconds
    for _ in range(20):
        adjust_hold(cfg, 0.5)
    assert cfg.hold_seconds == cfg.max_hold_seconds


def test_start_screen_buttons_and_states():
    """Uvodna obrazovka ma tlacidla Povolit a Ukoncit, ktore reaguju na poziciu mysi."""
    ui = TranslatorUI()
    image, buttons = render_start_screen(ui)
    assert image.shape == (CANVAS_H, CANVAS_W, 3)
    allow, quit_ = buttons
    assert (allow.name, quit_.name) == ("allow", "quit")
    assert allow.contains(allow.x + 5, allow.y + 5) and not allow.contains(quit_.x + 5, quit_.y + 5)
    hovered, _ = render_start_screen(ui, hover="allow")
    assert not np.array_equal(hovered, image)  # zvyraznene tlacidlo
    for kwargs in ({"error": "Kameru sa nepodarilo otvoriť."}, {"busy": True}):
        img, _ = render_start_screen(ui, **kwargs)
        assert img.shape == image.shape


def test_seconds_text_uses_decimal_comma():
    """Cas sa zobrazuje so slovenskou desatinnou ciarkou."""
    assert seconds_text(2.5) == "2,5 s" and seconds_text(1.04) == "1,0 s"
