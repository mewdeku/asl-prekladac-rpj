"""Hlavna aplikacia: zivy preklad ASL z kamery do textu."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union

import cv2

from asl_translator import config
from asl_translator.camera import Camera
from asl_translator.classifier import DynamicSignClassifier, StaticSignClassifier
from asl_translator.landmarks import HandDetector
from asl_translator.pipeline import TranslatorPipeline
from asl_translator.practice import PracticeSession
from asl_translator.preprocessing import Preprocessor, PreprocessorConfig
from asl_translator.recognizer import SignRecognizer
from asl_translator.text_builder import SentenceBuilder
from asl_translator.ui import TranslatorUI, ViewModel, open_window, render_start_screen

WINDOW = "ASL prekladac"
HOLD_STEP = 0.5  # o kolko sekund sa zmeni cas podrzania klavesmi +/-

# Rada, ked sa kamera neda otvorit (najcastejsie zakazany pristup v systeme Windows).
CAMERA_HELP = ("Skontrolujte, či kameru nepoužíva iná aplikácia. Vo Windows otvorte Nastavenia → "
               "Ochrana osobných údajov a zabezpečenie → Fotoaparát a povoľte prístup ku kamere "
               "aj pre aplikácie pre počítač.")


@dataclass
class AppOptions:
    source: Union[int, str] = 0
    static_model: Path = config.STATIC_MODEL_PATH
    dynamic_model: Path = config.DYNAMIC_MODEL_PATH
    hand_model: Path = config.HAND_LANDMARKER_PATH
    history: Path = config.HISTORY_PATH
    practice: bool = False
    enhance_light: bool = False


def _copy_to_clipboard(text: str) -> bool:
    """Skopiruje text do schranky (cez tkinter). Vrati True, ak sa to podarilo."""
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()
        root.destroy()
        return True
    except Exception:
        return False


def adjust_hold(cfg: config.RecognizerConfig, delta: float) -> float:
    """Zmeni cas podrzania znaku o delta sekund v povolenom rozsahu a vrati novu hodnotu."""
    value = round(cfg.hold_seconds + delta, 2)
    cfg.hold_seconds = min(cfg.max_hold_seconds, max(cfg.min_hold_seconds, value))
    return cfg.hold_seconds


def open_camera_with_consent(source: Union[int, str], ask: Callable[[str], bool],
                             show_busy: Callable[[], None], camera_factory=Camera) -> Optional[Camera]:
    """Otvori kameru az po suhlase pouzivatela.

    ask(chyba)  - ukaze otazku na povolenie kamery; vrati True (povolit a spustit) alebo False (ukoncit)
    show_busy() - zobrazi "Spustam kameru..." pocas otvarania (moze trvat par sekund)
    Ak sa kamera neda otvorit alebo neposiela obraz, otazka sa zobrazi znova aj s vysvetlenim.
    Videosubor (testy, ukazky) sa otvori hned - nejde o pristup ku kamere.
    Vrati otvorenu kameru alebo None, ak pouzivatel zvolil Ukoncit.
    """
    if not isinstance(source, int):
        return camera_factory(source)
    error = ""
    while True:
        if not ask(error):
            return None
        show_busy()
        try:
            camera = camera_factory(source)
        except RuntimeError:
            error = "Kameru sa nepodarilo otvoriť. " + CAMERA_HELP
            continue
        # Windows pri zakazanom pristupe kameru niekedy "otvori", ale neposiela obraz.
        if camera.read() is None:
            camera.release()
            error = "Kamera neposiela obraz. " + CAMERA_HELP
            continue
        return camera


def ask_camera_in_window(ui: TranslatorUI, error: str) -> bool:
    """Uvodna obrazovka v okne aplikacie: caka na kliknutie mysou alebo Enter / Esc."""
    state = {"hover": None, "click": None}
    buttons: list = []

    def on_mouse(event, x, y, flags, param):
        """Sleduje polohu mysi (zvyraznenie tlacidla) a kliknutie na tlacidlo."""
        hit = next((b.name for b in buttons if b.contains(x, y)), None)
        state["hover"] = hit
        if event == cv2.EVENT_LBUTTONUP and hit:
            state["click"] = hit

    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            image, buttons[:] = render_start_screen(ui, state["hover"], error)
            cv2.imshow(WINDOW, image)
            key = cv2.waitKey(30) & 0xFF
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return False  # okno zavrete krizikom
            if key in (13, 10) or state["click"] == "allow":
                return True
            if key in (27, ord("q")) or state["click"] == "quit":
                return False
    finally:
        cv2.setMouseCallback(WINDOW, lambda *args: None)  # v hlavnej obrazovke tlacidla nie su


def show_camera_starting(ui: TranslatorUI) -> None:
    """Zobrazi uvodnu obrazovku s textom "Spustam kameru..." (otvaranie kamery chvilu trva)."""
    image, _ = render_start_screen(ui, busy=True)
    cv2.imshow(WINDOW, image)
    cv2.waitKey(1)


def run(options: AppOptions) -> int:
    """Hlavna slucka aplikacie: cita kameru, rozpoznava znaky, kresli okno a spracuva klavesy."""
    static = StaticSignClassifier.load_optional(options.static_model)
    dynamic = DynamicSignClassifier.load_optional(options.dynamic_model)

    message = ""
    if static is None and dynamic is None:
        message = ("Žiadny model nie je natrénovaný – zobrazuje sa len sledovanie ruky. "
                   "Postup nájdete v README (collect → train).")
        print(message)
    labels = (static.labels if static else []) + (dynamic.labels if dynamic else [])

    recognizer = SignRecognizer(static, dynamic, config.RecognizerConfig())
    preprocessor = Preprocessor(PreprocessorConfig(enhance_light=options.enhance_light))
    builder = SentenceBuilder(config.TextConfig())
    ui = TranslatorUI()
    if not ui.tr.unicode:
        print("Upozornenie: písmo s diakritikou sa nenašlo, texty sa zobrazia bez diakritiky.")

    practice: Optional[PracticeSession] = None
    if options.practice and labels:
        practice = PracticeSession(labels)

    # 1) uvodna obrazovka - kamera sa zapne az po suhlase pouzivatela
    open_window(WINDOW)
    camera = open_camera_with_consent(options.source, lambda error: ask_camera_in_window(ui, error),
                                      lambda: show_camera_starting(ui))
    if camera is None:
        cv2.destroyAllWindows()
        return 0

    # 2) hlavna slucka prekladu
    with camera, HandDetector(options.hand_model, video=True) as detector:
        pipeline = TranslatorPipeline(preprocessor, detector, recognizer)
        start = time.perf_counter()
        last, fps = start, 0.0
        show_skeleton = True
        last_sentence = ""
        status = message
        frame_index = 0

        while True:
            frame = camera.read()
            if frame is None:
                break
            # Pri videosubore pocitame cas podla snimok (30 FPS), pri kamere realny cas.
            now = frame_index / 30.0 if camera.is_file else time.perf_counter() - start
            frame_index += 1

            result = pipeline.process(frame, now)
            state = result.state
            if state.committed:
                if practice is not None:
                    practice.submit(state.committed)
                else:
                    builder.add(state.committed)
            builder.tick(result.hand is not None, now)

            t = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(t - last, 1e-6))
            last = t

            vm = ViewModel(
                frame=result.display, hand=result.hand, state=state, text=builder.text,
                last_sentence=last_sentence, fps=fps, min_confidence=recognizer.config.min_confidence,
                static_accuracy=static.validation_accuracy if static else None,
                dynamic_accuracy=dynamic.validation_accuracy if dynamic else None,
                practice=practice, show_skeleton=show_skeleton,
                enhance_light=preprocessor.config.enhance_light, message=status,
                hold_seconds=recognizer.config.hold_seconds,
            )
            cv2.imshow(WINDOW, ui.render(vm))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                builder.finish_word()
            elif key in (8, 127):
                builder.backspace()
            elif key in (13, 10):
                sentence = builder.finish_sentence(options.history)
                if sentence:
                    last_sentence = sentence
                    copied = _copy_to_clipboard(sentence)
                    print(f"Veta: {sentence}" + ("  (skopírované do schránky)" if copied else ""))
            elif key == ord("c"):
                builder.clear()
            elif key in (ord("+"), ord("=")):  # "=" je na rovnakom klavese ako "+" (bez Shift)
                adjust_hold(recognizer.config, +HOLD_STEP)
            elif key in (ord("-"), ord("_")):
                adjust_hold(recognizer.config, -HOLD_STEP)
            elif key == ord("h"):
                show_skeleton = not show_skeleton
            elif key == ord("l"):
                preprocessor.config.enhance_light = not preprocessor.config.enhance_light
            elif key == ord("p"):
                if practice is None and labels:
                    practice = PracticeSession(labels)
                else:
                    practice = None
                recognizer.reset()
            elif key == ord("n") and practice is not None:
                practice.next_target()

        cv2.destroyAllWindows()
    return 0
