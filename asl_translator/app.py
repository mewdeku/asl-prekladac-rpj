"""Hlavna aplikacia: zivy preklad ASL z kamery do textu."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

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
from asl_translator.ui import TranslatorUI, ViewModel, open_window

WINDOW = "ASL prekladac"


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

    with Camera(options.source) as camera, HandDetector(options.hand_model, video=True) as detector:
        pipeline = TranslatorPipeline(preprocessor, detector, recognizer)
        open_window(WINDOW)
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
