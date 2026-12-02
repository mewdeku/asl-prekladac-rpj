"""Krok 5 linky: zobrazenie vysledku.

Rozlozenie okna:
  * horna lista - logo (assets/logo.png), nazov aplikacie, rezim, FPS,
  * v strede zaoblene okno s kamerou a vedla neho panel s rozpoznanym znakom,
  * pod nimi zaoblene okno s poskladanym textom.

Farby: jemna pastelova zlta ako hlavna farba, pastelovo ruzove a modre prvky.
OpenCV vie pisat len znaky ASCII, preto sa text s diakritikou kresli cez Pillow.
Ak Pillow alebo vhodne pismo chyba, pouzije sa OpenCV a diakritika sa odstrani.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from asl_translator import config
from asl_translator.landmarks import FINGERTIPS, HAND_CONNECTIONS, HandObservation
from asl_translator.signs import display_name

# --------------------------------------------------------------------------- farby (RGB)
BG = (255, 247, 214)  # pastelova zlta - pozadie
HEADER = (255, 236, 179)  # sytejsia pastelova zlta - horna lista
SHADOW = (240, 226, 186)  # tien pod oknami
CARD = (255, 253, 244)  # okna (tepla biela)
CARD_SHADE = (247, 240, 220)  # pozadie za obrazom kamery
PINK = (255, 194, 212)  # pastelova ruzova
PINK_SOFT = (255, 228, 236)
PINK_DEEP = (214, 96, 140)  # ruzova na text
BLUE = (178, 216, 242)  # pastelova modra
BLUE_SOFT = (224, 240, 252)
BLUE_DEEP = (62, 128, 190)  # modra na text
TRACK = (240, 232, 210)  # podklad ukazovatelov
TEXT = (74, 64, 60)  # tmava tepla siva
MUTED = (150, 138, 126)
WHITE = (255, 255, 255)

# aliasy, ktore pouzivaju dalsie moduly (collect.py)
ACCENT = BLUE_DEEP
GOOD = BLUE_DEEP
WARN = PINK_DEEP
BAD = PINK_DEEP

# --------------------------------------------------------------------------- rozlozenie
CANVAS_W, CANVAS_H = 1360, 720
HEADER_H = 64
RADIUS = 20
MARGIN_X = 98
CAM_X, CAM_Y, CAM_W, CAM_H = MARGIN_X, 88, 800, 450
PANEL_X, PANEL_Y, PANEL_W, PANEL_H = CAM_X + CAM_W + 24, CAM_Y, 340, CAM_H
TEXT_X, TEXT_Y, TEXT_W, TEXT_H = MARGIN_X, CAM_Y + CAM_H + 20, CANVAS_W - 2 * MARGIN_X, 104
LOGO_BOX = (24, 10, 44)  # x, y, velkost

_FONT_CANDIDATES = (
    "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
)
_BOLD_CANDIDATES = (
    "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
)


def _bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Prevedie farbu z RGB na poradie BGR, ktore pouziva OpenCV."""
    return rgb[2], rgb[1], rgb[0]


def strip_diacritics(text: str) -> str:
    """Odstrani diakritiku (pre OpenCV, ktore vie pisat len znaky ASCII)."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


# --------------------------------------------------------------------------- text
@dataclass
class _TextItem:
    text: str
    pos: tuple[int, int]
    size: int
    color: tuple[int, int, int]
    bold: bool
    anchor: str


class TextRenderer:
    """Zozbiera texty pocas kreslenia snimky a vykresli ich naraz (jeden prevod obrazu).

    `anchor` je kotva Pillow: "la" = lavy horny roh (predvolene),
    "ma" = stred hore, "mm" = presny stred, "ra" = pravy horny roh.
    """

    def __init__(self):
        """Zisti, ci je dostupny Pillow, a najde v systeme pismo s diakritikou."""
        self._items: list[_TextItem] = []
        self._fonts: dict[tuple[int, bool], object] = {}
        try:
            from PIL import Image, ImageDraw, ImageFont  # noqa: F401
            self._pil = True
        except ImportError:
            self._pil = False
        self._regular = next((p for p in _FONT_CANDIDATES if Path(p).exists()), None)
        self._bold = next((p for p in _BOLD_CANDIDATES if Path(p).exists()), self._regular)
        self.unicode = self._pil and self._regular is not None

    def _font(self, size: int, bold: bool):
        """Nacita pismo danej velkosti (nacitane pisma sa ukladaju do pamate)."""
        from PIL import ImageFont
        key = (size, bold)
        if key not in self._fonts:
            self._fonts[key] = ImageFont.truetype(self._bold if bold else self._regular, size)
        return self._fonts[key]

    def width(self, text: str, size: int, bold: bool = False) -> int:
        """Sirka textu v pixeloch pri danej velkosti pisma."""
        if self.unicode:
            return int(self._font(size, bold).getlength(text))
        (w, _), _ = cv2.getTextSize(strip_diacritics(text), cv2.FONT_HERSHEY_SIMPLEX, size / 30, 2 if bold else 1)
        return w

    def text(self, text: str, pos: tuple[int, int], size: int = 18,
             color: tuple[int, int, int] = TEXT, bold: bool = False, anchor: str = "la") -> None:
        """Zaradi text na vykreslenie; skutocne sa nakresli az vo flush()."""
        self._items.append(_TextItem(text, (int(pos[0]), int(pos[1])), size, color, bold, anchor))

    def wrap(self, text: str, size: int, max_width: int, bold: bool = False) -> list[str]:
        """Zalomi text po slovach tak, aby sa kazdy riadok zmestil do max_width."""
        lines: list[str] = []
        current = ""
        for word in text.split():
            candidate = f"{current} {word}" if current else word
            if current and self.width(candidate, size, bold) > max_width:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines

    def flush(self, image_bgr: np.ndarray) -> np.ndarray:
        """Vykresli vsetky zaradene texty do obrazu naraz a vrati vysledny obraz."""
        items, self._items = self._items, []
        if not items:
            return image_bgr
        if self.unicode:
            from PIL import Image, ImageDraw
            img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(img)
            for it in items:
                draw.text(it.pos, it.text, font=self._font(it.size, it.bold), fill=it.color, anchor=it.anchor)
            return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        for it in items:
            text = strip_diacritics(it.text)
            scale, thick = it.size / 30, 2 if it.bold else 1
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            x, y = it.pos
            x -= {"l": 0, "m": w // 2, "r": w}[it.anchor[0]]
            y += {"a": h, "t": h, "m": h // 2, "s": 0, "b": 0, "d": 0}[it.anchor[1]]
            cv2.putText(image_bgr, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, _bgr(it.color), thick, cv2.LINE_AA)
        return image_bgr


def open_window(name: str, width: int = CANVAS_W, height: int = CANVAS_H) -> None:
    """Otvori okno v plnej velkosti obsahu, bez panela nastrojov OpenCV; pri zmene velkosti drzi pomer stran."""
    cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(name, width, height)


# --------------------------------------------------------------------------- tvary
def rounded_rect(img: np.ndarray, x: int, y: int, w: int, h: int, r: int, color) -> None:
    """Vyplneny obdlznik so zaoblenymi rohmi (OpenCV ho priamo nevie).

    Rohove kruhy sa kreslia so subpixelovou presnostou (parameter shift),
    aby nepresahovali okraj obdlznika ani pri malych vyskach (ukazovatele).
    """
    color = color if isinstance(color, (int, float)) else _bgr(color)
    r = max(0.0, min(float(r), w / 2, h / 2))
    if r < 1:
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), color, -1)
        return
    ri = int(np.ceil(r))
    cv2.rectangle(img, (x + ri, y), (x + w - 1 - ri, y + h - 1), color, -1)
    cv2.rectangle(img, (x, y + ri), (x + w - 1, y + h - 1 - ri), color, -1)
    shift = 4
    f = 1 << shift
    left, right = x - 0.5 + r, x + w - 0.5 - r
    top, bottom = y - 0.5 + r, y + h - 0.5 - r
    radius = int(round((r - 0.5) * f))
    for cx, cy in ((left, top), (right, top), (left, bottom), (right, bottom)):
        cv2.circle(img, (int(round(cx * f)), int(round(cy * f))), radius, color, -1, cv2.LINE_AA, shift)


def card(img: np.ndarray, x: int, y: int, w: int, h: int, color=CARD, r: int = RADIUS) -> None:
    """Zaoblene okno s jemnym tienom."""
    rounded_rect(img, x, y + 5, w, h, r, SHADOW)
    rounded_rect(img, x, y, w, h, r, color)


def bar(img: np.ndarray, x: int, y: int, w: int, h: int, value: float, color) -> None:
    """Zaobleny ukazovatel (progress bar) s hodnotou 0..1."""
    rounded_rect(img, x, y, w, h, h // 2, TRACK)
    filled = int(w * max(0.0, min(1.0, value)))
    if filled >= h:
        rounded_rect(img, x, y, filled, h, h // 2, color)


def pill(img: np.ndarray, tr: TextRenderer, text: str, x: int, y: int, fill, color=TEXT,
         size: int = 15, bold: bool = True, align: str = "l") -> int:
    """Zaobleny stitok s textom. Vrati jeho sirku."""
    w = tr.width(text, size, bold) + 28
    h = size + 16
    if align == "r":
        x -= w
    elif align == "m":
        x -= w // 2
    rounded_rect(img, x, y, w, h, h // 2, fill)
    tr.text(text, (x + w // 2, y + h // 2), size, color, bold, anchor="mm")
    return w


def paste_rounded(canvas: np.ndarray, image: np.ndarray, x: int, y: int, r: int) -> None:
    """Vlozi obrazok do platna so zaoblenymi (vyhladenymi) rohmi."""
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    rounded_rect(mask, 0, 0, w, h, r, 255)
    alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
    region = canvas[y:y + h, x:x + w].astype(np.float32)
    canvas[y:y + h, x:x + w] = (image.astype(np.float32) * alpha + region * (1 - alpha)).astype(np.uint8)


# --------------------------------------------------------------------------- ruka
def draw_hand(frame: np.ndarray, hand: HandObservation, color: tuple[int, int, int] = BLUE) -> tuple[int, int, int, int]:
    """Nakresli kostru ruky do snimky. Vrati ohranicujuci obdlznik (x1, y1, x2, y2)."""
    h, w = frame.shape[:2]
    thick = max(2, round(w / 400))
    pts = np.column_stack((hand.image_points[:, 0] * w, hand.image_points[:, 1] * h)).astype(int)
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), _bgr(WHITE), thick + 1, cv2.LINE_AA)
    for i, p in enumerate(pts):
        radius = (thick + 4) if i in FINGERTIPS else (thick + 2)
        cv2.circle(frame, tuple(p), radius, _bgr(color), -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(p), radius, _bgr(WHITE), max(1, thick // 2), cv2.LINE_AA)
    x1, y1 = pts.min(axis=0) - 20
    x2, y2 = pts.max(axis=0) + 20
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w - 1, int(x2)), min(h - 1, int(y2))
    cv2.rectangle(frame, (x1, y1), (x2, y2), _bgr(color), thick)
    return x1, y1, x2, y2


def _fit(frame: np.ndarray, w: int, h: int, fill) -> tuple[np.ndarray, float, int, int]:
    """Vlozi snimku do oblasti wxh so zachovanim pomeru stran. Vrati (obraz, mierka, posun x, posun y)."""
    fh, fw = frame.shape[:2]
    scale = min(w / fw, h / fh)
    nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[:] = _bgr(fill)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return out, scale, x0, y0


def load_logo(path: Path, size: int) -> Optional[np.ndarray]:
    """Nacita logo (aj s priehladnostou) zmensene na stvorec sizexsize. Vrati BGRA alebo None."""
    path = Path(path)
    if not path.exists():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    h, w = img.shape[:2]
    scale = size / max(h, w)
    img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size, 4), dtype=np.uint8)
    y0, x0 = (size - img.shape[0]) // 2, (size - img.shape[1]) // 2
    out[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    return out


# --------------------------------------------------------------------------- UI
@dataclass
class ViewModel:
    """Vsetko, co UI potrebuje na vykreslenie jednej snimky."""

    frame: np.ndarray
    hand: Optional[HandObservation]
    state: object  # RecognitionState
    text: str
    last_sentence: str = ""
    fps: float = 0.0
    min_confidence: float = 0.7
    static_accuracy: Optional[float] = None
    dynamic_accuracy: Optional[float] = None
    practice: object = None  # PracticeSession alebo None
    show_skeleton: bool = True
    enhance_light: bool = False
    message: str = ""
    hold_seconds: float = 2.5  # aktualny cas podrzania znaku (meni sa klavesmi +/-)


def seconds_text(value: float) -> str:
    """Cas v sekundach so slovenskou desatinnou ciarkou, napr. 2,5 s."""
    return f"{value:.1f}".replace(".", ",") + " s"


class TranslatorUI:
    def __init__(self, logo_path: Path = config.LOGO_PATH):
        """Pripravi vykreslovanie textu a nacita logo, ak existuje."""
        self.tr = TextRenderer()
        self.logo = load_logo(logo_path, LOGO_BOX[2])

    def render(self, vm: ViewModel) -> np.ndarray:
        """Nakresli cele okno aplikacie pre jednu snimku."""
        canvas = np.empty((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
        canvas[:] = _bgr(BG)
        self._header(canvas, vm)
        self._camera(canvas, vm)
        self._panel(canvas, vm)
        self._text_card(canvas, vm)
        # klaves N (preskocit znak) je uvedeny priamo v boxe precvicovania, H (kostra) v README
        self.tr.text("Medzera = medzera   ·   Backspace = zmazať   ·   Enter = uložiť vetu   ·   C = vymazať   ·   "
                     "+ / − = čas podržania   ·   P = precvičovanie   ·   L = zosvetliť   ·   Q = koniec",
                     (CANVAS_W // 2, CANVAS_H - 34), 13, MUTED, anchor="ma")
        return self.tr.flush(canvas)

    # ---------------------------------------------------------------- horna lista
    def _brand(self, canvas: np.ndarray) -> None:
        """Lava cast hornej listy (logo a nazov) - spolocna pre uvodnu aj hlavnu obrazovku."""
        tr = self.tr
        canvas[:HEADER_H] = _bgr(HEADER)
        canvas[HEADER_H - 3:HEADER_H] = _bgr(PINK)
        x, y, size = LOGO_BOX
        if self.logo is not None:
            alpha = self.logo[:, :, 3:4].astype(np.float32) / 255.0
            region = canvas[y:y + size, x:x + size].astype(np.float32)
            canvas[y:y + size, x:x + size] = (self.logo[:, :, :3] * alpha + region * (1 - alpha)).astype(np.uint8)
        else:  # miesto pre logo, kym nie je dodane
            rounded_rect(canvas, x, y, size, size, 12, PINK)
            tr.text("logo", (x + size // 2, y + size // 2), 12, PINK_DEEP, bold=True, anchor="mm")
        tr.text("ASL prekladač", (x + size + 16, HEADER_H // 2 - 2), 24, TEXT, bold=True, anchor="lm")

    def _header(self, canvas: np.ndarray, vm: ViewModel) -> None:
        """Horna lista: logo, nazov aplikacie, rezim a FPS."""
        tr = self.tr
        self._brand(canvas)
        right = CANVAS_W - 24
        tr.text(f"{vm.fps:.0f} FPS", (right, HEADER_H // 2 - 2), 14, MUTED, anchor="rm")
        right -= 70
        if vm.practice is not None:
            right -= pill(canvas, tr, "Precvičovanie", right, 15, PINK, align="r") + 10
        else:
            right -= pill(canvas, tr, "Preklad", right, 15, BLUE, align="r") + 10
        if vm.enhance_light:
            pill(canvas, tr, "zosvetlenie", right, 15, CARD, MUTED, bold=False, align="r")

    # ---------------------------------------------------------------- kamera
    def _camera(self, canvas: np.ndarray, vm: ViewModel) -> None:
        """Zaoblene okno s obrazom kamery, kostrou ruky a stitkom s rozpoznanym znakom."""
        tr, state = self.tr, vm.state
        pred = getattr(state, "prediction", None)
        conf_ok = pred is not None and pred.confidence >= vm.min_confidence
        frame = vm.frame.copy()
        box = None
        if vm.hand is not None and vm.show_skeleton:
            box = draw_hand(frame, vm.hand, BLUE if conf_ok else PINK)

        rounded_rect(canvas, CAM_X, CAM_Y + 5, CAM_W, CAM_H, RADIUS, SHADOW)
        video, scale, ox, oy = _fit(frame, CAM_W, CAM_H, CARD_SHADE)
        paste_rounded(canvas, video, CAM_X, CAM_Y, RADIUS)

        if box is not None and pred is not None:
            bx = CAM_X + ox + int(box[0] * scale)
            by = CAM_Y + oy + int(box[1] * scale)
            label = f"{display_name(pred.label)}  {pred.confidence * 100:.0f} %"
            pill(canvas, tr, label, max(CAM_X + 8, bx), max(CAM_Y + 8, by - 40), BLUE if conf_ok else PINK, size=17)
        if vm.hand is None:
            pill(canvas, tr, "Ukážte ruku do kamery", CAM_X + CAM_W // 2, CAM_Y + CAM_H - 56, PINK, size=17, align="m")

    # ---------------------------------------------------------------- panel so znakom
    def _panel(self, canvas: np.ndarray, vm: ViewModel) -> None:
        """Pravy panel: rozpoznany znak, istota, dalsie moznosti, navod a stav ruky."""
        tr, state = self.tr, vm.state
        card(canvas, PANEL_X, PANEL_Y, PANEL_W, PANEL_H)
        x, y = PANEL_X + 22, PANEL_Y + 20
        inner = PANEL_W - 44
        pred = getattr(state, "prediction", None)
        conf_ok = pred is not None and pred.confidence >= vm.min_confidence

        if vm.practice is not None:
            y = self._practice_box(canvas, vm, x, y, inner)

        if pred is not None:
            compact = vm.practice is not None
            tr.text("Rozpoznaný znak", (x, y), 14, MUTED)
            y += 24
            tile = 70 if compact else 110
            fill = BLUE if conf_ok else PINK
            if len(pred.label) <= 2:
                rounded_rect(canvas, x, y, tile, tile, 18, fill)
                tr.text(pred.label, (x + tile // 2, y + tile // 2), 42 if compact else 68, TEXT, True, anchor="mm")
                tx = x + tile + 18
                src = "pohybový znak" if state.source == "dynamic" else "statický znak"
                tr.text(f"{pred.confidence * 100:.0f} %", (tx, y + tile // 2 - 4), 30 if compact else 38,
                        BLUE_DEEP if conf_ok else PINK_DEEP, True, anchor="ls")
                tr.text(f"istota · {src}", (tx, y + tile // 2 + 8), 14, MUTED)
                y += tile + 16
            else:
                rounded_rect(canvas, x, y, inner, 64, 18, fill)
                tr.text(display_name(pred.label), (x + inner // 2, y + 32), 24, TEXT, True, anchor="mm")
                y += 64 + 10
                tr.text(f"istota {pred.confidence * 100:.0f} %", (x, y), 14, MUTED)
                y += 26

            if not compact:
                tr.text("Istota rozpoznania", (x, y), 14, MUTED)
                bar(canvas, x, y + 22, inner, 10, pred.confidence, BLUE if conf_ok else PINK)
                y += 44
            if state.source == "static":
                # pri dlhsom case podrzania je dolezite vidiet, kolko este treba vydrzat
                if state.hold_progress >= 1:
                    tr.text("Zapísané", (x, y), 14, BLUE_DEEP, True)
                else:
                    tr.text("Podržte znak…", (x, y), 14, MUTED)
                    tr.text(f"ešte {seconds_text(state.hold_remaining)}", (x + inner, y), 14, PINK_DEEP, True, anchor="ra")
                bar(canvas, x, y + 22, inner, 10, state.hold_progress, PINK)
                y += 44
            if not compact:
                tr.text("Ďalšie možnosti", (x, y), 14, MUTED)
                y += 24
                for label, p in pred.top[1:3]:
                    tr.text(display_name(label), (x, y), 15, TEXT, True)
                    bar(canvas, x + 90, y + 6, inner - 160, 8, p, BLUE)
                    tr.text(f"{p * 100:.1f} %", (x + inner, y), 14, MUTED, anchor="ra")
                    y += 24
        elif vm.message:
            rounded_rect(canvas, x, y, inner, 12 + 22 * len(tr.wrap(vm.message, 15, inner - 24)), 14, PINK_SOFT)
            for line in tr.wrap(vm.message, 15, inner - 24):
                tr.text(line, (x + 12, y + 8), 15, PINK_DEEP)
                y += 22
        elif vm.hand is None and vm.practice is None:
            tr.text("Ako na to", (x, y), 18, BLUE_DEEP, True)
            y += 32
            tips = ("Ukážte jednu ruku do kamery dlaňou ku kamere.",
                    "Ukážte písmeno a podržte ho bez pohybu, kým sa ružový pruh nenaplní – zapíše sa do textu.",
                    "Keď ruku stiahnete, slovo sa ukončí medzerou.",
                    "Enter uloží vetu, P spustí precvičovanie.")
            for i, tip in enumerate(tips, 1):
                cv2.circle(canvas, (x + 12, y + 10), 12, _bgr(BLUE_SOFT if i % 2 else PINK_SOFT), -1, cv2.LINE_AA)
                tr.text(str(i), (x + 12, y + 10), 13, BLUE_DEEP if i % 2 else PINK_DEEP, True, anchor="mm")
                for line in tr.wrap(tip, 15, inner - 36):
                    tr.text(line, (x + 34, y), 15, TEXT)
                    y += 21
                y += 12

        # stav ruky a presnost modelov (spodok panelu)
        yb = PANEL_Y + PANEL_H - 62
        moving = getattr(state, "moving", False)
        if vm.hand is None:
            dot, status = PINK_DEEP, "ruka nie je v zábere"
        elif moving:
            dot, status = PINK, "ruka sa pohybuje"
        else:
            dot, status = BLUE_DEEP, "ruka stojí"
        cv2.circle(canvas, (x + 6, yb + 9), 6, _bgr(dot), -1, cv2.LINE_AA)
        tr.text(status, (x + 20, yb), 14, MUTED)
        tr.text(f"podržanie {seconds_text(vm.hold_seconds)}  (+/−)", (x + inner, yb), 13, MUTED, anchor="ra")
        if vm.static_accuracy is not None:
            tr.text(f"Presnosť modelu písmen: {vm.static_accuracy * 100:.1f} %", (x, yb + 22), 13, MUTED)
        if vm.dynamic_accuracy is not None:
            tr.text(f"Presnosť modelu pohybov: {vm.dynamic_accuracy * 100:.1f} %", (x, yb + 40), 13, MUTED)

    def _practice_box(self, canvas: np.ndarray, vm: ViewModel, x: int, y: int, inner: int) -> int:
        """Ruzovy box precvicovania: zadany znak, napoveda a uspesnost. Vrati y pod boxom."""
        tr, p = self.tr, vm.practice
        hint = tr.wrap(p.hint, 14, inner - 28)[:3]
        h = 104 + 19 * len(hint) + (22 if p.last_result is not None else 0)
        rounded_rect(canvas, x, y, inner, h, 16, PINK_SOFT)
        tr.text("Ukážte znak", (x + 14, y + 12), 14, MUTED)
        tr.text("N = preskočiť", (x + inner - 14, y + 12), 13, MUTED, anchor="ra")
        tr.text(display_name(p.target), (x + 14, y + 32), 30, PINK_DEEP, True)
        yy = y + 72
        for line in hint:
            tr.text(line, (x + 14, yy), 14, TEXT)
            yy += 19
        yy += 4
        tr.text(f"Úspešnosť {p.correct}/{p.attempts} ({p.accuracy * 100:.0f} %)  ·  séria {p.streak}", (x + 14, yy), 14, TEXT)
        if p.last_result is not None:
            r = p.last_result
            msg = "Správne!" if r.correct else f"Rozpoznané {display_name(r.answer)} – skúste znova"
            tr.text(msg, (x + 14, yy + 22), 14, BLUE_DEEP if r.correct else PINK_DEEP, True)
        return y + h + 16

    # ---------------------------------------------------------------- text
    def _text_card(self, canvas: np.ndarray, vm: ViewModel) -> None:
        """Spodne zaoblene okno s poskladanym textom a kurzorom."""
        tr = self.tr
        card(canvas, TEXT_X, TEXT_Y, TEXT_W, TEXT_H)
        rounded_rect(canvas, TEXT_X + 14, TEXT_Y + 16, 6, TEXT_H - 32, 3, BLUE)
        x = TEXT_X + 36
        tr.text("Text", (x, TEXT_Y + 14), 14, MUTED)
        max_w = TEXT_W - 80
        text = vm.text
        while text and tr.width(text, 30, True) > max_w:
            text = text[1:]
        if text != vm.text:
            text = "…" + text[1:]
        tw = tr.width(text, 30, True) if text else 0
        tr.text(text, (x, TEXT_Y + 34), 30, TEXT, True)
        rounded_rect(canvas, x + tw + 4, TEXT_Y + 38, 4, 32, 2, PINK)  # kurzor
        if vm.practice is not None:
            sub = "V režime precvičovania sa text nezapisuje – P = návrat do prekladu."
        elif vm.last_sentence:
            sub = f"Posledná veta: {vm.last_sentence}"
        else:
            sub = "Rozpoznané písmená sa skladajú sem."
        tr.text(sub, (x, TEXT_Y + TEXT_H - 26), 14, MUTED)


# --------------------------------------------------------------------------- uvodna obrazovka
@dataclass
class Button:
    """Klikatelne tlacidlo v okne OpenCV (obdlznik v suradniciach platna)."""

    name: str
    x: int
    y: int
    w: int
    h: int

    def contains(self, px: int, py: int) -> bool:
        """True, ak bod (px, py) - napr. poloha mysi - lezi na tlacidle."""
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h


def mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    """Zmiesa dve farby (t=0 -> a, t=1 -> b); pouziva sa na zvyraznenie tlacidla pod mysou."""
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


def draw_camera_icon(canvas: np.ndarray, cx: int, cy: int) -> None:
    """Jednoducha ikona kamery v pastelovom kruhu (kreslena tvarmi, bez obrazku)."""
    cv2.circle(canvas, (cx, cy), 48, _bgr(BLUE_SOFT), -1, cv2.LINE_AA)
    rounded_rect(canvas, cx - 30, cy - 18, 60, 40, 9, BLUE_DEEP)  # telo
    rounded_rect(canvas, cx - 12, cy - 26, 24, 12, 4, BLUE_DEEP)  # horny vystupok
    cv2.circle(canvas, (cx, cy + 2), 13, _bgr(WHITE), -1, cv2.LINE_AA)  # objektiv
    cv2.circle(canvas, (cx, cy + 2), 7, _bgr(BLUE), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx + 20, cy - 9), 3, _bgr(PINK), -1, cv2.LINE_AA)  # kontrolka


START_CARD_W = 660


def render_start_screen(ui: "TranslatorUI", hover: Optional[str] = None, error: str = "",
                        busy: bool = False) -> tuple[np.ndarray, list[Button]]:
    """Uvodna obrazovka s otazkou na povolenie kamery.

    Vrati (obraz, tlacidla). Tlacidla: "allow" = Povolit a spustit, "quit" = Ukoncit.
    Kamera sa zapne az po stlaceni "allow" - dovtedy aplikacia ku kamere nepristupuje.
    Vyska karty sa pocita podla obsahu, aby sa chybova sprava neprekryvala s tlacidlami.
    """
    tr = ui.tr
    canvas = np.empty((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    canvas[:] = _bgr(BG)
    ui._brand(canvas)
    pill(canvas, tr, "Vitajte", CANVAS_W - 24, 15, BLUE, align="r")

    # 1) rozlozenie: najprv sa zmeria text, potom sa nakresli karta spravnej vysky
    paragraphs = [(tr.wrap(text, 16, START_CARD_W - 120), color) for text, color in (
        ("ASL prekladač potrebuje vašu webkameru, aby videl vašu ruku a rozpoznal posunky.", TEXT),
        ("Obraz sa spracúva len v tomto počítači – nikam sa neodosiela ani neukladá.", MUTED))]
    error_lines = tr.wrap(error, 14, START_CARD_W - 110)[:5] if error else []
    text_h = sum(24 * len(lines) + 6 for lines, _ in paragraphs)
    error_h = (16 + 20 * len(error_lines) + 14) if error_lines else 0
    bh = 54  # vyska tlacidiel
    card_h = 196 + text_h + error_h + 24 + bh + 32
    x = (CANVAS_W - START_CARD_W) // 2
    y = HEADER_H + max(24, (CANVAS_H - HEADER_H - card_h - 40) // 2)

    # 2) kreslenie
    card(canvas, x, y, START_CARD_W, card_h)
    cx = CANVAS_W // 2
    draw_camera_icon(canvas, cx, y + 78)
    tr.text("Povoliť prístup ku kamere?", (cx, y + 148), 28, TEXT, True, anchor="ma")
    yy = y + 196
    for lines, color in paragraphs:
        for line in lines:
            tr.text(line, (cx, yy), 16, color, anchor="ma")
            yy += 24
        yy += 6
    if error_lines:  # kamera sa nepodarilo otvorit - vysvetlenie a moznost skusit znova
        box_h = 16 + 20 * len(error_lines)
        rounded_rect(canvas, x + 40, yy + 4, START_CARD_W - 80, box_h, 14, PINK_SOFT)
        for i, line in enumerate(error_lines):
            tr.text(line, (cx, yy + 12 + 20 * i), 14, PINK_DEEP, anchor="ma")
        yy += error_h

    # 3) tlacidla pod textom
    gap, allow_w, quit_w = 16, 280, 160
    bx = cx - (allow_w + gap + quit_w) // 2
    by = yy + 24
    buttons = [Button("allow", bx, by, allow_w, bh), Button("quit", bx + allow_w + gap, by, quit_w, bh)]
    allow_label = "Spúšťam kameru…" if busy else ("Skúsiť znova" if error else "Povoliť a spustiť")
    for b, fill, hover_fill, label in ((buttons[0], BLUE, BLUE_DEEP, allow_label),
                                       (buttons[1], PINK_SOFT, PINK, "Ukončiť")):
        color = mix(fill, hover_fill, 0.3) if hover == b.name and not busy else fill
        rounded_rect(canvas, b.x, b.y + 4, b.w, b.h, b.h // 2, SHADOW)
        rounded_rect(canvas, b.x, b.y, b.w, b.h, b.h // 2, color)
        tr.text(label, (b.x + b.w // 2, b.y + b.h // 2), 18, TEXT, True, anchor="mm")

    tr.text("Enter = povoliť a spustiť   ·   Esc = ukončiť", (cx, y + card_h + 26), 14, MUTED, anchor="ma")
    return tr.flush(canvas), buttons
