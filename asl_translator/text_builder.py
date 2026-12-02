"""Skladanie rozpoznanych znakov do slov a viet."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

from asl_translator.config import TextConfig
from asl_translator.signs import DELETE, NONE, SPACE, is_word


class SentenceBuilder:
    """Pismena sa skladaju do aktualneho slova, cele slova (HELLO...) sa pridavaju naraz.

    Slovo sa ukonci znakom SPACE, klavesou medzera alebo automaticky,
    ked ruka zmizne zo zaberu na dlhsie ako `auto_space_seconds`.
    """

    def __init__(self, config: Optional[TextConfig] = None):
        """Pripravi prazdny text, historiu viet a nastavenia automatickej medzery."""
        self.config = config or TextConfig()
        self.words: list[str] = []
        self.current: str = ""
        self.history: list[str] = []
        self._hand_absent_since: Optional[float] = None

    # ------------------------------------------------------------------ text
    @property
    def text(self) -> str:
        """Cely aktualny text: hotove slova + rozpisane slovo."""
        parts = self.words + ([self.current] if self.current else [])
        return " ".join(parts)

    def add(self, token: str) -> None:
        """Prida rozpoznany znak: pismeno, cele slovo, medzeru alebo zmazanie."""
        if token == NONE:
            return
        if token == SPACE:
            self.finish_word()
        elif token == DELETE:
            self.backspace()
        elif is_word(token):
            self.finish_word()
            self.words.append(token.replace("-", " "))
        else:
            self.current += token

    def finish_word(self) -> None:
        """Ukonci rozpisane slovo (ako medzera)."""
        if self.current:
            self.words.append(self.current)
            self.current = ""

    def backspace(self) -> None:
        """Zmaze posledne pismeno; ak je slovo prazdne, vrati sa do predchadzajuceho slova."""
        if self.current:
            self.current = self.current[:-1]
        elif self.words:
            # Posledne slovo sa vrati do uprav a zmaze sa z neho jedno pismeno.
            self.current = self.words.pop()[:-1]

    def clear(self) -> None:
        """Vymaze cely aktualny text (historia viet zostane)."""
        self.words.clear()
        self.current = ""

    def finish_sentence(self, history_path: Optional[Path] = None) -> Optional[str]:
        """Ulozi vetu do historie (a volitelne do suboru) a zacne novu."""
        self.finish_word()
        sentence = self.text.strip()
        self.clear()
        if not sentence:
            return None
        self.history.append(sentence)
        if history_path is not None:
            history_path = Path(history_path)
            history_path.parent.mkdir(parents=True, exist_ok=True)
            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}\t{sentence}\n")
        return sentence

    # ------------------------------------------------------------------ cas
    def tick(self, hand_present: bool, now: float) -> None:
        """Vola sa kazdu snimku - automaticky ukonci slovo, ked ruka chvilu chyba."""
        if hand_present:
            self._hand_absent_since = None
            return
        if self._hand_absent_since is None:
            self._hand_absent_since = now
        elif self.current and now - self._hand_absent_since >= self.config.auto_space_seconds:
            self.finish_word()
