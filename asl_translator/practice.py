"""Rezim precvicovania - aplikacia ako interaktivna edukacna pomocka pre studentov ASL.

Aplikacia zada znak, zobrazi napovedu, ako ho ukazat, a vyhodnoti pokus.
Pocita uspesnost, aby student videl svoj pokrok.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional, Sequence

from asl_translator.signs import SPECIAL_TOKENS, hint_for


@dataclass
class PracticeResult:
    target: str
    answer: str
    correct: bool


@dataclass
class PracticeSession:
    labels: Sequence[str]
    seed: Optional[int] = None
    target: str = ""
    attempts: int = 0
    correct: int = 0
    streak: int = 0
    best_streak: int = 0
    last_result: Optional[PracticeResult] = None
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Odfiltruje specialne znaky, pripravi generator nahody a zada prvy znak."""
        self.labels = [label for label in self.labels if label not in SPECIAL_TOKENS]
        if not self.labels:
            raise ValueError("Na precvičovanie je potrebný natrénovaný model s aspoň jedným znakom.")
        self._rng = random.Random(self.seed)
        self.next_target()

    @property
    def hint(self) -> str:
        """Napoveda, ako ukazat zadany znak."""
        return hint_for(self.target)

    @property
    def accuracy(self) -> float:
        """Uspesnost studenta (spravne pokusy / vsetky pokusy)."""
        return self.correct / self.attempts if self.attempts else 0.0

    def next_target(self) -> str:
        """Nahodne vyberie dalsi znak na precvicovanie (iny ako aktualny)."""
        choices = [label for label in self.labels if label != self.target] or list(self.labels)
        self.target = self._rng.choice(choices)
        return self.target

    def submit(self, answer: str) -> PracticeResult:
        """Vyhodnoti rozpoznany znak. Pri spravnej odpovedi sa zada dalsi znak."""
        result = PracticeResult(self.target, answer, answer == self.target)
        self.attempts += 1
        if result.correct:
            self.correct += 1
            self.streak += 1
            self.best_streak = max(self.best_streak, self.streak)
            self.next_target()
        else:
            self.streak = 0
        self.last_result = result
        return result
