import pytest

from asl_translator.practice import PracticeSession
from asl_translator.signs import LETTER_HINTS, STATIC_LETTERS, WORDS, display_name, hint_for


def test_practice_scoring_and_next_target():
    """Precvicovanie pocita pokusy, uspesnost a serie a po spravnej odpovedi zada novy znak."""
    s = PracticeSession(["A", "B", "C", "SPACE"], seed=1)
    assert s.target in {"A", "B", "C"}  # specialne znaky sa neprecvicuju
    first = s.target
    wrong = next(x for x in "ABC" if x != first)
    r = s.submit(wrong)
    assert not r.correct and s.target == first and s.streak == 0
    r = s.submit(first)
    assert r.correct and s.target != first
    assert (s.attempts, s.correct, s.best_streak) == (2, 1, 1)
    assert s.accuracy == 0.5
    assert s.hint


def test_practice_requires_labels():
    """Bez znakov na precvicovanie sa relacia nevytvori."""
    with pytest.raises(ValueError):
        PracticeSession(["SPACE", "DEL"])


def test_every_letter_has_hint():
    """Kazde pismeno aj slovo ma napovedu a J, Z su medzi pohybovymi znakmi."""
    assert set(LETTER_HINTS) == set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert "J" not in STATIC_LETTERS and "Z" not in STATIC_LETTERS
    assert all(hint_for(w) for w in WORDS)
    assert display_name("HELLO") == "HELLO (ahoj)"
