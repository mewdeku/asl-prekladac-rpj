from asl_translator.text_builder import SentenceBuilder


def test_letters_and_words():
    """Pismena sa skladaju do slov, cele slova sa pridaju naraz."""
    b = SentenceBuilder()
    for t in ["H", "I", "SPACE", "HELLO", "A", "B"]:
        b.add(t)
    assert b.text == "HI HELLO AB"


def test_multi_part_word_gloss():
    """Glosa THANK-YOU sa zobrazi ako dve slova."""
    b = SentenceBuilder()
    b.add("THANK-YOU")
    assert b.text == "THANK YOU"


def test_delete_and_backspace_into_previous_word():
    """Zmazanie pokracuje aj do predchadzajuceho slova; NONE text nezmeni."""
    b = SentenceBuilder()
    for t in ["A", "B", "SPACE", "C", "DEL", "DEL"]:
        b.add(t)
    assert b.text == "A"
    b.add("NONE")
    assert b.text == "A"


def test_auto_space_after_hand_disappears():
    """Ked ruka zmizne na viac ako 1,5 s, slovo sa ukonci."""
    b = SentenceBuilder()
    b.add("A")
    b.tick(False, 0.0)
    b.tick(False, 1.0)
    assert b.current == "A"
    b.tick(False, 2.0)
    assert b.current == "" and b.words == ["A"]
    b.add("B")
    assert b.text == "A B"


def test_finish_sentence_writes_history(tmp_path):
    """Enter ulozi vetu do historie aj do suboru a zacne novu."""
    b = SentenceBuilder()
    for t in "ASL":
        b.add(t)
    path = tmp_path / "history.txt"
    assert b.finish_sentence(path) == "ASL"
    assert b.text == "" and b.history == ["ASL"]
    assert path.read_text(encoding="utf-8").strip().endswith("\tASL")
    assert b.finish_sentence(path) is None
