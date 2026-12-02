"""Slovnik znakov: pismena prstovej abecedy, odporucane slova a ich popisy.

Popisy sluzia v rezime precvicovania ako napoveda pre studentov ASL.
"""

from __future__ import annotations

# Specialne "znaky", ktore neznamenaju pismeno, ale upravu textu.
SPACE = "SPACE"
DELETE = "DEL"
NONE = "NONE"  # trieda "ziadny znak" pre pohybovy model (prechodove pohyby)
SPECIAL_TOKENS = {SPACE, DELETE, NONE}

# Pismena, ktore vyzaduju pohyb - rozpoznava ich sekvencny model.
DYNAMIC_LETTERS = ("J", "Z")
STATIC_LETTERS = tuple(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in DYNAMIC_LETTERS)

LETTER_HINTS: dict[str, str] = {
    "A": "Päsť, palec je priložený z boku k ukazováku.",
    "B": "Prsty vystreté a pri sebe, palec ohnutý cez dlaň.",
    "C": "Ruka zahnutá do tvaru písmena C.",
    "D": "Ukazovák smeruje nahor, ostatné prsty sa končekmi dotýkajú palca.",
    "E": "Prsty ohnuté nadol, palec je zastrčený pod nimi.",
    "F": "Palec a ukazovák tvoria krúžok, ostatné tri prsty sú vystreté.",
    "G": "Ukazovák a palec smerujú vodorovne do strany, ostatné prsty sú zovreté.",
    "H": "Ukazovák a prostredník vystreté vodorovne vedľa seba.",
    "I": "Malíček smeruje nahor, ostatné prsty sú v pästi.",
    "J": "Tvar písmena I – malíčkom nakreslite do vzduchu písmeno J (pohyb).",
    "K": "Ukazovák a prostredník do V, palec sa dotýka prostredníka medzi nimi.",
    "L": "Palec a ukazovák tvoria pravý uhol – písmeno L.",
    "M": "Palec je schovaný pod ukazovákom, prostredníkom a prstenníkom.",
    "N": "Palec je schovaný pod ukazovákom a prostredníkom.",
    "O": "Všetky prsty sa končekmi dotýkajú palca – tvar písmena O.",
    "P": "Ako K, ale ruka je otočená prstami nadol.",
    "Q": "Ako G, ale palec a ukazovák smerujú nadol.",
    "R": "Ukazovák a prostredník sú prekrížené.",
    "S": "Päsť, palec je prekrížený cez prsty spredu.",
    "T": "Palec je vsunutý medzi ukazovák a prostredník v pästi.",
    "U": "Ukazovák a prostredník smerujú nahor tesne pri sebe.",
    "V": "Ukazovák a prostredník roztiahnuté do písmena V.",
    "W": "Ukazovák, prostredník a prstenník roztiahnuté – písmeno W.",
    "X": "Ukazovák ohnutý do háčika, ostatné prsty sú v pästi.",
    "Y": "Palec a malíček vystreté, ostatné prsty zovreté.",
    "Z": "Ukazovákom nakreslite do vzduchu písmeno Z (pohyb).",
}

# Odporucana slovna zasoba pre pohybovy model (glosa ASL -> slovensky vyznam, popis).
# Model pozna len tie slova, ktore si nahrate nastrojom `collect`.
WORDS: dict[str, tuple[str, str]] = {
    "HELLO": ("ahoj", "Plochá ruka od spánku/čela smerom von, ako pozdrav salutovaním."),
    "THANK-YOU": ("ďakujem", "Končeky prstov plochej ruky od brady smerom dopredu."),
    "YES": ("áno", "Päsť (tvar S) kýva hore-dole ako hlava pri prikyvovaní."),
    "NO": ("nie", "Ukazovák a prostredník sa rýchlo zatvoria na palec."),
    "PLEASE": ("prosím", "Plochá dlaň krúži na hrudi."),
    "SORRY": ("prepáč", "Päsť (tvar A) krúži na hrudi."),
    "HELP": ("pomoc", "Päsť s palcom hore položená na dlani druhej ruky, obe sa zdvihnú."),
    "I-LOVE-YOU": ("ľúbim ťa", "Palec, ukazovák a malíček vystreté (môže byť aj statický znak)."),
}


def hint_for(label: str) -> str:
    """Vrati napovedu k znaku (pismeno alebo slovo)."""
    if label in LETTER_HINTS:
        return LETTER_HINTS[label]
    if label in WORDS:
        return WORDS[label][1]
    if label == SPACE:
        return "Medzera – ukončí aktuálne slovo."
    if label == DELETE:
        return "Zmaže posledné písmeno."
    return ""


def display_name(label: str) -> str:
    """Pekny nazov znaku pre pouzivatelske rozhranie."""
    if label in WORDS:
        return f"{label} ({WORDS[label][0]})"
    if label == SPACE:
        return "medzera"
    if label == DELETE:
        return "zmazať"
    return label


def is_word(label: str) -> bool:
    """Slovo = viac ako jeden znak a nejde o specialny token."""
    return len(label) > 1 and label not in SPECIAL_TOKENS
