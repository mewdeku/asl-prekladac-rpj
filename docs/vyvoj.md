# Záznam o vývoji

Prehľad zmien v aplikácii – čo sa zmenilo, prečo a kde v kóde to nájsť.
Podrobné vysvetlenie je aj priamo v kóde: každá funkcia má pod hlavičkou
komentár (bez diakritiky) a dôležité rozhodnutia sú okomentované v mieste,
kde sa robia.

## 2.1.0 – povolenie kamery a dlhší čas zapisovania

**Úvodná obrazovka s povolením kamery** (`ui.render_start_screen`, `app.open_camera_with_consent`)
- Aplikácia sa pri spustení najprv opýta, či smie použiť kameru; kamera sa zapne až po
  kliknutí na *Povoliť a spustiť* (alebo Enter). *Ukončiť* (Esc) zavrie aplikáciu bez prístupu ku kamere.
- Ak sa kamera nedá otvoriť alebo neposiela obraz (Windows pri zakázanom prístupe kameru
  niekedy „otvorí“, ale snímky neprichádzajú), obrazovka vysvetlí, kde to vo Windows povoliť,
  a ponúkne *Skúsiť znova*.
- Tlačidlá reagujú na myš (`Button.contains`, `ask_camera_in_window`) – OpenCV nemá vlastné
  tlačidlá, preto sa kreslia ako obdĺžniky a klik sa vyhodnocuje podľa polohy myši.
- Pri vstupe z videosúboru sa otázka nezobrazuje (automatické testy na GitHube by inak čakali).

**Dlhší čas na zapísanie písmena** (`config.RecognizerConfig`, `recognizer.SignRecognizer.update`)
- Písmeno sa zapíše po 2,5 s držania (predtým 0,6 s) – používateľ má čas skontrolovať znak.
- Čas sa dá meniť klávesmi + a − (po 0,5 s, rozsah 0,5–6 s) – `app.adjust_hold`.
- Panel ukazuje zostávajúci čas („ešte 1,3 s“) a aktuálne nastavenie.
- Pri dlhom držaní by krátke zachvenie ruky vynulovalo odpočet, preto výpadok kratší
  ako 0,4 s (`hold_grace_seconds`) odpočet nevynuluje.
- Zdvojené písmeno: čas podržania + 1 s (`repeat_extra_seconds`).

**Testy:** `tests/test_app.py` (úvodná obrazovka, súhlas s kamerou, čas podržania),
nové testy v `tests/test_recognizer.py`. Spolu 54 testov.

## 2.0.x – spustiteľný súbor pre Windows

- Preklad počíta neurónové siete v čistom NumPy (`inference.py`), PyTorch je potrebný len
  na trénovanie. Spustiteľný súbor má vďaka tomu ~125 MB namiesto niekoľkých GB.
  Test `tests/test_inference.py` overuje, že výsledky sú rovnaké ako v PyTorch.
- Model sa ukladá ako `.npz` (váhy + metadáta), načítava sa bez spúšťania kódu.
- Zostavenie cez PyInstaller (`packaging/asl_translator.spec`, `build_exe.bat`) a automaticky
  na GitHube (`.github/workflows/build-windows.yml`) – výsledok je v záložke Releases.
- Cesty pre spustiteľný súbor (`config.resource`): logo a modely vedľa .exe majú prednosť,
  dáta sa ukladajú vedľa .exe.
- Oprava: konzola Windows (kódovanie cp1252) padala na slovenskej diakritike – výstup sa
  prepína na UTF-8 (`cli._utf8_console`).
- Spúšťač (`packaging/launcher.py`) zobrazí chybu v okne a zapíše ju do `ASL-prekladac-chyba.log`.

## 2.0.0 – nová verzia podľa dokumentácie

- Prepracovanie pôvodného projektu (web Next.js + FastAPI) na desktopovú aplikáciu v Pythone
  s dátovou linkou kamera → predspracovanie → MediaPipe → klasifikácia → zobrazenie.
- Statické písmená: viacvrstvový perceptrón; J, Z a slová: sekvenčný model GRU.
- Model písmen natrénovaný na datasete Kaggle ASL Alphabet: validácia 98,1 %,
  nezávislý test 91,0 % (najslabšie N a V).
- Skladanie slov a viet, režim precvičovania s nápovedami, nahrávanie vlastných dát.
- Pastelové používateľské rozhranie (žltá, ružová, modrá), miesto na logo v hornej lište.
