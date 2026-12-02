# ASL prekladač – rozpoznávanie amerického posunkového jazyka v reálnom čase

Aplikácia v jazyku **Python**, ktorá z obrazu webkamery rozpoznáva znaky
amerického posunkového jazyka (ASL) a zobrazuje ich ako text. Má fungovať ako
interaktívna edukačná pomôcka pre študentov a samoukov ASL – nie ako náhrada
tlmočníka.

```
kamera → predspracovanie obrazu → extrakcia kľúčových bodov ruky → klasifikácia → zobrazenie výsledku
(OpenCV)        (OpenCV)             (MediaPipe Hand Landmarker)     (PyTorch)       (OpenCV + Pillow)
```

![Úvodná obrazovka – povolenie kamery](docs/0_povolenie_kamery.png)

![Preklad – rozpoznané písmeno L s istotou 95 %](docs/1_preklad.png)

| Precvičovanie | Bez ruky v zábere |
|---|---|
| ![Režim precvičovania](docs/2_precvicovanie.png) | ![Návod, keď ruka nie je v zábere](docs/3_bez_ruky.png) |

*Snímky sú z reálnej aplikácie (MediaPipe + priložený model); vstupom boli fotky
z testovacieho datasetu ASL Alphabet Test vložené do širokouhlého záberu.*

**Logo:** vložte obrázok ako `assets/logo.png` – zobrazí sa vľavo v hornej lište
(kým chýba, je tam ružový zástupný štvorček).

## Funkcie

| Plánovaná funkcia (z dokumentácie) | Ako je riešená |
|---|---|
| Živý prenos kamery s nakreslenou rukou | 21 kľúčových bodov a „kostra“ ruky sa kreslia priamo do obrazu |
| Rozpoznanie abecedy (prstové písmo) | statické písmená A–Y (bez J) – viacvrstvový perceptrón (MLP) |
| Písmená s pohybom J a Z | sekvenčný model (GRU) nad posledným ~1 s pohybu |
| Rozpoznanie určitých slov | ten istý sekvenčný model – slová ako HELLO, THANK-YOU, YES … si nahráte sami |
| Kombinácia znakov do slov a viet | písmená sa skladajú do slova, medzera/ruka mimo záberu ukončí slovo, Enter uloží vetu do histórie |
| Zobrazovanie presnosti výsledkov | istota rozpoznania v %, dve ďalšie najpravdepodobnejšie možnosti a presnosť modelov na validačných dátach |
| Edukačná pomôcka | režim **precvičovania**: aplikácia zadá znak, ukáže nápovedu, ako ho ukázať, a počíta úspešnosť |

Ďalej: funguje pravou aj ľavou rukou, voliteľné zosvetlenie obrazu pri zlom
osvetlení (CLAHE) a vstup z videosúboru namiesto kamery.

## Inštalácia

Potrebný je Python 3.10 alebo novší a webkamera. Odporúčané prostredie je
**Visual Studio Code** s rozšírením Python (v projekte je pripravená
konfigurácia `.vscode/`).

```bash
python -m venv .venv
```

Windows: `.venv\Scripts\activate`, macOS/Linux:

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Model MediaPipe Hand Landmarker (~8 MB) sa pri prvom spustení stiahne sám do `models/`.

## Úprava vo VS Code

1. Rozbaľte projekt a vo VS Code zvoľte **File → Open Folder…** a priečinok projektu.
   VS Code ponúkne odporúčané rozšírenia (Python) – nainštalujte ich.
2. Terminál (**Terminal → New Terminal**):

   ```bash
   python -m venv .venv
   ```

   Windows: `.venv\Scripts\activate`, macOS/Linux: `source .venv/bin/activate`

   ```bash
   pip install -r requirements.txt
   ```

3. **Ctrl+Shift+P → Python: Select Interpreter** → `.venv`.
4. Spustenie: panel **Run and Debug** (Ctrl+Shift+D) → „ASL prekladač“ → F5
   (dajú sa nastaviť aj body prerušenia). Testy: panel **Testing**.
5. Zmeny sa nahrávajú na GitHub cez panel **Source Control** (Commit → Sync) –
   po nahraní do `main` GitHub sám zostaví nový `.exe` (záložka Releases).

Hlavný kód je v `asl_translator/app.py` (funkcia `run`), nastavenia v
`asl_translator/config.py`, vzhľad v `asl_translator/ui.py`.

## Ako to spustiť

V projekte je už **natrénovaný model písmen** (`models/static_model.npz`), takže
prekladač stačí spustiť (krok 4). Kroky 1–3 sú na pretrénovanie alebo rozšírenie
modelu – z verejného datasetu alebo z vlastných nahrávok.

### Priložený model a jeho presnosť

Natrénovaný na datasete Kaggle *ASL Alphabet* (61 768 obrázkov, na ktorých
MediaPipe našiel ruku; 24 písmen bez J a Z + SPACE a DEL).

| Meranie | Výsledok |
|---|---|
| Validačné dáta (20 % z toho istého datasetu) | 98,1 % |
| **Nezávislý test** – dataset *ASL Alphabet Test* (iní ľudia, iné pozadia, 736 obrázkov) | **91,0 %** |
| Správny znak medzi 3 najpravdepodobnejšími (nezávislý test) | 97,4 % |

Číslo z nezávislého testu je realistickejšie – obrázky v trénovacom datasete
sú snímky z videa jedného človeka, takže validačné dáta sú trénovacím veľmi
podobné. Najslabšie písmená: **N** (zamieňa sa s M – líšia sa len počtom
prstov nad palcom) a **V** (zamieňa sa s K). Pohybový model (J, Z, slová)
priložený nie je – treba si ho nahrať (krok 3).

### 1. Dáta pre písmená (vyberte jednu možnosť, alebo obe)

**A) Dataset Kaggle „ASL Alphabet“** (87 000 obrázkov, 29 tried). Stiahnite ho
z kaggle.com (dataset *grassknoted/asl-alphabet*), rozbaľte do `data/raw/`
a spracujte:

```bash
python -m asl_translator extract data/raw/asl_alphabet_train/asl_alphabet_train --limit 1500
```

Na obrázky sa spustí MediaPipe a do `data/static_landmarks.csv` sa uložia len
súradnice bodov. Triedy J a Z sa predvolene vynechajú (vyžadujú pohyb),
trieda *nothing* tiež (nie je na nej ruka).

**B) Vlastné nahrávky z webkamery** – presnejšie pre vašu kameru a ruku:

```bash
python -m asl_translator collect --mode static --labels A-I K-Y --samples 300
```

Ukážte znak, stlačte **medzeru** a jemne hýbte rukou (rôzne natočenie,
vzdialenosť). Po dosiahnutí počtu vzoriek sa prejde na ďalší znak. **N/B** =
ďalší/predchádzajúci znak, **Q** = koniec. Takto sa dajú pridať aj ďalšie
statické znaky, napr. `--labels I-LOVE-YOU SPACE DEL`.

### 2. Trénovanie modelu písmen

```bash
python -m asl_translator train-static
```

Vypíše sa priebeh učenia, presnosť na validačných dátach (20 % vzoriek,
ktoré model pri učení nevidí), najslabšie písmená a najčastejšie zámeny.
Model sa uloží do `models/static_model.npz`, metriky do
`models/static_model.metrics.json` a graf učenia do `models/static_model.png`.

Presnosť na nezávislých dátach (napr. Kaggle *danrasband/asl-alphabet-test*,
spracovaný príkazom `extract … --out data/test_landmarks.csv`):

```bash
python -m asl_translator evaluate data/test_landmarks.csv
```

### 3. Pohybové znaky J, Z a slová (voliteľné)

```bash
python -m asl_translator collect --mode dynamic --labels J Z HELLO THANK-YOU YES NO NONE --samples 30
```

Po stlačení medzery sa klipy (1,5 s) nahrávajú za sebou: *pripravte sa →
NAHRÁVAM → pauza*. Trieda **NONE** sú „žiadne znaky“ – bežné pohyby rukou,
prechody medzi písmenami; model sa vďaka nej naučí, kedy nemá nič rozpoznať.

```bash
python -m asl_translator train-dynamic
```

### 4. Spustenie prekladača

```bash
python -m asl_translator
```

Ďalšie možnosti: `--practice` (rovno režim precvičovania), `--light`
(zosvetlenie), `--camera 1` (iná kamera) alebo `--camera video.mp4`.
Stav dát a modelov vypíše `python -m asl_translator info`.

Po spustení sa zobrazí **úvodná obrazovka s otázkou na povolenie kamery**. Kamera
sa zapne až po kliknutí na **Povoliť a spustiť** (alebo Enter); **Ukončiť** (Esc)
aplikáciu zavrie bez prístupu ku kamere. Ak sa kamera nedá otvoriť (používa ju
iná aplikácia alebo je prístup zakázaný v nastaveniach Windows), obrazovka to
vysvetlí a ponúkne **Skúsiť znova**. Pri vstupe z videosúboru sa otázka nezobrazuje.

### Ovládanie

| Kláves | Akcia |
|---|---|
| Medzera | ukončí slovo (medzera) |
| Backspace | zmaže posledné písmeno |
| Enter | uloží vetu do histórie (`data/history.txt`) a skopíruje ju do schránky |
| C | vymaže text |
| + / − | predĺži / skráti čas podržania znaku (po 0,5 s, rozsah 0,5–6 s) |
| P | prepne režim precvičovania |
| N | v precvičovaní preskočí na ďalší znak |
| L | zapne/vypne zosvetlenie obrazu |
| H | skryje/zobrazí kostru ruky |
| Q / Esc | koniec |

Písmeno sa zapíše, keď ho držíte stabilne **2,5 s** – ružový pruh ukazuje postup
a vedľa neho je zostávajúci čas („ešte 1,3 s“). Čas sa dá meniť klávesmi + a −,
predvolená hodnota je v `config.py` (`hold_seconds`). Krátke zachvenie ruky
(do 0,4 s) odpočet nevynuluje. Zdvojené písmeno (napr. LL) = držte znak ešte
raz tak dlho + 1 s, alebo na chvíľu stiahnite ruku. Keď ruka zmizne zo záberu
na 1,5 s, slovo sa ukončí automaticky.

## Architektúra

Každý krok linky je samostatný modul, ktorý sa dá nezávisle testovať a vymeniť
(linka dostáva moduly zvonka – v testoch sa napr. MediaPipe nahrádza falošným
detektorom). Podrobnosti: [docs/architektura.md](docs/architektura.md),
prehľad zmien vo vývoji: [docs/vyvoj.md](docs/vyvoj.md).

| Modul | Úloha |
|---|---|
| `camera.py` | zachytávanie obrazu z kamery / videa (OpenCV) |
| `preprocessing.py` | zmena veľkosti, zrkadlenie, BGR→RGB, voliteľne zosvetlenie a odšumenie |
| `landmarks.py` | MediaPipe Hand Landmarker – 21 kľúčových bodov ruky |
| `features.py` | normalizácia bodov na vektor príznakov (poloha, veľkosť, ľavá/pravá ruka) |
| `models.py` | neurónové siete: `StaticMLP` (perceptrón), `SequenceGRU` (sekvenčný model) |
| `classifier.py` | načítanie predtrénovaných modelov a predikcia s istotou |
| `recognizer.py` | rozpoznávanie v čase: vyhladenie, podržanie znaku, detekcia pohybu |
| `text_builder.py` | skladanie znakov do slov a viet, história |
| `practice.py` | režim precvičovania |
| `ui.py` | vykreslenie okna |
| `pipeline.py` | spojenie krokov do linky |
| `app.py`, `cli.py` | aplikácia a príkazový riadok |
| `collect.py`, `extract.py`, `dataset.py`, `training.py` | zber dát a trénovanie |

## Spustiteľný súbor

Aplikáciu sa dá zabaliť do jedného spustiteľného súboru, ktorý nepotrebuje
nainštalovaný Python. Súbor sa musí zostaviť na tom operačnom systéme, pre ktorý
je určený (.exe sa zostavuje na Windows).

- **Windows bez inštalácie:** GitHub ho zostaví sám (`.github/workflows/build-windows.yml`)
  po každom nahraní do vetvy `main` – hotový `ASL-prekladac.exe` je v záložke
  **Releases** (alebo Actions → posledný beh → Artifacts).
- **Windows lokálne:** dvojklik na `build_exe.bat` → `dist\ASL-prekladac.exe`
- **macOS / Linux:** `./build_exe.sh` → `dist/ASL-prekladac.app` / `dist/ASL-prekladac`

Skript si vytvorí vlastné prostredie `.venv-build`, nainštaluje knižnice
z `requirements-build.txt` (bez PyTorch) a spustí PyInstaller
s konfiguráciou `packaging/asl_translator.spec`. Súbor má približne 180 MB.

- Dvojklik spustí prekladač; prípadná chyba (napr. kamera sa nedá otvoriť) sa ukáže v okne.
- Funguje aj z príkazového riadku: `ASL-prekladac --practice`, `ASL-prekladac collect …`, `ASL-prekladac info`.
- Logo a modely sa dajú vymeniť bez nového zostavenia: priečinky `assets/` (`logo.png`)
  a `models/` položené vedľa spustiteľného súboru majú prednosť pred zabalenými.
- Nahrávky a história viet sa ukladajú do priečinka `data/` vedľa spustiteľného súboru.
- Trénovanie (`train-static`, `train-dynamic`, `evaluate`) v spustiteľnom súbore nie je,
  potrebuje PyTorch – spúšťa sa zo zdrojového kódu.

Preklad počíta neurónové siete v čistom NumPy (`inference.py`), preto aplikácia
PyTorch nepotrebuje; test `tests/test_inference.py` overuje, že výsledky sú
rovnaké ako v PyTorch.

## Testy

```bash
python -m pytest
```

Testy (54) bežia bez kamery aj bez datasetu: používajú syntetické ruky
(rôzne kombinácie vystretých prstov, pohybové dráhy J a Z) a overujú
príznaky, trénovanie, rozpoznávač, skladanie textu, nahrávanie dát, UI aj
celú linku.

## Obmedzenia

- Sleduje sa len jedna ruka a len manuálne znaky – mimika a gramatika ASL sa
  nevyhodnocujú, ide o rozpoznávanie znakov, nie o úplný preklad.
- Presnosť závisí od osvetlenia, viditeľnosti ruky a od množstva a kvality
  trénovacích dát; vlastné nahrávky z vlastnej kamery výrazne pomáhajú.
- Slovná zásoba je obmedzená na slová, ktoré si nahráte.

## Pôvod projektu

Projekt vychádza z [manavkheni1/asl-translator](https://github.com/manavkheni1/asl-translator)
(„Gestura“) a je prepracovaný podľa dokumentácie ročníkového projektu:

- webová aplikácia (Next.js + FastAPI server) → jedna **desktopová aplikácia v Pythone**,
  všetko beží lokálne, obraz z kamery neopúšťa počítač;
- LSTM so sekvenciou dĺžky 1 → **MLP pre statické znaky** a **sekvenčný model GRU**
  pre J, Z a slová (pôvodný projekt pohyb nerozpoznával);
- normalizácia aj podľa veľkosti ruky a zrkadlenie ľavej ruky;
- nové: skladanie slov a viet s automatickou medzerou, režim precvičovania
  s nápovedami, zber vlastných dát z webkamery, presnosť modelov priamo v aplikácii;
- natrénované váhy pôvodného projektu sa nepreberajú – priložený model je natrénovaný
  nanovo touto aplikáciou a otestovaný aj na nezávislom datasete.

## Zdroje

WHO (who.int), WFD, MediaPipe Hand Landmarker (ai.google.dev), OpenCV (opencv.org),
Python (python.org), NIDCD (nidcd.nih.gov), datasety Kaggle *grassknoted/asl-alphabet*
(trénovanie) a *danrasband/asl-alphabet-test* (nezávislý test) – pred zverejnením
modelu si overte ich licenčné podmienky na kaggle.com.
