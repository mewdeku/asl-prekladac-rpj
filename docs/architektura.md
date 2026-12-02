# Architektúra aplikácie

## Dátová linka

```
┌────────┐   ┌──────────────────┐   ┌──────────────────────┐   ┌──────────────┐   ┌────────────┐
│ kamera │ → │ predspracovanie  │ → │ kľúčové body ruky    │ → │ klasifikácia │ → │ zobrazenie │
│ OpenCV │   │ resize, zrkadlo, │   │ MediaPipe Hand       │   │ MLP / GRU    │   │ OpenCV +   │
│        │   │ BGR→RGB, CLAHE   │   │ Landmarker (21 bodov)│   │ + rozpoznávač│   │ Pillow     │
└────────┘   └──────────────────┘   └──────────────────────┘   └──────────────┘   └────────────┘
 camera.py     preprocessing.py         landmarks.py            classifier.py       ui.py
                                        features.py             recognizer.py
                                                                text_builder.py
```

`TranslatorPipeline` (pipeline.py) dostane predspracovanie, detektor a rozpoznávač
ako parametre. Detektor je len rozhranie s metódou `detect(frame_rgb, timestamp_ms)`,
takže sa dá nahradiť (v testoch `ScriptedDetector`, v budúcnosti napr. iný model).

## Kľúčové body a príznaky

MediaPipe vráti 21 bodov (x, y v rozsahu 0–1 vzhľadom na šírku/výšku obrazu, z = hĺbka).
Aby mali všetky osi rovnakú mierku, x a z sa násobia pomerom šírka/výška.

**Statický príznak (63 čísel):** body mínus zápästie, delené vzdialenosťou zápästie →
kĺb prostredníka. Ľavá ruka sa zrkadlovo prevráti (x → −x). Výsledok nezávisí od polohy
ruky v obraze, od vzdialenosti od kamery, od pozadia ani od toho, ktorou rukou sa ukazuje.

**Pohybový príznak (66 čísel na snímku):** statický príznak + poloha zápästia voči začiatku
pohybu (v jednotkách veľkosti ruky). Sekvencia sa lineárne prevzorkuje na 24 snímok.

## Modely

| | StaticMLP | SequenceGRU |
|---|---|---|
| Vstup | 63 | 24 × 66 |
| Vrstvy | 63 → 256 → 128 → triedy (BatchNorm, ReLU, Dropout 0,3) | LayerNorm → GRU 2×128 → Dropout → triedy |
| Znaky | písmená bez pohybu, voliteľne ďalšie statické znaky | J, Z, slová, NONE |

Trénovanie: AdamW, kosínusový pokles rýchlosti učenia, label smoothing 0,05, stratifikované
rozdelenie 80/20, augmentácia (náhodné natočenie ±12°, mierka ±10 %, šum; pri klipoch aj
orezanie začiatku/konca), uloží sa najlepšia epocha (presnosť, pri zhode nižšia
validačná chyba). Model sa ukladá ako `.npz` (váhy + metadáta v JSON: architektúra, mená
tried, presnosť) a načítava sa s `allow_pickle=False`, takže súbor nemôže spustiť cudzí kód.
Pri preklade sa siete počítajú v čistom NumPy (`inference.py`) – PyTorch je potrebný len
na trénovanie.

## Rozpoznávanie v čase (recognizer.py)

1. **Pohyb:** pre každú snímku sa počíta posun zápästia a končekov ukazováka a malíčka
   (v jednotkách veľkosti ruky); drobné chvenie pod 0,015 sa ignoruje.
2. **Pohybový znak:** keď súčet pohybu v okne (≤ 30 snímok) prekročí 1,2 a ruka sa zastaví,
   okno sa pošle modelu GRU. Pri istote ≥ 75 % a triede ≠ NONE sa znak zapíše; potom
   nasleduje 1 s pauza.
3. **Statický znak:** pravdepodobnosti sa priemerujú cez 5 snímok. Ak je istota ≥ 70 %,
   ruka stojí a rovnaký znak vydrží 2,5 s (nastaviteľné klávesmi +/−), zapíše sa. Výpadok kratší
   ako 0,4 s (zachvenie ruky) odpočet nevynuluje. Počas pohybu sa nič nezapisuje.

Všetky prahy sú v `config.py` (`RecognizerConfig`).

## Prepojenie s teoretickou časťou

| Dokumentácia | Kód |
|---|---|
| Fázy vývoja – analýza, návrh, implementácia, testovanie | moduly podľa linky, testy v `tests/` |
| Dátová linka, nezávisle testovateľné a vymeniteľné moduly | `pipeline.py`, rozhranie `Detector` |
| Digitálny obraz, BGR vs. RGB, predspracovanie | `preprocessing.py` |
| OpenCV – zachytávanie, predspracovanie, zobrazenie | `camera.py`, `preprocessing.py`, `ui.py` |
| MediaPipe – detekcia dlane + 21 landmarkov, vektor nezávislý od pozadia | `landmarks.py`, `features.py` |
| Strojové učenie – model z dát namiesto pravidiel | `training.py` |
| Viacvrstvový perceptrón pre statické znaky | `models.StaticMLP` |
| Sekvenčný model pre dynamické znaky (J, Z) | `models.SequenceGRU` |
| Prstová abeceda, J a Z vyžadujú pohyb | `signs.py` – `STATIC_LETTERS`, `DYNAMIC_LETTERS` |
| Obmedzená slovná zásoba | `signs.WORDS`, trieda NONE |
| Obmedzenia – osvetlenie, viditeľnosť rúk | zosvetlenie CLAHE, upozornenie „Ukážte ruku“ |
| Edukačná pomôcka | `practice.py` |
| VS Code, Git | `.vscode/`, `.gitignore` |
