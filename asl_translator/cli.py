"""Prikazovy riadok:  python -m asl_translator <prikaz>

  run            spusti prekladac (predvoleny prikaz)
  collect        nahra trenovacie data z webkamery
  extract        spracuje obrazkovy dataset (napr. Kaggle ASL Alphabet) na klucove body
  train-static   natrenuje model pismen (viacvrstvovy perceptron)
  train-dynamic  natrenuje model pohybovych znakov (sekvencny model GRU)
  evaluate       zmeria presnost modelu pismen na nezavislych testovacich datach
  info           vypise stav dat a modelov
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from asl_translator import config
from asl_translator.signs import DYNAMIC_LETTERS, STATIC_LETTERS


def _source(value: str):
    """Prevedie argument --camera na cislo kamery alebo ponecha cestu k videu."""
    return int(value) if value.isdigit() else value


def _labels(values: Sequence[str]) -> list[str]:
    """Umozni zapis "A-I" ako rozsah pismen."""
    out: list[str] = []
    for value in values:
        for part in value.split(","):
            part = part.strip().upper()
            if len(part) == 3 and part[1] == "-" and part[0].isalpha() and part[2].isalpha():
                out.extend(chr(c) for c in range(ord(part[0]), ord(part[2]) + 1))
            elif part:
                out.append(part)
    return out


def build_parser() -> argparse.ArgumentParser:
    """Vytvori parser prikazoveho riadku so vsetkymi prikazmi a ich volbami."""
    parser = argparse.ArgumentParser(prog="asl_translator", description="Prekladač amerického posunkového jazyka (ASL)")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="spustí prekladač")
    run.add_argument("--camera", default="0", help="číslo kamery alebo cesta k videu (predvolene 0)")
    run.add_argument("--practice", action="store_true", help="spustí rovno režim precvičovania")
    run.add_argument("--light", action="store_true", help="zapne zosvetlenie obrazu (tmavá miestnosť)")
    run.add_argument("--static-model", type=Path, default=config.STATIC_MODEL_PATH)
    run.add_argument("--dynamic-model", type=Path, default=config.DYNAMIC_MODEL_PATH)

    col = sub.add_parser("collect", help="nahrá trénovacie dáta z webkamery")
    col.add_argument("--mode", choices=("static", "dynamic"), default="static")
    col.add_argument("--labels", nargs="+", default=None,
                     help="znaky na nahratie, napr. A-I K-Y  alebo  J Z HELLO NONE")
    col.add_argument("--samples", type=int, default=None,
                     help="počet vzoriek na znak (predvolene 300 snímok / 30 klipov)")
    col.add_argument("--clip-seconds", type=float, default=1.5)
    col.add_argument("--camera", default="0")

    ext = sub.add_parser("extract", help="spracuje obrázkový dataset na kľúčové body")
    ext.add_argument("images", type=Path, help="priečinok s podpriečinkami A/, B/, …")
    ext.add_argument("--out", type=Path, default=config.STATIC_DATA_PATH)
    ext.add_argument("--limit", type=int, default=None, help="max. počet obrázkov na znak")
    ext.add_argument("--exclude", nargs="*", default=list(DYNAMIC_LETTERS),
                     help="vynechané znaky (predvolene J Z – tie rozpoznáva pohybový model)")
    ext.add_argument("--min-confidence", type=float, default=0.3, help="prah detekcie ruky (predvolene 0.3)")
    ext.add_argument("--workers", type=int, default=None, help="počet paralelných procesov (predvolene všetky jadrá)")

    ts = sub.add_parser("train-static", help="natrénuje model písmen")
    ts.add_argument("--data", type=Path, default=config.STATIC_DATA_PATH)
    ts.add_argument("--out", type=Path, default=config.STATIC_MODEL_PATH)
    ts.add_argument("--epochs", type=int, default=60)
    ts.add_argument("--exclude", nargs="*", default=[])

    td = sub.add_parser("train-dynamic", help="natrénuje model pohybových znakov")
    td.add_argument("--data", type=Path, default=config.DYNAMIC_DATA_DIR)
    td.add_argument("--out", type=Path, default=config.DYNAMIC_MODEL_PATH)
    td.add_argument("--epochs", type=int, default=80)

    ev = sub.add_parser("evaluate", help="zmeria presnosť modelu písmen na iných dátach (CSV z príkazu extract)")
    ev.add_argument("data", type=Path, help="CSV s kľúčovými bodmi testovacích dát")
    ev.add_argument("--model", type=Path, default=config.STATIC_MODEL_PATH)

    sub.add_parser("info", help="vypíše stav dát a modelov")
    return parser


def _info() -> int:
    """Vypise, ci su k dispozicii modely a kolko trenovacich dat je nahratych."""
    from asl_translator.classifier import DynamicSignClassifier, StaticSignClassifier
    from asl_translator.collect import existing_counts

    print(f"Model MediaPipe: {'OK' if config.HAND_LANDMARKER_PATH.exists() else 'chýba (stiahne sa pri spustení)'}")
    for name, cls, path in (("písmen", StaticSignClassifier, config.STATIC_MODEL_PATH),
                            ("pohybov", DynamicSignClassifier, config.DYNAMIC_MODEL_PATH)):
        model = cls.load_optional(path)
        if model is None:
            print(f"Model {name}: nie je natrénovaný ({path.name})")
        else:
            acc = model.validation_accuracy
            acc_text = f"{acc * 100:.1f} %" if acc is not None and acc == acc else "?"
            print(f"Model {name}: {len(model.labels)} tried, presnosť (validácia) {acc_text}: {', '.join(model.labels)}")
    for mode in ("static", "dynamic"):
        counts = existing_counts(mode, config.STATIC_DATA_PATH, config.DYNAMIC_DATA_DIR)
        text = ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "žiadne"
        print(f"Dáta ({mode}): {text}")
    return 0


def _load_training():
    """Nacita trenovaci modul; ak chyba PyTorch (napr. v spustitelnom subore), vypise radu a vrati None."""
    try:
        from asl_translator import training
    except ImportError:
        print("Trénovanie potrebuje knižnicu PyTorch, ktorá v tejto verzii aplikácie nie je. "
              "Spustite príkaz zo zdrojového kódu: pip install -r requirements.txt, "
              "potom python -m asl_translator " + " ".join(sys.argv[1:]))
        return None
    return training


def _utf8_console() -> None:
    """Prepne vypis do konzoly na UTF-8, aby konzola Windows (cp1252) zvladla slovensku diakritiku."""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Vstupny bod programu: precita argumenty a spusti zvoleny prikaz (predvolene preklad)."""
    _utf8_console()
    args = build_parser().parse_args(argv)
    command = args.command or "run"

    if command == "run":
        from asl_translator.app import AppOptions, run
        if args.command is None:
            return run(AppOptions())
        return run(AppOptions(source=_source(args.camera), static_model=args.static_model,
                              dynamic_model=args.dynamic_model, practice=args.practice,
                              enhance_light=args.light))
    if command == "collect":
        from asl_translator.collect import run_collect
        default = list(STATIC_LETTERS) if args.mode == "static" else [*DYNAMIC_LETTERS, "NONE"]
        labels = _labels(args.labels) if args.labels else default
        samples = args.samples or (300 if args.mode == "static" else 30)
        return run_collect(args.mode, labels, samples, source=_source(args.camera), clip_seconds=args.clip_seconds)
    if command == "extract":
        from asl_translator.extract import extract_images
        extract_images(args.images, args.out, exclude=args.exclude, limit=args.limit,
                       min_confidence=args.min_confidence, workers=args.workers)
        return 0
    if command in ("train-static", "train-dynamic", "evaluate"):
        training = _load_training()
        if training is None:
            return 1
        if command == "train-static":
            training.train_static(args.data, args.out, exclude=args.exclude, epochs=args.epochs)
        elif command == "train-dynamic":
            training.train_dynamic(args.data, args.out, epochs=args.epochs)
        else:
            training.evaluate_static(args.model, args.data)
        return 0
    if command == "info":
        return _info()
    raise SystemExit(f"Neznámy príkaz: {command}")
