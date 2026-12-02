"""Spustac pre spustitelny subor (PyInstaller).

Dvojklik na subor spusti prekladac. Ak nastane chyba (napr. kamera sa neda otvorit),
zobrazi sa okno s popisom chyby - spustitelny subor na Windows nema konzolu.
"""

import os
import sys
import traceback


def show_error(message: str) -> None:
    """Zapise chybu do suboru vedla .exe a zobrazi chybove okno (tkinter).

    Premenna prostredia ASL_NO_DIALOG=1 okno vypne (automaticke testy by inak cakali na kliknutie).
    """
    print(message, file=sys.stderr)
    try:
        from asl_translator import config
        (config.APP_DIR / "ASL-prekladac-chyba.log").write_text(message, encoding="utf-8")
    except Exception:
        pass
    if os.environ.get("ASL_NO_DIALOG"):
        return
    try:
        import tkinter
        from tkinter import messagebox
        root = tkinter.Tk()
        root.withdraw()
        messagebox.showerror("ASL prekladač – chyba", message)
        root.destroy()
    except Exception:
        pass


def main() -> int:
    """Spusti prikazovy riadok aplikacie (bez argumentov = preklad z kamery) a zachyti chyby."""
    try:
        from asl_translator.cli import main as cli_main
        return cli_main()
    except SystemExit as exc:
        return int(exc.code or 0) if not isinstance(exc.code, str) else (show_error(exc.code) or 1)
    except Exception as exc:  # zobrazit akukolvek chybu pouzivatelovi
        show_error(f"{exc}\n\n{traceback.format_exc(limit=3)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
