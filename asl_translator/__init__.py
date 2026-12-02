"""ASL prekladac - rozpoznavanie americkeho posunkoveho jazyka v realnom case.

Aplikacia je postavena ako datova linka (pipeline):

    kamera -> predspracovanie obrazu -> extrakcia klucovych bodov ruky
           -> klasifikacia -> zobrazenie vysledku

Kazdy krok je samostatny modul (camera, preprocessing, landmarks,
classifier/recognizer, ui), ktory sa da nezavisle testovat a vymenit.
"""

__version__ = "2.1.0"
