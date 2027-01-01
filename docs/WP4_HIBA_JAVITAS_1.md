# WP4 – kód_hiba_javítás_1

Dátum: 2027-01-01. Kiinduló commit: `6a83b5c279c5be3d54f8861eaf355495a361e847` (`teszt1_5070`).

## A reprodukált hiba

A `wp4_teljes_cuda.ipynb` 8. cellája a `verify_run()` ellenőrzésénél
`ValueError: saved configuration differs` hibával állt le.
A `results/wp4_methods_cuda_20270101T194339_882796Z/run001_failure.json`
ugyanezt rögzíti. A sequential/seed42 napló öt lezárt taskot tartalmaz;
a teljes 21 futásos mérés nem készült el, végső checkpoint és completed státusz nincs.

A terv és a mentett konfiguráció UTF-8-ként olvasva egyenlő, SHA-256-juk
`5bd4fadd2f48c67a90c714d76e138f2d109d55dc580ebd693d245b02abe770cd`.
A mentés explicit UTF-8 és `ensure_ascii=False`, az ellenőrzés korábban a
platform alapértelmezett kódolását használta. A magyar szövegek cp1252-ként
olvasva megváltoznak, ezért a logikailag azonos konfiguráció hash-e eltér.
A cp1252 defaultot szimuláló regressziós teszt javítás előtt ugyanezzel a hibával bukott el.

## Javítás és ellenőrzés

- A `wp4/verification.py` minden JSON- és CSV-olvasása explicit UTF-8.
- A konfiguráció-hash, nyers metrikák és provenance ellenőrzése nem lazult.
- Két új teszt: valódi ideiglenes UTF-8 artefaktumok ellenőrzése szimulált Windows-default mellett,
  illetve tényleges konfigurációváltozás elutasítása. A pozitív teszt a fájlok változatlanságát is ellenőrzi.
- A notebooktesztek a lefuttatott notebookot is elfogadják. Az előnézeti kapcsolót csak a teszt
  memóriájában állítják False-ra; a True ág továbbra is mockolt runnerrel ellenőrzött.
  A VS Code által mentett `python3` kernelnév és a regisztrált `cl-medmnist-rtx` is elfogadott.

Tényleges parancsok:

```bash
.venv/bin/python -B -m unittest discover -s tests -p test_wp4_saved_verification.py -v
# 7 tests, OK
.venv/bin/python -B scripts/check_wp4.py
# 98 tests, OK, 0 skipped, 13.352 seconds
```

A tanító `test_wp4_torch_integration.py` nem része ennek a listának.
Tanítás, adatletöltés, csomagtelepítés és célgépi CUDA-futtatás nem történt.

## A megőrzött eredmények és újrafuttatás

A korábbi eredmények és a lefuttatott notebook változatlanok maradtak.
A Git a célgépi `environment.json` és `data_manifest.json` CRLF sorvégeit LF-re
normalizálta a commitban. A resources fájl hash-ei az eredeti CRLF byte-okhoz tartoznak.
Ezt külön igazoltuk: az eredeti CRLF-et csak izolált ideiglenes másolatban visszaállítva
az új ellenőrző a tényleges sequential artefaktumokat is elfogadta cp1252 default mellett,
`require_status=False` használatával. Ez nem teljes futásigazolás, és nem jelenti
az eredeti hash-ek vagy státuszok átírását. A provenance ellenőrző szándékosan
nem kezeli az eltérő byte-okat azonosnak.

A célgépen pull után indítsd újra a Jupyter kernelt, hogy az új ellenőrzőmodul töltődjön be,
és futtasd a notebookot új időbélyeges OUTPUT_DIR-rel. A mentett notebookban
`RUN_EXPERIMENTS=True` van: a Run All valódi tanítást indít. Előnézethez előbb állítsd False-ra.
A hibás futás eredeti mappáját ne használd újra; az orchestration új mappát igényel,
resume-t nem valósít meg. A régi kimeneteket ne töröld és ne minősítsd teljes mérésnek.
