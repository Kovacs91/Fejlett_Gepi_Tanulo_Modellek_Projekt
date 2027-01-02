# Negyedik munkacsomag – kódoldali lezárás

Dátum: 2027-01-01. A `negyedik_kész` commit a **tanítás nélkül elvégezhető implementációt** zárja le.
Nem jelenti a célgépi mérések vagy a tudományos eredmények elkészültét.

## Elkészült

- [x] Replay budget: 200/1000/2000, seed 42/43/44, megőrzött végső replay-protokoll.
- [x] Közös módszer-összehasonlítás: sequential, EWC, freezing, adapter és a három replay-keret; 21 futásos terv.
- [x] Max. 10 epoch/task, validation-loss early stopping patience 3, eredeti task-sorrend és algoritmusok.
- [x] Adapterek teljes/per-task/látott-task paraméterei, head/backbone felbontás, tényleges tensorbyte-elszámolás.
- [x] EWC Fisher/referencia állapotának tárolt byte-jai, külön replaypayload, persistent model+method tenzorok.
- [x] Futásonkénti szinkronizált idő, CUDA allocated/reserved peak; opcionális process-lifetime RSS korrekt címkével.
- [x] Nyers performance matrix/metrikák, konfiguráció, erőforrások és provenance-hash ellenőrzése minden módszeren.
- [x] Végső checkpoint, külön újrakiértékelés, completed/failure státusz, megszakítási failure evidence.
- [x] Átlag és seed-mintaszórás, külön erőforrástengelyek, Pareto-frontok, 300 DPI PNG és vektoros SVG.
- [x] Adapterallokáció ábrája; előre allokált és látott-task paraméterek megkülönböztetése.
- [x] `wp4_teljes_cuda.ipynb`, biztonságos előnézet, explicit tanítási kapcsoló, új eredménymappa.
- [x] Windows/Linux Python 3.12/cu128 előkészítőscript, VS Code kernel/task útmutató.
- [x] Tanításmentes tesztfuttató, teljes használati leírás és a mérések értelmezési határai.

## Tényleges ellenőrzési bizonyíték

A `.venv` Python 3.12 környezetből a `scripts/check_wp4.py` fájlból betöltött `main()`
végső futtatása: **96 tests, OK, 0 skipped, 13.510 seconds**.
Az azonos ellenőrzési belépési pont parancsa:

```bash
python -B scripts/check_wp4.py
```

A tesztlista kizárja a `test_wp4_torch_integration.py` tanító integrációs tesztjeit.
A modellvizsgálatok tanítatlan modellekkel, az orchestration helyettesített runnerrel és
adat-hozzáféréssel működik; nincs optimizer/backward vagy MedMNIST-letöltés.
A PNG/SVG-exportok ténylegesen futottak, szintetikus fixture adatokon; a képeket vizuálisan is ellenőriztük.
Ezek nem kutatási mérési eredmények és nem RTX 5070 hardveres igazolások.

A munka kezdeti `39d974a` HEAD-jének 61 követett eredményfájlja bájtszinten változatlan.
A külön eredeti 40 fájlos SHA-256 leltár is egyezik. Az elfogadott végső replay-grid és stopping
konfiguráció bájtszinten megmaradt. A régi lokális részfutási fájlokat nem módosítottuk és nem adtuk hozzá a commitokhoz.

## A célgépen még elvégzendő

- [ ] Valódi RTX 5070 CUDA-inferenciaellenőrzés és a Windows/Linux környezet telepítésének ellenőrzése.
- [ ] A teljes 21 futás tanítása ugyanabban a célgépi környezetben.
- [ ] A tényleges raw kimenetek ellenőrzése és az empirikus táblázatok/ábrák automatikus generálása.
- [ ] A valódi számok tudományos értelmezése; a negatív eredmények és erőforrás-kompromisszumok dokumentálása.

A kód nem implementál resume/lock rendszert, más task-sorrendet, similarity-aware stratégiát,
joint/single-task végső referencia-tréninget vagy referenciaalapú FWT-rangsort: ezek nem e WP4-lezárás részei.
A 4. munkacsomag erőforrás-összehasonlítása egy előre rögzített sorrendre és azonos protokollra vonatkozik.
Mért CPU/GPU numerikus azonosságot vagy teljes platformfüggetlen reprodukálhatóságot nem állítunk.

[Teljes WP4 futtatási útmutató](WP4_TELJES_FUTTATAS.md).


## Állapotfrissítés a teszt2_5070 mérés után – 2027-01-01

A felhasználó által RTX 5070-en futtatott teljes WP4 mérési kör elkészült,
és `0dea6e6` (`teszt2_5070`) néven verziókezelve van. A fent felsorolt
célgépi teendők a kódoldali lezárás történeti állapotát tükrözik.
A `results/wp4_methods_cuda_20270101T200142_200715Z` 21 completed futást,
21 újrakiértékelést, három seedet és a nyers CSV/JSON/PNG kimeneteket tartalmazza.
A notebook hiba nélkül végigfutott. A nyers mátrixokból újraszámolt módszer-összesítés
egyezik a mentett összesítéssel, az újrakiértékelések a végső mátrixsorokkal egyeznek.

A Git CRLF/LF normalizálása miatt az eredeti byte-hash ellenőrzés a lehúzott
fájlokon hibát jelez; az eredeti sorvégeket izolált másolatban rekonstruálva
mind a 21 futás ellenőrizhető. A checkpointok `.pt` fájljai Gitből kizártak:
a mentett hash-ek megvannak, a modellek innen nem tölthetők vissza.
Ezért a kör lezárása nem jelenti a teljes modellarchívum független igazolását.

A [rövid replay/EWC diagnosztika](REPLAY_EWC_DIAGNOSZTIKA.md) dokumentálja a
loss-súlyozás, BatchNorm és Fisher-becslés korlátait. A lezárt módszerek és
eredmények változatlanok; a következő prioritás a WP5 task-similarity elemzés.

## Értelmezési lezárás – 2027-01-02

Az ellenőrzött 21-run méréshez elkészült a mean/sample-SD, seed-párosított SFT
különbség, Pareto és negatív eredmény értékelés: `results/wp4_report_20270102`.
A `wp4.measurement_report` újragenerálja, csak hash-proven ideiglenes CRLF másolatot
használva. Az original checkpoint-archívum továbbra sem igazolt Gitből.
[WP4/WP5 záró riport és korlátok](WP45_LEZARAS.md).
