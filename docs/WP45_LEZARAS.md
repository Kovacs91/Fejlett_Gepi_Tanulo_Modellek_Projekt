# WP4/WP5 upgrade – ellenőrzött mérési értelmezés és záró riport

## WP4: a meglévő mérési kör értelmezése elkészült

A `results/wp4_report_20270102` a felhasználó által futtatott 21 CUDA kísérlet
nyers CSV/JSON/erőforrásnaplóiból regenerált, ellenőrzött értékelés.
A `wp4.measurement_report` először minden run állapotát, konfigurációját,
raw mátrixát, metrikáit, paraméterszámát és erőforráselszámolását ellenőrzi.
A mentett comparison summary számaival is egyezést követel.

A Windows/Git CRLF/LF problémánál csak két lehetséges byte-reprezentációt vizsgál:
a tényleges fájlt és az UTF-8/LF -> UTF-8/CRLF rekonstrukciót. Csak az eredeti
rögzített hash-sel egyező változat fogadható el, és az is kizárólag izolált,
ideiglenes másolatban. Az eredeti fájl nem változik. Önkényes provenance-mismatch
nem kerül megkerülésre. A JSON jelzi, mely reprezentáció volt ellenőrizhető.

A riport tartalmazza a mean/sample-SD metrikákat, a seedek szerint párosított
SFT-különbségeket, a Pareto-frontokat, az adapter-paraméternövekedést és a negatív
replay/EWC eredményeket. Nem bizonyítja, hogy a loss-súlyozás, a BN vagy Fisher
becslés okozta a negatív különbséget. A kevesebb forgetting alacsonyabb task-learning
szinttel is együtt járhat. Egyetlen sorrendből nem következik univerzális módszerrangsor.
A persistent tensorpayload nem teljes RAM/VRAM. Az RSS process-lifetime high water,
a runner-idő evaluationt és mentést is tartalmaz; nem tiszta optimizer-idő.

A checkpointok Gitből hiányoznak, ezért teljes modellarchívumot nem igazolunk.
A korábbi sikertelen CUDA-kör és a javítás dokumentációját is megőrizzük.
A meglévő replay/EWC algoritmushoz nem nyúltunk, új WP4 tanítás nem történt.

```bash
python -B -m wp4.measurement_report --results-dir results/wp4_methods_cuda_20270101T200142_200715Z --output-dir results/wp4_report_uj
```

A parancs új könyvtárat követel meg; korábbi riportot sem ír felül.
A `results/wp4_report_*/**` Git attribute tiltja az új riportok sorvégkonverzióját.
A régi WP4 artefaktumokra nem változtatja meg az attribute-okat.

## WP5: a kódoldali záró értékelés elkészült

A `wp5.closing_report` a teljes, előre rögzített 60-run WP5 mérésből dolgozik.
A similarity snapshot és a teljes plan/resource/checkpoint/reevaluation ellenőrzése
megelőzi az új riport könyvtárának létrehozását. A taskokat, seedeket, sorrendeket,
módszereket és tanítási protokollt nem változtatja meg.

A riport:

- összekapcsolja a train-only similarityt az accuracy/forgetting/BWT eredményekkel;
- a mért szomszédtávolság alapján választja a leíró közeli/távoli csoportot,
  nem tekinti automatikus bizonyítéknak a `similar_first` nevet;
- seedenként átlagolja az azonos távolságú sorrendeket, és párosított mean/sample-SD
  forgetting-kontrasztot közöl; azonos teljes távolságnál null/indeterminate eredmény;
- közli a leíró Pearson/Spearman korrelációkat, konstans változónál nullal;
- sorrendenként és több sorrend felett módszerrangsort készít;
- megadja a legmagasabb megfigyelt sorrend–módszer kombinációt, egyértelműen
  megfigyelt eredményként, nem tanításra kiválasztott új sorrendként;
- taskonkénti többseedes forgetting-görbéket, CSV/JSON és PNG/SVG ábrákat exportál;
- opcionálisan a WP1–WP3 végső reference gridet is illeszti, és a megfelelő
  random-init FWT, külön single learning gain és joint gap eredményeket közli.

Nincs szignifikanciateszt, oksági állítás vagy automatikus test-alapú hangolás.
A négy sorrend közös taskjai, taskpozíció, utolsó task, nehézség és a fagyasztott
első-task reprezentáció hatása nem választható szét ennyiből. Három training seed
nem méri a similarity-mintavétel bizonytalanságát. A kisebb szomszédtávolság nem
kap előre pozitív minősítést; a negatív vagy null eredmény is szabályos kimenet.

Referencia nélkül FWT/single/joint következtetés nincs. Nem kompatibilis reference
grid elutasított a WP1–WP3 kapun. A hiányzó modellek szerepelnek a riportban;
`--require-checkpoints` mellett WP5 és csatolt referencia-checkpointok is szükségesek.
A nyers táblázatok archivált checkpoint nélkül elemezhetők, de a teljes modellarchívum
ilyenkor nem igazolt. Az ellenőrzés nem importál modellt, nem tanít és nem tölt le adatot.

```bash
python -B -m wp5.closing_report --results-dir results/<teljes_wp5> --output-dir results/wp5_report_01 --plots
python -B -m wp5.closing_report --results-dir results/<teljes_wp5> --output-dir results/wp5_report_ref_01 --references-dir results/<teljes_referenciak> --require-checkpoints --plots
```

A `wp5_teljes_cuda.ipynb` végén `EXPORT_CLOSING_REPORT=False` az alapérték.
A teljes új mérés után True-ra állítható; korábbi méréshez a CLOSING_INPUT_DIR
állítandó. REFERENCE_DIR=None mellett nincs referencia-összehasonlítás.
CLOSING_OUTPUT_DIR mindig új mappa. Ez a kapcsoló nem indít tanítást vagy similarity-mérést.
A RUN_SIMILARITY/RUN_TRAINING kapcsolók továbbra is alapból False értékűek.

## Mi maradt célgépi teendő?

1. Az új train-only similarity-mérés és a teljes WP5 grid futtatása.
2. A WP1–WP3 referencia-grid futtatása, ugyanabban a célgépi környezetben.
3. A WP5 záró export futtatása és a konkrét eredmények végső szakmai ellenőrzése.
4. Az eredeti checkpointok és a teljes eredménykönyvtár megőrzése.

A valódi WP5 eredmények még nem állnak rendelkezésre: nem generáltunk helyettük
szintetikus kutatási értékelést. A célzott tesztek izolált, címkézett szintetikus
artefaktumokat használnak. A WP4 értékelése valódi meglévő eredményeken készült.
A teljes projekt empirikus lezárása nem következik a riportgenerátor elkészültéből.

## Tényleges fejlesztési ellenőrzések – 2027-01-02

- `.venv/bin/python -B scripts/check_wp4.py`: 102 tests, OK, 0 skipped (14.118 s).
- `.venv/bin/python -B scripts/check_wp5.py`: 38 tests, OK, 0 skipped (19.802 s).
- `.venv/bin/python -B scripts/check_wp123.py`: 15 tests, OK, 0 skipped (14.684 s).
- A valós WP4 export 21 run-t ellenőrzött; a mentett numerikus összesítés egyezett.
- 289 korábbi results/main/WP4/WP5/WP123/config fájl SHA256-ja változatlan az
  induló fc8eca7 állapothoz képest. A WP5 notebook csak a külön záró cellákkal bővült.

A célzott tesztek bizonyítják az inkompatibilis provenance elutasítását,
a hash-proven CRLF helyreállítást kizárólag temp másolatban, az inputok
változatlanságát, a hiányos WP5/archívum elutasítását, az azonos távolságok és
konstans korreláció kezelését, az optional referencia-kaput, a notebook default
előnézetét, valamint a PNG/SVG exportot izolált szintetikus adatokon.
Sem valódi tanítás, sem adat/súlyletöltés, sem csomagtelepítés nem történt.
