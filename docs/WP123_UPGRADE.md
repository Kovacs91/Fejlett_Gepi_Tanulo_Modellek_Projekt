# WP1–WP3 upgrade – kódoldali lezárás és célgépi teendők

A kiegészítés a meglévő WP4/WP5 runnerre épít. Nem írja át a régi main notebookot,
a task-sorrendeket, a replay/EWC algoritmusokat vagy korábbi mérési artefaktumokat.
A régi WP1/WP2 egyepochos/egyseedes eredmények történeti adatok; az új kód
nem teszi őket utólag végső, teljes protokollú méréssé.

## WP1 upgrade: forgetting-görbék és referenciaalapú FWT

A `wp123.metrics` ellenőrzi a T×T mátrix alakját, címkéit és véges [0,100]
pontosságait. Csak már tanult taskokból készít időbeli pontosság-, forgetting- és
BWT-táblázatot. Minden kimenet új könyvtárba kerül, UTF-8/LF formátumban.

A signed forgetting az i-edik lépésnél `max(R[j:i,j]) - R[i,j]`, a task saját
megtanulási lépésében nulla. A maximum a jelenlegi lépés előtti értékekből készül,
így a végső pont pontosan a meglévő peak-before-final definícióhoz illeszkedik.
Javulás esetén negatív érték is lehetséges; nem módosítjuk a régi metrikadefiníciót.
A görbék mean ± seed sample-SD PNG/SVG formában is elkészülnek.

Az új, verziózott transfer export:

- `fwt_random_init_pp = mean_j>0(R[j-1,j] - b0[j])`;
- `learning_gain_vs_single_pp = mean_j>0(R[j,j] - single[j])`, külön mutató, **nem FWT**.

A b0 a megfelelő modellkonstruktorral, azonos seeddel, a teljes test spliten
mért random-init pontosság. Multihead / freezing / adapter külön random-init
referenciát kap. Ez a multi-head settingben untrained future headen mért
zero-shot transzfer; nem a későbbi task tanulási sebessége.

A main notebook régi `forward_transfer_pre` mezője nyers pre-learning accuracy,
a `forward_transfer_single` pedig after-learning különbség. Az új beszámolóban
azokat ne közöljük standard FWT-ként. Az új modul ezeket nem használja fel és
nem írja át a történeti JSON-okat.

Egyetlen raw mátrix görbéinek regenerálása, tanítás nélkül:

```bash
python -B -c "from wp123.metrics import export_curves; export_curves('results/<run>_R_matrix.csv', 'results/wp123_curve_01')"
```

## WP2 upgrade: teljes többseedes sorrend-összehasonlítás

A négy előre rögzített sorrend és seed42/43/44 végső tanítása már az új
`wp5_teljes_cuda.ipynb` feladata. Nem indítunk egy második, ugyanezt ismétlő
WP2 tanítási gridget. A WP1–WP3 kiegészítés a kész, strukturált WP5 kimeneteket
függetlenül elemzi: raw mátrix, konfigurációhash, metrikák és completed státusz.
Minden order/variant csoporthoz ugyanazt a három vagy több seedet követeli meg.

A `wp123.orders` elkészíti:

- sorrendenkénti pontosság/forgetting/BWT mean és sample-SD;
- taskonkénti nyers és többseedes időbeli görbéket;
- módszerrangsort sorrendenként;
- több sorrenden átlagolt rangsort: először azonos seeden belül átlagol,
  majd seedek felett számol mean/sample-SD-t;
- megfigyelt legjobb/legrosszabb sorrendet és accuracy span-t változatonként;
- megfelelő referenciák esetén FWT, single learning gain és joint gap értékeket.

A taskpozíció és az utolsó task közölt a táblázatban. A rangsor leíró,
nem szignifikanciateszt és nem test-alapú új hiperparaméter/sorrend-választás.

```bash
python -B -m wp123.orders --results-dir results/<teljes_wp5> --output-dir results/wp123_order_analysis_01 --references-dir results/<teljes_referenciak> --plots
```

Referencia nélkül a `--references-dir` elhagyható; FWT/joint gap ekkor nincs,
nem helyettesítjük kitalált nullával. Egyetlen WP4-sorrendhez `--single-order`
szükséges, és ez **nem** jelenti a WP2 sorrendkutatás lezárását.
Az elemző raw eredményeket ellenőriz, a régi CRLF/LF miatt nem tanúsítja az
original resource/checkpoint provenance teljes azonosságát.

## WP3 upgrade: végső single/joint referenciák

`wp123.references.reference_plan()` a meglévő max10/patience3/min_delta0,
Adam/lr1e-3, batch128, weights=None, nincs augmentáció és teljes eval split
protokollból készít előre rögzített tervet. Seed: 42/43/44.

- 15 single-task tanítás: 5 task × 3 seed, minden taskhoz friss modell/runtime;
- 3 joint tanítás: minden task adatát egyszerre látó upper reference;
- 9 tanítás nélküli random-init kiértékelés: 3 modellcsalád × 3 seed.

A single/joint modellek a kanonikus task-head készlettel rendelkező MultiHeadResNet18
modellek. Single esetén csak az adott taskon tanítunk. Az inaktív headek nem
kapnak gradienst. Adapter-extra kapacitással való single/joint összehasonlításnál
az architektúrakülönbséget külön jelezzük; nem állítjuk teljes kapacitásegyezését.

Joint: a meglévő round-robin döntés megőrzött. Minden optimizer step egy batchet
vesz minden taskból, összeadja a task-mean lossokat; a kisebb loaderek ciklikusan
ismétlődnek, egy epoch a leghosszabb loader lépésszáma. A validation criterion a
taskonkénti validation lossok súlyozatlan átlaga. A patience3/max10 stopping
visszaállítja a legjobb validation-lossú állapotot, csak ezután értékel testen.
A joint epoch számítási költsége más, mint egy CL task-epoché; külön idő/GPU peak
és paraméternapló készül. A joint eredmény nem garantáltan nagyobb minden CL
módszernél, a single referencia sem garantált optimum/oracle.

Futásonként config-identitás, validation history, best epoch/restored státusz,
test elemszám/pontosság, paraméterek, wall-time/GPU peak és CPU state_dict
checkpoint készül. A független ellenőrző újraszámolja a validation selectiont,
ellenőrzi a hash-eket és a teljes gridet; háromseedes referenciaösszesítést ad.
Hiba/leállítás failure rekordot ment és nem indul a következő run. Nincs resume,
lock vagy automatikus adat/súlyletöltés. Mindig új output könyvtár kell.

A referencia-összevonás taskazonosságot, azonos seedeket, modell/optimizer/lr/
augmentáció/batch/epoch/early stopping protokollt, dataset SHA256-t és fő környezeti
mezőket ellenőriz. A main notebook és early-stopping forráshashnek is egyeznie kell.
Nem egyező környezet esetén ne kerüljük meg a kaput: megfelelő környezetben kell
mérni, vagy külön, indokolt új protokoll szükséges. Azonos metaadat nem garantál
bitazonos numerikus reprodukálhatóságot. A .pt checkpointok Gitből kizártak,
külön megőrzendők. `require_checkpoints=True` elutasítja a hiányos modellarchívumot.

## VS Code / célgépi futtatás

A meglévő RTX Python 3.12 kernelben nyisd meg a `wp123_referenciak_cuda.ipynb`
notebookot. Alapból RUN_REFERENCES=False és EXPORT_ANALYSIS=False: nincs tanítás,
modell, adatolvasás vagy eredménymappa. RUN_REFERENCES=True előtt a teljes helyi
MedMNIST datasetek legyenek `data/medmnist` alatt. GPU preflight automatikus.
A reference grid a WP5 mérés előtt is futtatható, ugyanabban a környezetben.

CLI előnézet és **csak célgépre való** explicit tanítás:

```bash
python -B -m wp123.references
python -B -m wp123.references --train --device cuda --threads 6 --output-dir results/wp123_references_01
```

A végső összehasonlításhoz be kell állítani a már elkészült REFERENCE_DIR és
CONTINUAL_DIR könyvtárat, majd EXPORT_ANALYSIS=True. WP4 esetén SINGLE_ORDER=True.
A WP5 célgépi futások után ugyanaz az export a WP2 többseedes végső kimeneteit is adja.
A README régi leírásai történeti állapotot jelentenek, nem a jelenlegi teendőlistát.

## Ellenőrzés és fennmaradó munka

Tanításmentes ellenőrző: `python -B scripts/check_wp123.py`. A tesztek kézzel számolt
mátrixokat, izolált szintetikus artefaktumokat és tanítatlan apró modelleket használnak.
A valódi referenciatanító helyettesített; nincs torch optimizer/backward tanítás.
A joint ciklikus batching és loss-sum külön fake scalar/loader teszttel ellenőrzött.
A preview subprocess és notebook nem importál Torch-ot és nem olvas adatot.
A tesztek nem RTX 5070/hivatalos adatos tanítási bizonyítékok.

A korábbi WP4 21 raw futásából `results/wp123_wp4_upgrade_20270102` alatt tényleges,
tanítás nélkül regenerált signed forgetting-görbék és seed-összesítések készültek.
Nincs hozzájuk kitalált FWT/single/joint referencia. A régi eredmények változatlanok.

Kódoldalon a WP1–WP3 hiányzó kiegészítései elkészültek. Célgépen még elvégzendő
az új referencia-grid és a WP5/WP2 sorrend-grid, majd ellenőrzött összevonás és
végső tudományos értelmezés. A replay/EWC optimalizálása továbbra is külön,
opcionális ablation; a jelenlegi EWC minibatch-gradiens közelítését pontosan
nevezzük meg, ne kanonikus mintánkénti empirikus Fisherként.


### Ebben a fejlesztési körben ténylegesen lefuttatott ellenőrzések

- `.venv/bin/python -B scripts/check_wp123.py`: 15 tests, OK, 0 skipped (9.044 s).
- `.venv/bin/python -B scripts/check_wp4.py`: 98 tests, OK, 0 skipped (13.465 s).
- `.venv/bin/python -B scripts/check_wp5.py`: 31 tests, OK, 0 skipped (15.814 s).
- A nyers WP4 export 21 futást ellenőrzött; 315 task–lépés görbeadat,
  7 háromseedes csoport, 14 PNG/SVG ábra. Referencia-összehasonlítás nincs.
- 265 követett korábbi eredmény-, notebook-, WP4/WP5- és konfigurációfájl
  SHA256-ja a kiinduló 7991b7f commithoz képest változatlan.

Ezek tanításmentes kód- és artefaktum-ellenőrzések; nincs új referenciamérés,
MedMNIST-letöltés, csomagtelepítés vagy RTX-hardware teszt.
