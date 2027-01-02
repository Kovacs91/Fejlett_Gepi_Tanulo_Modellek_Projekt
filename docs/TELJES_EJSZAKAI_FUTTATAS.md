# Egyetlen notebookból futó teljes kutatás

A belépési pont: **`teljes_kutatas_cuda.ipynb`**. A teljes repository szükséges hozzá: a notebook a verziókezelt `wp4`, `wp5`, `wp123` modulokkal és `overnight.py` ütemezővel dolgozik. Nem különálló, a repository nélkül használható notebook.

## Indítás a célgépen

1. A `feature/remaining-research-tasks` ág friss változata legyen a célgépen, és a teljes repository legyen megnyitva VS Code-ban.
2. Nyisd meg a `teljes_kutatas_cuda.ipynb` fájlt. Válaszd a már korábban működő Python 3.12 `.venv` / **CL MedMNIST (RTX 5070)** kernelt. A notebook ezt a regisztrált kernelt nevezi meg; a VS Code kernelválasztását maga a notebook nem tudja kikényszeríteni.
3. Nyomd meg a **Run All** gombot. A `RUN_ALL=True` és `ALLOW_DOWNLOADS=True` már be van állítva. További kérdés vagy megerősítés nincs.

A Ryzen 7 7800X3D / RTX 5070 / 32 GB géphez 6 PyTorch-szál és CUDA van előírva. A meglévő CUDA 12.8+ / `sm_120`-képes PyTorch-kernel és NVIDIA-driver szükséges; a notebook nem telepít csomagokat és nem vált csendben CPU-ra. A bootstrap GPU-mátrixszorzást és konvolúciót ellenőriz, majd a teljes hivatalos adatok ellenőrzését végzi. E hibák a `preflight.log` fájlban jelennek meg, még a tanítás előtt.

Legalább **20 GiB szabad lemezhely** szükséges az induláshoz. A célgépen az automatikus alvást előzetesen kapcsold ki. A teljes kör időtartama még nincs megmérve; nem ígérhető, hogy egy éjszaka alatt befejeződik. A notebook nem módosítja az operációs rendszer energiabeállításait.

## Mit futtat?

| Szakasz | Kísérletek | Tanítások |
|---|---:|---:|
| WP1–WP3 referenciák: 5 single-task × 3 seed, 1 joint × 3 seed, 3 konstruktorcsalád random-init × 3 seed | 27 | 18 |
| WP4: SFT, EWC, freezing, adapter, replay 200/1000/2000 × 3 seed | 21 | 21 |
| WP5: 4 előre rögzített sorrend × 5 módszer × 3 seed | 60 | 60 |
| **Összesen** | **108** | **99** |

A fennmaradó 9 referencia tanítás nélküli kiértékelés. A WP5 előtt külön, train-only pixel-Wasserstein task-similarity mérés készül 500 mintával/task, seed 42-vel. Az opcionális ImageNet-feature elemzés nem szükséges a rögzített elsődleges similarity protokollhoz; a futtató nem tölt le előtanított súlyokat.

A WP1/WP2/WP3 kötelező kódjai a közös reference/CL futtatási útvonalakon vesznek részt; az eredeti `main.ipynb` régi kísérletindító cellái nem futnak még egyszer. A WP4 új, közös környezetű mérésként lefut, hogy az új single/joint/random referenciákkal összevethető legyen. A korábbi elkészült WP4 mérési kör és a történeti eredmények megmaradnak.

A rögzített taskok, sorrendek, seedek (42/43/44), ResNet18 `weights=None`, task-specifikus fejek, optimizer, LR, batchméret és metrikák változatlanok. A tanítás felső határa 10 epoch/task, early stopping patience 3, a legjobb validációs lossú állapot visszaállításával. A joint saját round-robin epochot és task-mean validációt használ; számítási kerete nem azonos a CL task-epoch fogalmával. Tesztadat nem választ modellt vagy sorrendet.

## Felügyelet nélküli hibakezelés

- Egyenként futó, friss Python worker folyamatok: a következő kísérlet nem örökli az előző modelljét, adatcache-ét vagy CUDA-állapotát. Az alprocessz standard inputja le van tiltva, grafikákhoz `Agg` backend van beállítva.
- Kísérletenként **2 óra** időkorlát és **legfeljebb 2 teljes próbálkozás**. Az ismétlés azonos tervvel/seeddel, új mappában indul. Ez nem checkpoint-resume; a hibás próbálkozás fájljai megmaradnak.
- Windows alatt `taskkill /T /F` állítja le az időtúllépő folyamatfát, POSIX alatt a folyamatcsoport kap SIGKILL-t. Az ütemező megvárja a leállást. Ha a folyamatfa leállítása nem igazolható, további worker nem indul.
- Egy kísérlet ismételt hibája után a független kísérletek tovább futnak. A similarity hibája a WP5-öt kihagyja, de a referenciák és a WP4 folytatódnak. Bootstrap-hiba vagy forrásváltozás megállítja a teljes admissiont; hibás adaton/futás közben módosított kódon nem tanítunk.
- A hiányzó hivatalos NPZ-adatokat a bootstrap letöltheti. Meglévő hibás checksumú NPZ-t nem töröl és nem ír felül. A tényleges tanító workerek `download=False`-szal dolgoznak.
- Sem korábbi eredménykönyvtár, sem próbálkozás nem írható felül. Ismételt Run All új sessiont kezd; a korábbi félkész session automatikus folytatása nem része ennek a futtatónak.

Minden releváns modul/konfiguráció friss SHA256-leltárt kap. Notebookoknál a cellatípus és szerzői cellaforrás kanonikus JSON-ját hash-eljük: az automatikusan mentett kimenetek, execution count és UI-metaadatok nem forrásváltozások. A notebook-kód tényleges megváltoztatása viszont leállítja a további kísérleteket. Futás közben ne pullolj és ne szerkeszd a protokollt.

## Eredmények és készültség

Az összes új fájl a `results/full_research_<UTC>_<id>/` sessionben jelenik meg:

```text
session_plan.json, source.json
preflight.json, preflight.log, preflight_process.json
similarity/, similarity.log, similarity_process.json
references_001_attempt1/worker.log, process.json, output/...
wp4_001_attempt1/...                 # további kísérletek és szükséges ismétlések
wp5_001_attempt1/...
progress_001.json ... progress_108.json
references_complete/               # csak teljes workerhalmazból, külön verifierrel
wp4_complete/
wp5_complete/
wp4_report/, wp4_resources/, wp4_curves_references/
wp5_report/
session_result.json
OSSZEFOGLALO.md
```

A nyers mátrixok, konfigurációk, metrikák, modellek, re-evaluation, erőforrások, környezet és adat-hash leltár mind megmaradnak. A gyűjtő bájtpontosan másol, az azonos terv/környezet/adat manifesteket ellenőrzi, a checkpointok hash-eit validálja. A `.pt` fájlok azonos lemezen hardlinkkel kerülhetnek az összesített nézetbe; ez nem független backup. A repository `.gitignore` szabályai szerint modellek és NPZ-k nem kerülnek Gitbe. A teljes session nyers szöveges artefaktumainak Git-soremelés-konverzióját a `.gitattributes` tiltja.

A gyűjtő csak a teljes 27/21/60 grid független ellenőrzése után jelöl egy szakaszt `completed`-nek. Egy worker `exit code 0` önmagában csak `worker_succeeded_pending_validation`. A részlegesen létrejött `*_complete` könyvtár önmagában nem sikerbizonyíték: a `session_result.json` szakaszállapotát és a sikeres `verification.json` fájlt kell ellenőrizni.

Automatikusan készülnek a performance/forgetting görbék, BWT és megfelelő random-init referencia melletti FWT, külön single-task tanulási nyereség és joint gap, a memória/paraméter/időköltség összesítése, WP4 értelmezés és WP5 similarity–order elemzés, CSV/JSON/PNG/SVG/Markdown kimenetekkel. Referencia-illesztési hiba nem hallgatható el; az érintett riport hibásként szerepel.

A teljes session csak akkor `completed`, ha mindhárom mérési szakasz és az összes hozzájuk tartozó riport sikeres. Egyéb állapot: `incomplete`, `failed`, vagy kézi megszakításkor `interrupted`. A hibákhoz worker-log és traceback tartozik. Nincs kitalált, hiányzó futást helyettesítő mérési eredmény.

## Fejlesztői ellenőrzés tanítás nélkül

```bash
.venv/bin/python -B scripts/check_overnight.py
.venv/bin/python -B scripts/check_wp4.py
.venv/bin/python -B scripts/check_wp5.py
.venv/bin/python -B scripts/check_wp123.py
```

Az új célzott ellenőrzések fake workerrel és ideiglenes artefaktumokkal dolgoznak. Van valódi rövid Python-alprocessz stdin/timeout teszt, de nincs MedMNIST-tanítás. A Windows folyamatfa-leállítás tesztje mockolt; valódi RTX/Windows end-to-end mérés a célgépen szükséges. A notebook Run All tesztje fake `run_suite`-ot hív, ezért a True alapérték nem indít tanítást a fejlesztőgépen.

### Elvégzett helyi ellenőrzés – 2027-01-02

| Parancs (.venv/bin/python -B) | Tényleges eredmény |
|---|---|
| scripts/check_overnight.py | 32 teszt, OK, 0 kihagyás |
| scripts/check_wp4.py | 102 teszt, OK, 0 kihagyás |
| scripts/check_wp5.py | 38 teszt, OK, 0 kihagyás |
| scripts/check_wp123.py | 15 teszt, OK, 0 kihagyás |

Ez összesen 187 tanítás nélküli ellenőrzés, nem teljes projekt-szintű vagy CUDA-mérési futás.
A notebookteszt első futásában a fejlesztői környezetben nem volt `nbformat`, ezért a
végleges ellenőrzés standard Python JSON/szerkezeti és AST-ellenőrzést használ; teljes
`nbformat`-sémavalidálást ezen a környezeten nem állítunk. A másik kezdeti teszteltérés
macOS `/var`–`/private/var` symlinkútvonalból adódott; a teszt a notebookhoz hasonlóan
kanonikus `resolve()` útvonalat használ. Csomagtelepítés és valódi tanítás nem történt.

Az induló `a52d12a` commitból a 258 követett eredmény-, konfiguráció- és `main.ipynb`
fájl tartalma bájtpontosan ellenőrizve változatlan. A külön, korábbi hét követetlen
WP4 artefaktum nem része az új commitoknak. Az új futtatókód nem ír egyik régi
sessionbe sem.
