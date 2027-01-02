# Continual Learning orvosi képosztályozási feladatok között
**Tantárgy:** Fejlett gépi tanuló modellek  
**Kutatási téma:** 4. feladat – Catastrophic forgetting és task-order hatás vizsgálata orvosi képosztályozáson

---

## Egyetlen Run All – teljes WP1–WP5 kutatás

Nyisd meg a **[teljes_kutatas_cuda.ipynb](teljes_kutatas_cuda.ipynb)** notebookot a teljes repositoryból,
a célgép már működő Python 3.12 `.venv` / **CL MedMNIST (RTX 5070)** kernelével, majd nyomj **Run All**-t.
**`RUN_ALL=True` és `ALLOW_DOWNLOADS=True` alapérték: ez valóban tanít, nem tervelőnézet.**

Automatikusan indul a 27 referencia (18 tanítás + 9 random-init kiértékelés), a teljes 21 futásos WP4,
a 60 futásos WP5, a train-only task-similarity mérés és az összesítő elemzések.
Új session, izolált worker/log, 2 órás kísérlet-időkorlát és egy ismétlés; nincs kérdés vagy csomagtelepítés.
A korábbi eredményeket megőrzi. Minimum 20 GiB szabad lemezhely kell; a teljes időigény még nincs megmérve.
Az indulás előtt a célgépen kapcsold ki az alvó állapotot.

**[Teljes futtatási és hibakezelési útmutató](docs/TELJES_EJSZAKAI_FUTTATAS.md)**.
A régi notebookok külön belépési pontok, korábbi alapbeállításaik megmaradtak.

## RTX 5070 / Visual Studio Code gyorsindítás – teljes WP4

A `feature/remaining-research-tasks` ág pullja után nyisd meg a teljes repositoryt VS Code-ban. Python 3.12 és friss NVIDIA-driver szükséges.
Windows terminál: `py -3.12 scripts/setup_cuda.py`; Linux: `python3.12 scripts/setup_cuda.py`.
Nyisd meg a **[wp4_teljes_cuda.ipynb](wp4_teljes_cuda.ipynb)** notebookot, válaszd a projekt `.venv` kernelét, majd **Run All**.
Ez először csak GPU-ellenőrzést és 21 futásos tervelőnézetet végez. A tényleges tanítást a célgépen a
`RUN_EXPERIMENTS = True` kapcsoló engedélyezi. [Teljes WP4 Windows/Linux útmutató](docs/WP4_TELJES_FUTTATAS.md).

## 📌 Projekt áttekintése és célkitűzés

A folyamatos tanulás (Continual Learning) célja, hogy a mély tanuló modellek új feladatokat sajátítsanak el egymás után úgy, hogy a korábban megszerzett tudásukat minél kevésbé veszítsék el. Az orvosi diagnosztikában ez kiemelten fontos, hiszen az új intézmények, modalitások és képalkotó eljárások fokozatosan jelennek meg a rendszerekben.

A kutatás fő kérdései:
* Mekkora katasztrofális felejtés (*catastrophic forgetting*) jelentkezik szekvenciális finomhangolás (*Sequential fine-tuning*) során?
* Hogyan befolyásolja a feladatok sorrendje (*task order*) és az adathalmazok közötti reprezentációs hasonlóság (*task similarity*) a végső átlagos pontosságot és a felejtés mértékét?
* Mely continual learning stratégiák (pl. Replay, EWC, paraméter-izoláció) képesek leghatékonyabban enyhíteni a tudásvesztést adott memória- és számítási korlátok mellett?

---

## 🩺 Adathalmazok (MedMNIST 2D)

A kísérletekben a szabványosított **MedMNIST v2** 2D orvosi képosztályozási feladatait használjuk a hivatalos train / validation / test partíciók mentén:

1. **PathMNIST** (9 osztály, szöveti patológia)
2. **DermaMNIST** (7 osztály, bőrgyógyászati elváltozások)
3. **OCTMNIST** (4 osztály, szemészeti retinális rétegfelvételek)
4. **PneumoniaMNIST** (2 osztály, mellkas-röntgen tüdőgyulladás szűrés)
5. **OrganAMNIST** (11 osztály, hasi CT axiális nézet)

---

## 🧠 Modellarchitektúra és Kísérleti Beállítások

* **Beállítás:** Task-incremental Continual Learning (a feladat azonosítója mind a tanítás, mind az értékelés/inferencia közben ismert).
* **Közös gerinchálózat (Backbone):** ResNet-18 architektúra, véletlen súlyinicializálással (`weights=None`), hogy tiszta referenciát biztosítson.
* **Kimeneti rétegek:** Multi-head struktúra feladatspecifikus lineáris fejekkel (`nn.ModuleDict`), amelyek az adott task osztályszámához igazodnak.
* **Kísérleti protokoll:** Minden egyes feladat betanítását követően a modell azonnal kiértékelésre kerül az összes feladat tesztkészletén, felépítve a teljes $T \times T$-s teljesítménymátrixot.

---

## 📐 Kiértékelési Metrikák

A kísérletek lezárásakor az $R \in \mathbb{R}^{T \times T}$ teljesítménymátrixból az alábbi kötelező continual learning mutatókat számítjuk ki és logoljuk:

* **Végső átlagos pontosság ($A_T$):** Az utolsó fázis után az összes feladaton mért tesztpontosság számtani átlaga.
* **Lépésenkénti átlagos pontosság ($A_i$):** Az $i$-edik feladat lefutása után az addig látott feladatok átlagos teljesítménye.
* **Visszamenőleges transzfer (Backward Transfer – BWT):** A korábban megtanult feladatok pontosságvesztésének mértéke a folyamat legvégére a frissen betanított csúcsértékhez képest.
* **Átlagos felejtés (Average Forgetting – $F$):** A tanítás során elért maximális pontosság és a legvégső pontosság különbsége feladatonként átlagolva.
* **Előreirányuló transzfer (Forward Transfer – FWT):** A még nem tanult feladatokon elért teljesítmény mind a nulláról betanított izolált modellekhez (*Single-task oracle*), mind a tanítás előtti *zero-shot* értékekhez viszonyítva.

## 🔬 3. Munkacsomag – Continual Learning módszerek

A `main.ipynb` 3. munkacsomag fejezete a felejtést aktívan csökkentő eljárásokat implementálja. Mind az öt continual ág egyetlen közös futtatókereten (`run_continual_experiment`) osztozik, így azonos kiértékelési protokoll mellett közvetlenül összehasonlíthatók.

| Módszer | Osztály / függvény | Erőforrásköltség |
|---|---|---|
| Sequential fine-tuning | `run_continual_experiment(method="sequential")` | – |
| Replay / exemplar memory | `ExemplarBuffer` (class-balanced, fix 2000 mintás keret) | memória |
| EWC | `EWC` (diagonális Fisher, online akkumuláció, λ = 5000) | plaszticitás |
| Partial freezing | `AdapterResNet18(use_adapters=False)` + `freeze_backbone` | – |
| Adapterek | `AdapterResNet18(use_adapters=True)`, zero-init 1×1 conv | paraméter (~3,1 % / feladat) |
| Joint training (felső referencia) | `run_joint_training` (round-robin batching) | – |

**Protokoll:** eredeti task sorrend, `seed = 42`, azonos optimizer és learning rate minden ágon. A validációs és teszt `DataLoader`-ek itt `drop_last=False` beállítással futnak, ezért a 3. munkacsomag `sequential` ága újra lefuttatja a baseline-t; a WP1 `sequential_baseline` számai nem vethetők össze közvetlenül az itteniekkel.

**Futásonként mentett kimenetek** a `results/` mappába:

```text
wp3_<módszer>_seed42_R_matrix.csv    # nyers T x T mátrix
wp3_<módszer>_seed42_config.json     # teljes konfiguráció + futásnapló (idő, paraméter, memória)
wp3_<módszer>_seed42_metrics.json    # A_T, BWT, felejtés, FWT
wp3_<módszer>_seed42_heatmap.png     # 300 DPI hőtérkép
wp3_joint_seed42_metrics.json        # joint felső referencia
wp3_method_comparison_seed42.csv     # összesítő táblázat (a mentett fájlokból regenerálható)
wp3_method_comparison_seed42.png     # pontosság és felejtés módszerenként
```

Az elméleti háttér és a kódban elkészült részek részletes leírása: `notes/3_munkacsomag_dokumentacio.pdf`.

---

## 👥 Csapat
**Csorba Csanád Benedek**

**Kovács Dávid Attila**

**Ugrai Gergő**

---

## 📁 Repository Mappastruktúra

```text
├── .gitignore                          # Kizárt segédfájlok (.idea, cache, modellek)
├── README.md                           # Projekt áttekintés és dokumentáció
├── 04_continual_learning_task_order.pdf# Hivatalos kutatási feladatkiírás
├── main.ipynb                          # Fő kutatási notebook (pipeline, tanítás, metrikák)
├── notes/                              # Beszkennelt kézzel írott kutatási feljegyzések
└── results/                            # Géppel olvasható és vizuális kísérleti kimenetek
    ├── sequential_baseline_seed42.json # Részletes metrikák strukturált JSON riportban
    ├── sequential_baseline_seed42.csv  # Mátrix és lépésenkénti pontosságok táblázata
    ├── single_task_reference.json      # Izolált Single-Task csúcsteljesítmények
    └── sequential_baseline_seed42_heatmap.png # 300 DPI publikációs hőtérkép

```

## 4. munkacsomag – első rész: replay memóriakeretek

A 200/1000/2000 mintás replay pilot terve és izolált futtatási belépési pontja elkészült. Korábbi részfutások találhatók a repóban; teljes, kilencfutásos CUDA-mérés és annak összesítője még nincs. Tanítás nélküli tervelőnézet: `python3 -B -m wp4`; tesztek: `python3 -B -m unittest discover -s tests -v`. A notebook végén található WP4 cella csak explicit függvényhívásra indít kísérletet, új eredménykönyvtárba. A tensorpayload-memória mérésének határai, a futtatási előfeltételek és a hátralévő munka: [WP4 dokumentáció](docs/WP4_REPLAY_BUDGET.md).


## 4. munkacsomag – accuracy/resource elemzés (replay)

A teljes kilencfutásos mérésből a CUDA notebook végén automatikusan CSV/JSON összesítés
és két PNG/SVG Pareto-panel készül: accuracy–bufferpayload és accuracy–naplózott idő.
Külön futtatás: `python -B -m wp4.resources --results-dir <teljes_futás> --output-dir <új_elemzés>`.
Az elemzés újra ellenőrzi a nyers eredményeket és külön mappába ír. A teljes, többmódszeres
összehasonlítás kódja is elkészült; a célgépen futtatandó mérések még hátravannak. [Definíciók és használat](docs/WP4_RESOURCE_ELEMZES.md).


## Teljes 4. munkacsomag – kódoldali készültség

A `wp4_teljes_cuda.ipynb` a teljes 21 futásos, azonos protokollú WP4 összehasonlítás belépési pontja.
Sequential / EWC / freezing / adapter és replay 200/1000/2000 × seed 42/43/44;
paraméter-, tensorpayload-, GPU-peak- és időnaplók, ellenőrzött raw eredmények, külön Pareto- és adapterábrák.
**Kódoldalon kész, kutatási mérésként még nem kész:** tanítás/RTX 5070 futás a célgépen történik.
[Teljes használat és mérési definíciók](docs/WP4_TELJES_FUTTATAS.md).
Tanítás nélküli ellenőrzés: `python -B scripts/check_wp4.py`.
A külön kilencfutásos replay notebook továbbra is használható, a `main.ipynb` nem a teljes WP4 belépési pontja.


A `negyedik_kész` kódoldali lezárás és a ténylegesen lefuttatott tanításmentes ellenőrzések:
[WP4 készültségi jegyzőkönyv](docs/WP4_KESZULTSEG.md). A célgépi tanítás és az empirikus eredmények még hátravannak.


## WP4 mérési kör lezárva; WP5 task similarity előkészítve

A `teszt2_5070` commitban a teljes 21 futásos CUDA WP4 mérés, az összes completed
státusz és az empirikus összesítés megvan. Az előző fejezetek "még hátravan"
megfogalmazásai a kódoldali lezárás időpontjának történeti állapotát írják le.
A modellcheckpointok `.pt` fájljai Gitből kizártak; a byte-alapú eredményhash-eknél
a Windows CRLF/Git LF különbség továbbra is archiválási korlát.
A [replay/EWC diagnosztika](docs/REPLAY_EWC_DIAGNOSZTIKA.md) nem módosítja a lezárt algoritmust.

Az új `wp5_task_similarity.ipynb` tanítás nélkül kapcsolja össze a két mentett
távolságmátrixot és a négy történeti WP2 sorrend eredményét. Run All alapból
előnézet; új CSV/JSON/PNG/SVG exporthoz `EXPORT_REPORT=True`. CLI: `python -B -m wp5`.
Ez egy seedes, előzetes elemzés, nem végső többseedes WP5 mérés.
[Definíciók, korlátok és következő lépések](docs/WP5_TASK_SIMILARITY.md).


## WP5 – végső célgépi kör előkészítve

Nyisd meg a `wp5_teljes_cuda.ipynb` notebookot a meglévő RTX Python 3.12 kernelben.
Run All alapból előnézet. Új teljes körhöz RUN_SIMILARITY=True és RUN_TRAINING=True:
500 train-minta/task similarity, négy változatlan sorrend × öt meglévő módszer ×
seed42/43/44, max10/patience3, teljes evaluation, friss runtime és seed minden futáshoz.
Ez 60 új célgépi futás; a korábbi eredményeket megőrzi. Nincs automatikus adat/súlyletöltés.
[Protokoll és használat](docs/WP5_VEGSO_FUTTATAS.md).
Tanításmentes ellenőrzés: `python -B scripts/check_wp5.py`.
A régi WP2 hiányosságait az új wrapper kezeli; a replay/EWC algoritmusa és a
lezárt WP4 kör nem változik. Végső single/joint referencia és módszerhangolás külön feladat.

## WP1–WP3 upgrade – végső referenciák és forgetting-görbék

A `wp123_referenciak_cuda.ipynb` alapból csak előnézet. Explicit RUN_REFERENCES=True
mellett 15 single-task és 3 joint tanítást, valamint 9 tanítás nélküli random-init
referenciát készít a célgépen, seed42/43/44, max10/patience3 mellett.
A `wp123.orders` a kész WP5 sorrendfutásokból többseedes rangsort, taskonkénti
görbéket és megfelelő referencia mellett helyes FWT/single learning gain/joint gap
összehasonlítást exportál. A régi notebook és eredmények változatlanok; a régi FWT
mezőket nem használjuk standard transzferként. A WP2 végső tanítása a WP5 gridben van.
[Protokoll, használat és korlátok](docs/WP123_UPGRADE.md).
Ellenőrzés tanítás nélkül: `python -B scripts/check_wp123.py`.

## WP4/WP5 upgrade – záró értékelés

A meglévő 21-run WP4 mérés ellenőrzött értékelése a `results/wp4_report_20270102`
mappában található; újraexport: `python -B -m wp4.measurement_report --results-dir <mérés> --output-dir <új_riport>`.
A `wp5_teljes_cuda.ipynb` végén az opcionális `EXPORT_CLOSING_REPORT` kapcsoló
elkészíti a teljes WP5 similarity–forgetting értékelést, több-sorrendes rangsort,
task-görbéket és megfelelő referencia mellett FWT/joint összehasonlítást.
Alapból False; nincs automatikus tanítás vagy adatletöltés.
[Használat, értelmezés és fennmaradó célgépi teendők](docs/WP45_LEZARAS.md).
