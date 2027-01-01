# Teljes 4. munkacsomag – tanítás nélkül elkészült kód

A WP4 három feladata kódoldalon elkészült: replay-budget változtatás,
adapterparaméterek elszámolása, közös accuracy/resource összehasonlítás és Pareto-front.
**Ez nem kész kutatási mérés:** a teljes 21 futás és a tényleges RTX 5070 ellenőrzés a célgépen vár végrehajtásra.
A korábbi laptopos részfutásokat nem nevezzük végső eredménynek és nem keverjük ide.

## VS Code / RTX 5070 belépési pont

Python 3.12, Git, friss NVIDIA-driver, VS Code Python és Jupyter bővítmény szükséges.
A `feature/remaining-research-tasks` ág használata szükséges. A célgépen Git fetch után
`git switch feature/remaining-research-tasks`, majd `git pull --ff-only origin feature/remaining-research-tasks`.
Nyisd meg a teljes repository gyökerét, majd a terminálban:

Windows:

```powershell
py -3.12 scripts/setup_cuda.py
```

Linux:

```bash
python3.12 scripts/setup_cuda.py
```

Nyisd meg a **`wp4_teljes_cuda.ipynb`** fájlt, Select Kernel: a projekt `.venv` környezete.
A **Run All** alapértelmezésben (`RUN_EXPERIMENTS = False`) csak CUDA-inferenciaellenőrzést és
21 futásos tervelőnézetet végez. Nem tölt le adatot és nem hoz létre eredménymappát.
A célgépen a kapcsoló `True` értéke indítja a tanítást, majd a nyers ellenőrzést és ábraexportot.
Restart Kernel ajánlott: a cuBLAS beállítást CUDA inicializálás előtt kell megadni.
Külön CUDA Toolkit nem kell a hivatalos cu128 wheelhez. [Környezetútmutató](VSCODE_CUDA.md).

A `wp4_cuda.ipynb` továbbra is a külön kilencfutásos replay-belépési pont.
A `main.ipynb` régi Run All művelete az 1–3. munkacsomag pilotjait futtatja és régi fájlnevekre írhat;
a teljes WP4-hez ne azt használd.

## Előre rögzített mérési rács

Hét változat × seed 42/43/44 = **21 független új modell**:

- Sequential fine-tuning.
- Replay: 200, 1000 és 2000 teljes mintás keret.
- EWC: a meglévő lambda=5000, Fisher-batches=50 implementáció.
- Freezing: a meglévő backbone-fagyasztás az első task után.
- Adapter: a meglévő task-specifikus adapterek, ugyanezzel a fagyasztással.

A sorrend PathMNIST → DermaMNIST → OCTMNIST → PneumoniaMNIST → OrganAMNIST.
A modell véletlenül inicializált ResNet-18, task-specifikus fejekkel. Adam, LR=0.001,
batch=128, eredeti ToTensor/Normalize, train drop_last=True, val/test drop_last=False.
Max. 10 epoch/task, validation-loss early stopping patience=3, min_delta=0; a legjobb állapot visszaállítása.
Ez a korábban elfogadott végső keret alkalmazása a közös összehasonlításhoz; a WP3 egyepochos
pilot konfigurációja és a tanítási algoritmusok változatlanok. Az új `configs/wp4_comparison_final.json`
csak a módszer/budget/seed rácsot definiálja. Nem használ teszteredményt beállításválasztásra.

A közös elemzésbe nem kerül joint upper reference vagy régi single-task referencia:
a meglévő pilot referenciák más protokollúak. A referenciaalapú FWT nincs a WP4-rangsorolásban.
A task-order érzékenység és a similarity vizsgálata külön munkacsomag; itt egy fix sorrendet hasonlítunk.

## Parancssori használat

A megfelelő `.venv` Pythonjával, a repository gyökeréből (Windows interpreter: `.venv/Scripts/python.exe`,
Linux: `.venv/bin/python`; az alábbi `python` ezt a kiválasztott interpretert jelenti):

```bash
python -B -m wp4.comparison_plan
python -B -m wp4.train --comparison
python -B -m wp4.train --check-cuda
python -B -m wp4.train --comparison --train --device cuda --threads 6 --download --output-dir results/SAJAT_UJ_WP4_FUTAS
python -B -m wp4.train --verify-only --output-dir results/SAJAT_TELJES_WP4_FUTAS
python -B -m wp4.comparison_resources --results-dir results/SAJAT_TELJES_WP4_FUTAS --output-dir results/SAJAT_UJ_WP4_ELEMZES
```

Az első két parancs csak stdlib tervelőnézet; a CUDA-check mátrixszorzást/konvolúciót ellenőriz, nem tanít.
A nevek helyőrzők. A `--train` művelet kizárólag tudatosan, a célgépen indítandó.
A `--download` a hivatalos MedMNIST adatokat a `data/medmnist` mappába tölti; a checksumokat/splitméreteket auditáljuk.
Minden futás új mappába megy. Resume és kézzel összekevert részfutások importja nincs megvalósítva.
`--no-plots` a külön elemzőparancsnál CSV/JSON-only módot ad, Matplotlib nélkül.

## Paraméter- és memóriaelszámolás

Minden fázis naplózza a total/trainable/backbone/head és taskonkénti adapterparamétereket,
a teljes adapter/backbone arányt, modellparaméter- és modellbuffer-tenzorbyte-okat.
A fejek és adapterek **előre allokáltak**; a teljes paraméterszám emiatt nem nő taskról taskra.
A látott taskok adapterparaméterszáma külön leíró adat, nem dinamikus allokáció.
A notebook és az ábra ezt a különbséget kifejezetten megjeleníti.

A közös persistent tensor payload a következők összege, minden esetben tényleges numel × element_size alapján:
modellparaméterek + modellbufferek + replay képek/címkék + EWC Fisher/referencia-tenzorok.
Nem tartalmaz optimizer-állapotot, gradienst, aktivációt, Python-objektumokat vagy dataset-cache-t.
Ezek egy részét a CUDA max allocated peak tartalmazza; a max reserved peak külön szerepel.
A CUDA-csúcsstatisztikát futás előtt reseteljük és időmérés előtt/után synchronize történik.
CPU/MPS esetén a CUDA-mezők null értékűek, nem kitalált nullák.

Process RSS high-water mérhető Windows/Linux/macOS alatt, ha az OS API elérhető.
Ez **a folyamat teljes élettartamának csúcsa**, nem resettable per-run; ezért nem Pareto-tengely.
Elérhetetlensége null. Részben hiányzó RSS-adatokból nem számítunk részhalmazátlagot;
az elérhető megfigyelések számát jelöljük, a többi fő összehasonlítást ez nem blokkolja. A mért wrapper-idő a runner-hívást fogja át: modellépítés, meglévő adat-hozzáférés,
tanítás, kiértékelés és runner-mentés. A kezdeti hivatalos adat-audit/letöltés, végső extra újrakiértékelés,
checkpoint-mentés és közös jelentésexport ezen kívül van. Nem FLOP/isolált compute-benchmark.
A végrehajtási sorrend, cache és warm-up befolyásolhatja az időt; ezeket a leíró időadatokat nem szignifikanciatesztként használjuk.

## Mentés, ellenőrzés és ábrák

A futásmappa tartalmazza a verziózott tervet, teljes környezet/csomagverzió- és forráshash-leltárt,
MD5/SHA-256 data manifestet, training.log-ot, futásonkénti státuszt/failure rekordot,
5×5 mátrixot, konfigurációt, metrikákat, hőtérképet, paraméter-/erőforrásprofilt,
végső CPU checkpointot és a teljes tesztspliten végzett külön újrakiértékelést.
A `_resources.json` környezet- és data-manifest hash-e ugyanahhoz a mappához kötött;
elutasítjuk a hiányos rácsot, eltérő konfigurációt, paraméterösszeget, provenance-t vagy CUDA-könyvelést.
A completed státusz előtt ellenőrizzük a raw mátrixot/metrikákat és az erőforrásokat.
A teljes 21 futás után `verification.json` és `comparison_summary.json` készül.

Az elemzés újra a raw fájlokból dolgozik, nem a summary kész értékeit másolja:
`resource_analysis.json`, `resource_comparison.csv`, `method_accuracy_resource_pareto.png/svg`
és `adapter_parameter_allocation.png/svg` kerül egy új testvérmappába.
A PNG-k 300 DPI-sek, az SVG-k vektorosak. A payload a táblázatban byte, az ábrán MiB;
paraméterek és másodpercek külön tengelyeken szerepelnek, nem adjuk össze őket mesterséges költséggé.

Külön Pareto-front: accuracy–persistent tensor storage, accuracy–allocated model parameters,
accuracy–observed wall time; CUDA esetén accuracy–allocated GPU peak is.
Dominancia: legalább akkora mean accuracy, legfeljebb akkora mean resource, legalább egy szigorú javulással.
Azonos célértékek mind megmaradnak. A hibasáv seed-mintaszórás, nem CI; nincs szignifikanciateszt vagy automatikus „legjobb budget” választás.

Hibás bemenet esetén nem jön létre elemzésmappa. I/O-hiba részleges új jelentést hagyhat,
melyet nem írunk felül. Megszakítás (`KeyboardInterrupt`/`SystemExit`) failure rekordot kap, és
nem indítja a későbbi futásokat. Újraindításhoz új mappa kell. A csomag nem valósít meg resume/lock rendszert.
A hash-ellenőrzés nem bizonyít CPU/GPU közötti numerikus azonosságot vagy kézzel módosított metaadatok hitelességét.

## Tanítás nélküli elfogadási ellenőrzés

```bash
python -B scripts/check_wp4.py
```

VS Code task: **Check WP4 without training**. A tesztfuttató explicit fájllistája kihagyja
`test_wp4_torch_integration.py` tanító tesztjeit. Paramétereket tanítatlan modelleken ellenőriz,
az orchestrationben apró tanítatlan modellek és helyettesített runner/data szerepel; nem történik optimizer/backward.
A Pareto-exportok szintetikus, kézzel számolt fixture adatokat használnak, nem klinikai mérési eredményeket.
A hiányzó függőség miatt kihagyott teszt külön skipped jelölést kap.

A tényleges RTX 5070 tanítás, CUDA-hardware teszt, teljes raw eredménysorozat és annak tudományos
értelmezése a célgépi futtatás után végezhető el. A teljes projekt többi munkacsomagját ez a notebook nem futtatja.
