# VS Code és RTX 5070: WP4 notebook futtatása

Célgép: Ryzen 7 7800X3D, RTX 5070, 32 GB RAM. Windows és Linux x86_64 támogatott.
A célhardveren a futás még nincs ellenőrizve; a laptopon ebben az előkészítési lépésben nem tanítunk.

## 1. Első előkészítés a célgépen

Telepíts Python **3.12**-t, Git-et, VS Code-ot és az RTX 5070-et támogató friss NVIDIA-drivert.
A PyTorch saját CUDA runtime-ot tartalmazó wheeljeit használjuk; külön CUDA Toolkit nem szükséges.
A VS Code ajánlott bővítményei: Python, Pylance, Jupyter (a repository ajánlásként tartalmazza őket).

Pull/clone után válaszd a `feature/remaining-research-tasks` ágat, majd VS Code-ban
**File > Open Folder**: a repository gyökérmappája, ahol a `wp4_cuda.ipynb` található.
A megosztott `.vscode` fájlok a kernel munkakönyvtárát ehhez igazítják.

A VS Code termináljában, a repository gyökeréből:

Windows:

```powershell
py -3.12 scripts/setup_cuda.py
```

Linux:

```bash
python3.12 scripts/setup_cuda.py
```

Alternatíva: **Terminal > Run Task > Setup CUDA notebook environment**.
A script elkészíti a `.venv` környezetet, telepíti a hivatalos `torch==2.9.1+cu128` és
`torchvision==0.24.1+cu128` CUDA 12.8 csomagokat, a projekt függőségeit és az ipykernelt.
Ellenőrzi a függőségeket, és a kernelt **a virtuális környezetbe**, nem a globális felhasználói listába regisztrálja.
Nem tölt le MedMNIST adatokat és nem tanít. Ismeretlen vagy más Python-verziójú `.venv` esetén leáll;
ilyen környezetet nem ír felül. A telepítés internetet igényel.

## 2. Notebook és kernel kiválasztása

Nyisd meg a **`wp4_cuda.ipynb`** fájlt. Jobb fent **Select Kernel > Python Environments**:
a projekt `.venv` környezete. Interpreter: Windows `.venv/Scripts/python.exe`, Linux `.venv/bin/python`.
A kernel neve `CL MedMNIST (RTX 5070)` lehet. Ha nem látszik, válaszd az interpretert kézzel,
majd Reload Window. Nem kell PowerShell-aktiválóscriptet futtatni.

**Run All** az alapértelmezett `RUN_EXPERIMENTS = False` mellett:

- ellenőrzi a Python-verziót és a projektgyökeret;
- CUDA-inferenciával ellenőrzi a mátrixszorzást és konvolúciót, és kiírja a tényleges GPU-adatokat;
- megjeleníti a kilenc elfogadott futást;
- nem indít tanítást, nem tölt le adatot és nem hoz létre eredménymappát.

GPU-hiba esetén nincs CPU-visszaesés. Ellenőrizd a drivert, a kiválasztott kernelt és a `+cu128`
PyTorch-verziót. A scriptben rögzített Windows/Linux Python 3.12 wheeljei elérhetőségét a hivatalos
PyTorch indexen ellenőriztük; tényleges RTX 5070 futást itt nem végeztünk.

## 3. A mérés tudatos indítása

A célgépen állítsd `RUN_EXPERIMENTS = True` értékre a kapcsolót, és futtasd újra a notebookot.
A teljes 200/1000/2000 × seed 42/43/44 rács fut, taskonként legfeljebb 10 epoch,
early stopping patience 3 és a legjobb validation lossú állapot visszaállításával.
Az optimizer, batchméret, task-sorrend és metrikák az elfogadott konfigurációkból származnak.
A CPU-szálszám 6; a gyorsításért a CUDA eszköz felel. A test split nem választ modellt.

Az első futás letölti a hivatalos adatokat a `data/medmnist` mappába. Új, UTC-időbélyeges
`results/wp4_replay_cuda_*` mappa készül; meglévő mappa esetén a futtató elutasítja az írást.
A korábbi laptopos részfutások fájljai megmaradnak. A mérés időigényét célhardveres futás nélkül nem becsüljük meg.

A GPU előtt beállítjuk a `CUBLAS_WORKSPACE_CONFIG` értékét, bekapcsoljuk a determinisztikus algoritmusokat,
kikapcsoljuk a cuDNN benchmarkot és a TF32-t. Ha CUDA már korábban inicializálódott megfelelő beállítás nélkül,
**Restart Kernel** szükséges. Ezek a feltételek nem garantálnak CPU/GPU közötti bitazonos eredményeket.

## 4. Kimenetek és megszakítás

A futtató menti a tervet, környezetadatokat, tényleges csomagverziókat, forráshasheket, adatsplit-ellenőrzést,
futásstátuszokat, naplót, mátrixokat, metrikákat, hőtérképeket és végső checkpointokat.
A teljes kilenc futás után önálló ellenőrzés, `verification.json` és `budget_summary.json` készül;
a notebook csak a ténylegesen létező összesítőt jeleníti meg.

Megszakított mérés checkpointból folytatása nincs megvalósítva. Új notebookfuttatás új kimeneti mappát választ.
Különböző gépek vagy részfutások eredményeit nem egyesítjük automatikusan végső mérésként.
Az adatfájlok, checkpointok és `.venv` Gitből kizártak. A generált eredményeket csak áttekintés után add hozzá.

A `requirements-wp4.lock.txt` korábbi **macOS arm64** környezetleltár, nem Windows/Linux CUDA lock.
A CUDA csomagok külön rögzítettek; az aktuálisan telepített teljes csomaglista a
`.venv/installed-requirements-history.txt` fájlba kerül. A későbbi futás saját `environment.json`
fájlja rögzíti a használt tudományos csomagok verzióit. A teljes függőségrendszer nincs keresztplatformosan lockolva.

Parancssori, tanítás nélküli CUDA-ellenőrzés a megfelelő környezet Pythonjával: `python -B -m wp4.train --check-cuda`.
A `main.ipynb` a korábbi teljes kutatási notebook; ne annak Run All műveletével indítsd ezt a WP4 mérést.

## Tanítás nélküli fejlesztői ellenőrzés

Az új tesztek a telepítést és CUDA-t helyettesített hívásokkal, a notebookot ideiglenes könyvtárban ellenőrzik:

```bash
python -B -m unittest discover -s tests -p test_wp4_cuda.py -v
python -B -m unittest discover -s tests -p test_wp4_setup.py -v
python -B -m unittest discover -s tests -p test_wp4_cuda_notebook.py -v
```

Ezek 20 tesztet jelentenek; az előkészítéskor Python 3.12 alatt mind sikeres volt.
A meglévő, tanítást nem végző regressziós tesztekkel együtt 51 kiválasztott teszt is sikeresen lefutott.
Ez nem teljes tesztcsomag vagy célhardveres CUDA-igazolás. A tényleges tanító integrációs teszteket és
MedMNIST tanításokat ebben a munkafázisban nem indítottuk el.


## Replay Pareto-elemzés a mérés után

A notebook végén külön elemzőcella újra ellenőrzi a teljes kilencfutásos mérést, és új
`*_resources` testvérmappába exportálja a CSV/JSON táblázatokat, valamint a 300 DPI PNG és SVG ábrákat.
Payload–accuracy és naplózott idő–accuracy front készül; a hibasávok seed mintaszórások.
A `RUN_EXPERIMENTS = False` előnézet továbbra sem hoz létre jelentésmappát.
A pontos költségdefiníciók és a külön újragenerálás: [WP4 resource elemzés](WP4_RESOURCE_ELEMZES.md).


## Teljes WP4 a replay-vizsgálaton túl

A teljes 21 futásos módszer/resource összehasonlításhoz a **`wp4_teljes_cuda.ipynb`** notebookot nyisd meg.
Ugyanazt a kernelt és előkészítőscriptet használja. Alapértelmezésben ez is csak GPU-check/tervelőnézet;
a tanítást a célgépen a `RUN_EXPERIMENTS = True` engedélyezi.
[Teljes WP4 használat, költségdefiníciók, kimenetek](WP4_TELJES_FUTTATAS.md).
Tanítás nélküli ellenőrzés: `python -B scripts/check_wp4.py` vagy a megfelelő VS Code task.
