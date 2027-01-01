# WP4 – replay budget, végső mérési protokoll

## Előre rögzített döntések

A felhasználó több seedes végső mérést választott a pilot helyett, és elfogadta a legfeljebb 10 epoch/task, patience 3 keretet. A teljes rács kilenc futás: 200/1000/2000 teljes bufferkapacitás × 42/43/44 seed. A két további seed előre választott független PRNG-indulóállapot; egyik seedet sem teszteredmények alapján választottuk.

A taskok sorrendje változatlan: PathMNIST, DermaMNIST, OCTMNIST, PneumoniaMNIST, OrganAMNIST. A modell a notebook véletlenül inicializált ResNet-18 backbone-ja task-specifikus fejekkel. Adam, learning rate 0.001, batch size 128, eredeti ToTensor/Normalize transzformáció, class-balanced replay és a replay loss változatlan. A train loader megtartja a meglévő `drop_last=True` szabályt; a val/test loader `drop_last=False`. Az effektív train-mintaszámokat a data manifest külön dokumentálja.

A konfiguráció a `main.ipynb` WP3-konstansaira épül, a `configs/wp4_final_protocol.json` kizárólag az epochlimitet és early stoppingot módosítja. A `configs/wp4_replay_final.json` rögzíti a rácsot. A végső terveknél ellenőrzés történik a legalább három seedre, minden budget–seed pár meglétére és az elfogadott stopping-beállításokra.

## Validációs modellválasztás

Taskonként a legkisebb validációs lossú modellállapotot tartjuk meg, három egymást követő javulás nélküli epoch után leállunk, legfeljebb tíz epochot futtatunk. `min_delta=0`. A kritérium a meglévő evaluator négy tizedesre kerekített loss-értéke; a metrikafüggvény definícióját nem változtattuk meg. Az új stopping objektum egy önálló CPU-másolatban megőrzi a legjobb paramétereket és BatchNorm állapotot, majd visszaállítja őket a buffer frissítése és a fázis utáni tesztelés előtt.

A tesztsplit nem vesz részt modellválasztásban, seed- vagy budgetválasztásban. Minden task tanítása után a notebook meglévő protokollja szerint az összes task tesztfelosztásán értékelünk. Az optimizer továbbra is újrainicializálódik a taskok elején.

## Futtatás

A repository gyökeréből, a lock fájl szerinti `.venv` környezetben:

```bash
.venv/bin/python -B -m wp4.train
.venv/bin/python -B -u -m wp4.train --prepare-data
.venv/bin/python -B -u -m wp4.train --train --output-dir results/wp4_replay_final_01 --device mps --threads 6
.venv/bin/python -B -m wp4.train --verify-only --output-dir results/wp4_replay_final_01
```

Az első parancs csak tervelőnézet. A prepare-data az öt hivatalos 28×28 MedMNIST2D NPZ-t tölti le a `data/medmnist` könyvtárba és auditálja őket. A train külön explicit művelet, és új output könyvtárat követel meg. A példa könyvtárnév csak egyszer használható. A korábbi eredménykönyvtárak nem íródnak felül.

Az MPS futáshoz az adott folyamatban elérhető Apple gyorsító szükséges. Az elindított végső mérések előtt valódi MPS ResNet-18/Adam/backward teszt futott determinisztikus algoritmusokkal. CPU is választható, de egy kísérletrácson belül minden futásnak ugyanazon eszközön és környezetben kell történnie. A végső futtató bekapcsolja a PyTorch determinisztikus algoritmusait, és rögzíti az eszközt, szálbeállításokat, forrásfájl-hasheket, Git HEAD-et és dirty állapotot.

## Adat- és eredményellenőrzés

Az adatok a MedMNIST 3.0.2 metaadataiban megadott Zenodo-forrásból származnak. A data manifest rögzíti a hivatalos MD5-t, a tényleges MD5/SHA-256-t, fájlméretet és a teljes train/val/test mintaszámokat. Eltérő checksum vagy split-méret esetén a futás hibát jelez.

Futásonként nyers 5×5 performance matrix CSV, teljes konfiguráció és erőforrásnapló JSON, metrikák JSON, heatmap PNG és completed/failure státusz keletkezik. A konfigurációhash a futásnévben is szerepel. A végső modell CPU-súlyai külön `.pt` checkpointba mentődnek; ezek a Gitből kizártak. A checkpoint checksumját és a teljes tesztspliteken végzett külön végső újrakiértékelés eredményeit JSON tárolja.

A `wp4.verification` a mentett CSV-ből függetlenül ellenőrzi a végső átlagpontosságot, BWT-t és forgettinget, a taskcímkéket, bufferkapacitást, mintaszámokat/indexeket, tenzorbyte-elszámolást, early stopping státuszt és a PNG-szignatúrát. A teljes rács után `verification.json` és `budget_summary.json` készül, budgetenként három seed átlagával és **mintaszórásával**. A státusz csak sikeres futás és a kötelező fájlok ellenőrzése után completed.

## Értelmezési határok

A WP3 seed42/egyepochos pilot eredményei nem azonos protokollú referenciák, ezért nem keverjük őket a végső mérésbe. Az első pont ugyanazon fix task-order melletti replay-budget változtatás; nem ad módszerrangsort vagy több sorrenden végzett következtetést.

A régi metrikák `forward_transfer_pre` mezője megmarad, de referencia nélküli tanítás előtti pontosságként kezelendő. Referenciaalapú FWT nem kerül az új összesítésbe. A buffer tenzorpayloadja nem teljes folyamat- vagy GPU-csúcsmemória. A Pareto-front és az adapteres accuracy–resource összehasonlítás a 4. munkacsomag harmadik pontjának feladata.


## Frissítés: teljes WP4 kódoldali összehasonlítás

A korábbi pilot/replay leírás mellett elkészült a teljes, azonos protokollú 21 futásos
módszer-összehasonlítás kódja, paraméter- és erőforrásprofilokkal, Pareto- és adapterábrákkal.
Belépési pont: `wp4_teljes_cuda.ipynb`. [Aktuális teljes útmutató](WP4_TELJES_FUTTATAS.md).
A tényleges célgépi mérések még hátravannak; a régi pilot eredmények továbbra sem kompatibilis végső referenciák.
