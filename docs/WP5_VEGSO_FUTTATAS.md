# WP5 – reprodukálható similarity és végső sorrendfutások előkészítése

## Miért folytatható most a WP5?

A WP4 célgépi mérés igazolta a jelenlegi közös runner működő útvonalát. A régi WP2
sorrendkísérletek azonban egy seed, egy epoch, drop_last=True evaluation és egyetlen
ciklus eleji seed-reset miatt nem adnak egységes végső összehasonlítást.
A külön WP5 wrapper ezeket a protokollhiányokat kezeli: új runtime és dataset-cache,
seed-reset minden method/order/seed futás előtt, teljes val/test split és a már
elfogadott max10/patience3 protokoll. Nem írja át a WP1–WP4 algoritmusokat vagy eredményeket.

A replay és EWC diagnosztikai korlátai megmaradnak. Az EWC jelenleg minibatch-átlaggradiens
négyzetével becsli a diagonális fontosságot, nem kanonikus mintánkénti empirikus Fisherrel.
A WP5 a meglévő implementációk sorrendérzékenységét vizsgálja; optimalizált EWC/replay,
valamint végső single-task/joint referencia külön munkát igényel. Ettől a similarity
és order vizsgálat elvégezhető, de a teljes projekt minden követelménye nem lesz automatikusan lezárva.

## Előre rögzített protokoll

A `configs/wp5_protocol.json` négy meglévő sorrendet tartalmaz változatlanul:
similar_first, dissimilar_alternating, random_order_1, random_order_2.
Öt módszer: sequential, replay, ewc, freeze, adapter. Seed: 42/43/44.
Ez összesen 60 függetlenül inicializált célgépi futás. A replay teljes kerete 2000 minta;
a WP4 több-budget összehasonlítását nem ismételjük meg minden sorrenden.
A 2000 az eredeti WP3 default, nem a WP4 tesztpontosság alapján kiválasztott keret.
A taskosztályok kanonikus sorrendje minden futásban azonos, csak a tanítás task-sorrendje változik.
Optimizer, learning rate, architektúra, metrikák és task-specifikus fejek a meglévő runnerből származnak.

A primary similarity 1D pixel-Wasserstein távolság, 500 egyenletesen, visszatevés nélkül
kiválasztott train képből/task, seed42 mellett. Minden task saját, nevéből és seedből
képzett RNG-t kap, ezért a feldolgozási sorrend nem változtatja az indexeket.
A uint8 intenzitásokat [0,1]-re skálázott eloszlásként kezeljük; a 256 binből számolt
CDF-különbség pontos empirikus 1D W1, nincs histogram-binning közelítés az uint8 gridhez képest.
Ez egyszerű pixel-proxy, nem szemantikai vagy térbeli hasonlóság.

Opcionális feature-cosine: helyi hivatalos `resnet18-f37072fd.pth` súlyfájl,
ImageNet1K V1 saját resize/crop/normalize preprocessingje, eval és inference_mode.
A súlyfájlt a kód nem tölti le; SHA256-prefixet és strict state_dict betöltést ellenőriz,
a teljes tényleges hash-t provenance-ként menti. None mellett feature-mérés nincs;
nem gyártunk hiányzó távolságot. A primary pixel-mérés önmagában teljesíti az egyszerű
dataset-hasonlósági elemzést.

A datasetek hivatalos MD5-je és train elemszáma ellenőrzött, a sample-indexek,
dataset SHA256-k, preprocessing, Python/package/source adatok és distance-CSV hash-ek mentettek.
A similarity snapshotnak ugyanazokból a dataset-byte-okból kell származnia, mint a tanításnak.
Sem similarityhez, sem sorrendválasztáshoz nem használunk tesztképeket vagy tesztpontosságot.

## Célgépi használat VS Code-ban

A meglévő Python 3.12 RTX-kernelben nyisd meg a `wp5_teljes_cuda.ipynb` fájlt.
Új csomagtelepítés nem szükséges a korábbi WP4-környezethez képest.
Alapból a Run All csak a tervet mutatja: RUN_SIMILARITY=False, RUN_TRAINING=False,
CHECK_CUDA=False. Nincs modell-létrehozás, dataset olvasás, letöltés vagy eredménymappa.

1. A teljes helyi NPZ-k legyenek `data/medmnist` alatt (a WP4 után már ott vannak).
2. Új körhöz állítsd RUN_SIMILARITY=True, RUN_TRAINING=True értékre a két kapcsolót.
3. FEATURE_WEIGHTS=None -> pixel similarity; optional feature-höz adj meg helyi hivatalos súlyfájlt.
4. GPU training előtt automatikus CUDA preflight történik; a kernel újraindítása ajánlott más futás után.
5. A notebook új időbélyeges `wp5_similarity_*` és `wp5_final_*` mappákat használ.
   Meglévő mappát nem folytat és nem ír felül. Korábbi similarity külön elérési úttal újra használható.

CLI (ezek a tanító parancsok a célgépre valók, fejlesztés közben nem futtattuk őket):

```bash
python -B -m wp5.train
python -B -m wp5.train --measure-similarity --output-dir results/wp5_similarity_01
python -B -m wp5.train --train --similarity-dir results/wp5_similarity_01 --output-dir results/wp5_final_01 --device cuda --threads 6
```

A CLI default csak tervelőnézet. A measure-similarity nem tanít és nem tölt le;
a train explicit kapcsolót, új output mappát és valid similarity-manifestet igényel.

## Kimenet és értelmezés

Futásonként nyers T×T matrix, config/run_log, metrics, heatmap, resources,
CPU state_dict checkpoint, végső újrakiértékelés és completed/failure JSON készül.
Az eredményeket a mentett nyers mátrixból függetlenül újraszámolja az ellenőrző.
Hiba vagy megszakítás failure rekordot hoz létre és leállítja a további futásokat.
Nincs resume/lock; egy output mappát egy folyamat használjon. Sikertelen mappát őrizd meg,
következő próbához új mappa szükséges.

Az `analysis/` mappában többseedes mean/sample-SD táblázat, módszerrangsor sorrendenként,
leíró similarity-korreláció és lépésenkénti interference tábla, valamint PNG/SVG ábra készül.
Az interference `R[i-1,j] - R[i,j]`: egy új task tanítása közben bekövetkező korábbi-task
pontosságromlás; negatív érték javulás. Ez külön elemzési mutató, nem a meglévő average forgetting
vagy BWT definíciójának módosítása. A végső forgetting/BWT továbbra is a WP4 metrikákkal azonos.
Az order-táblázat az első/utolsó taskot is közli, hogy a pozícióhatás látható maradjon.

A három seed a tanítás variabilitását méri, nem a similarity-mintavétel bizonytalanságát.
A négy sorrend közös taskokat tartalmaz; a korrelációk és interference párok nem független
kísérleti megfigyelések. Nincs automatikus p-érték, oksági állítás vagy test-alapú új sorrendválasztás.

Újraelemzés tanítás nélkül:

```bash
python -B -c "from wp5.final_analysis import export_final; export_final('results/wp5_final_01', 'results/wp5_analysis_01', plots=True)"
```

A `.gitattributes` kizárólag a jövőbeli `results/wp5_*/**` fájlok sorvégkonverzióját tiltja;
az új JSON/CSV-k UTF-8/LF formátumúak. A régi WP4 fájlok és hash-ek változatlanok.
A default WP5 mappaneveket használd archiváláshoz; saját más névhez külön Git attribute szükséges lehet.
A `.pt` modellek a meglévő .gitignore miatt nem kerülnek Gitbe: az eredeti célgépi
checkpointokat külön meg kell őrizni. Az offline ellenőrző jelzi, ha hiányoznak,
`require_checkpoints=True` mellett pedig elutasítja a hiányos archívumot.

## Mi nincs még igazolva?

A kód elkészült, de a valódi train-only similarity és a 60 célgépi tanítás még nem futott.
Nincs új empirikus WP5 eredmény. A tesztek izolált szintetikus adatokkal és tanítatlan
miniatűr modellekkel dolgoznak; a valódi trainer és dataset hozzáférés helyettesített.
Az optional encoder tesztje valós offline load/preprocessing/inference útvonalat használ,
de szintetikus checkpointtal és helyettesített modellel, nem hivatalos előtanított súlyokkal.
Végső tudományos következtetés csak a célgépi futások, ellenőrzések és eredményértelmezés után készülhet.


## Lefuttatott tanításmentes ellenőrzések

- `.venv/bin/python -B scripts/check_wp5.py`: 31 tests, OK, 0 skipped.
- `.venv/bin/python -B scripts/check_wp4.py`: 98 tests, OK, 0 skipped, 14.704 s.

A WP5 tesztek lefedik a seed/sorrend/protokoll validációját, a train-only samplinget,
a kézzel számolt W1/cosine értékeket, a provenance-hibák elutasítását, a helyi
encoder inference útvonalát, a 60 futásos vezérlést és a hibánál leállást.
A 60-run teszt mockolt trainer/adat mellett valódi CPU checkpointokat és táblázat/ábra
exportot készít izolált ideiglenes könyvtárban; optimizer és backward nem fut.
A Notebook Run All előnézetét importált Torch/MedMNIST nélkül is ellenőrizzük.
A WP4 tesztlista továbbra is kizárja a tanító torch integration teszteket.
254 korábbi eredmény/notebook/WP4 forrásfájl SHA256-ja egyezik a kiinduló 12e99f8 állapottal.

## WP5 záró értékelő upgrade

A teljes mérés után `wp5.closing_report` kapcsolja össze a similarity-eredményeket
a WP1–WP3 sorrend/referencia elemzővel. A notebook végén `EXPORT_CLOSING_REPORT=False`
alapértékkel opcionális, tanításmentes export található. REFERENCE_DIR=None mellett
nincs FWT/joint állítás. Azonos távolság és hiányzó checkpoint külön jelölt.
[Protokoll, használat és célgépi teendők](WP45_LEZARAS.md).
