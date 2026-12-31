# WP4 – CPU-integráció ellenőrzése

Ez engineering ellenőrzés szintetikus adatokkal, nem MedMNIST-kutatási eredmény.

## Végrehajtott tesztek

Környezet: a repository `.venv` környezete, Python 3.12.14, PyTorch 2.9.1, torchvision 0.24.1; CPU. Csomagverziók: `requirements-wp4.lock.txt`.

```bash
.venv/bin/python -B -m unittest discover -s tests -v
```

A javítás utáni tényleges eredmény: **28 teszt, 10.498 másodperc, OK, exit code 0**. Ebből 23 korábbi alapteszt és 5 új PyTorch-integrációs teszt. A futás során Matplotlib font-cache és Arial betűvastagság figyelmeztetések jelentek meg; nem okoztak teszthibát. Az első integrációs futás az új runtime névteréből hiányzó `json` miatt hibázott; a bejegyzést pótoltuk, az ismételt futás sikeres volt.

## Mit igazol az öt új teszt?

- A runtime betöltése nem hoz létre eredménykönyvtárat, modellt vagy adatkészletet; a névterek konfigurációja és cache-e különálló.
- Valódi ResNet-18 és Adam esetén az aktív task-fej gradienst és súlyfrissítést kap, az inaktív fej nem módosul; a fejek kimeneti mérete helyes.
- Két szintetikus task tényleges replay-tanítása lefut. Csak a dataset-hozzáférés helyettesített; a modell, loss, backward, optimizer, buffer, evaluator és mentőfüggvények a notebookból származnak.
- Mindkét fázis után mindkét task teljes, öt mintás test-felosztása kiértékelődik, beleértve a részleges utolsó batchet. Az előző taskból két valódi replay minibatch kerül a második task tanításába.
- A CSV mátrix egyezik a visszaadott mátrixszal; a mentett végső átlag és BWT a mátrixból ellenőrzött. A végső modell külön újrakiértékelése egyezik az utolsó sorral. Config JSON és PNG visszaolvasás is történik.
- A buffer tárhelye öt taskon, 5/7/12/200/1000/2000 kapacitásokkal korlátozott. A tárolt képek/címkék megfelelnek a train-indexeknek; a régi indexek helyes kezdőszelete marad meg.
- Float16 és float32 mellett a képek és int64 címkék byte-számítása pontos; azonos seed, adatok és hívási sorrend azonos indexeket és replay minibatch-eket ad.

Minden eredményfájl izolált ideiglenes könyvtárban keletkezik, amelyet a tesztek eltávolítanak. Adatletöltés nem történik.

## A tárhelyhiba reprodukciója és javítása

A javítás előtt a célzott `test_buffer_releases_trimmed_storage_and_preserves_selected_samples` teszt **mind a hat kapacitásnál elbukott**, már a második task után. A 12 mintás esetben 112 992 byte payloadhoz 169 488 byte megtartott tárhely tartozott. A szeletelés nézetet készített a nagyobb eredeti tensorstorage-ra.

A javítás mindkét levágott tenzornál `.clone()`-t használ. Egy külön, ténylegesen futtatott 12 mintás reprodukció javítás után:

| Taskok száma | Tárolt minták | Payload (byte) | Megtartott tárhely (byte) |
|---|---:|---:|---:|
| 1 | 12 | 112 992 | 112 992 |
| 2 | 12 | 112 992 | 112 992 |
| 3 | 12 | 112 992 | 112 992 |

Ez a buffer által birtokolt kép- és címketárhelyet igazolja. Nem process RSS, GPU peak vagy másolás közbeni csúcsmemória; az allocator, modell, optimizer, indexlisták és dataset-cache nem részei a számnak.

## Ami nincs igazolva

CUDA/MPS-viselkedés, teljes MedMNIST-adatokon három budget lefutása, több seedes kutatási eredmények, teljes folyamatmemória és Pareto-elemzés. A kutatási protokollt, task-sorrendet, metrikadefiníciókat és mintavételi algoritmust ez a javítás nem változtatja meg.
