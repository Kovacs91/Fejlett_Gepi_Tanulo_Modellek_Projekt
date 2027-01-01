# WP5 – task similarity, task order és forgetting

## Elkészült első rész: mentett adatok összekapcsolása

A `wp5_task_similarity.ipynb` Run All tanításmentes előnézetet ad; export csak
`EXPORT_REPORT=True` mellett, új időbélyeges mappába történik. Ugyanaz a Python 3.12
VS Code-kernel használható, mint WP4-nél. Nincs MedMNIST-, modell- vagy súlyletöltés.

CLI (a repo gyökerében):

```bash
python -B -m wp5
python -B -m wp5 --output-dir results/wp5_historical_analysis_01 --plots
python -B -m unittest discover -s tests -p 'test_wp5_*.py' -v
```

A bemenet hat már meglévő fájl: a `task_distance_matrix.csv`,
`task_pixel_wasserstein_matrix.csv` és a similar_first / dissimilar_alternating /
random_order_1 / random_order_2 seed42 metrics JSON-ok. A két távolságmátrix
szimmetriáját, task-azonosságát, véges/nemnegatív értékeit és diagonálisát ellenőrizzük.
A sorrendek és per-task metrikák azonossága, valamint az átlagok konzisztenciája is ellenőrzött.
Nincs hiányzó futás vagy seed kitalálva, és nincs összekeverés a végső WP4 futásokkal.

Kimenet: JSON-riport, order-szintű táblázat, taskonkénti későbbi-exposure táblázat,
páronkénti távolságok, leíró Pearson/Spearman-együtthatók és opcionális PNG/SVG ábra.
Minden kimenet a mentett bemenetből regenerálható; az eredeti fájlok nem változnak.
Az export új mappát követel meg, hibás bemenetnél a mappa létre sem jön.
A JSON UTF-8, LF sorvégű; nincs automatikus tanítás és nincs felülírás.

## Definíciók

- Order-szintű közelség: a sorrend T-1 szomszédos taskpár-távolságának átlaga.
  Kisebb érték = átlagosan hasonlóbb szomszédok.
- Outcome: a történeti metrics JSON végső pontossága, average forgettingje és BWT-je.
- Taskonként: a következő task távolsága, a későbbi taskok átlagtávolsága és száma,
  valamint a mentett végső task-forgetting/BWT. Az utolsó task kimarad ebből a forgetting elemzésből.
- A Pearson/Spearman order-szintű, leíró együttható; konstans változónál null/üres érték,
  nem kitalált nulla korreláció. Nincs p-érték vagy függetlenséget feltételező szignifikanciateszt.

## Tényleges előzetes eredmény a történeti adatokból

| Sorrend | Feature adjacent distance | Pixel adjacent distance | Final accuracy (%) | Forgetting (pp) |
|---|---:|---:|---:|---:|
| similar_first | 0,35300 | 0,19480 | 39,6452 | 39,7385 |
| dissimilar_alternating | 0,449175 | 0,28735 | 49,8110 | 32,8069 |
| random_order_1 | 0,47960 | 0,272175 | 48,6148 | 32,6067 |
| random_order_2 | 0,41480 | 0,20730 | 43,2543 | 38,4424 |

Ebben a négy történeti futásban a kisebb szomszédtávolság nem járt kisebb felejtéssel.
A távolság és forgetting leíró Pearson-r-je feature esetén -0,9177,
pixel esetén -0,9873. Ez hipotézisgeneráló eredmény, nem bizonyítja, hogy a hasonlóság
növeli a felejtést. A `similar_first` címke nem a végső eredményekből újraválasztott sorrend;
a mentett távolság alapján is ez a legkisebb átlagos szomszédtávolságú vizsgált sorrend.

## Fontos korlátok és a végső WP5-höz még szükséges munka

1. A WP2 sorrenderedmények egy epoch és egy seed mellett készültek; evaluation drop_last=True.
   A jelenlegi 25. cella a seedet egyszer állítja be a teljes sorrendciklus előtt,
   nem inicializál azonos RNG-állapotból minden sorrendhez. A történeti futások pontos
   forrásverziója nincs manifesttel igazolva; ez a jelenlegi kód dokumentált korlátja.
2. A sorrendeknek nincs mentett nyers T×T CSV-je vagy teljes run-konfigurációja;
   a JSON-ok belső konzisztenciája ellenőrizhető, a teljes mérés független rekonstrukciója nem.
3. A két distance CSV generálási provenance-e hiányos. A jelenlegi feature helper
   `num_samples=500` argumentumát a loader nem használja; a backbone ImageNet-súlyokat
   kap, de 28×28, mean/std=0,5 inputot, nem a súlyok ajánlott preprocessingjét.
   A pixel-mátrix fix train-prefixből készül és eldobja a térbeli információt.
   A régi CSV-ket megőrizzük, nem állítjuk róluk, hogy ideális szemantikai hasonlóságot mérnek.
4. Négy kiválasztott sorrend, közös taskokkal és egy seed: nincs független ismétlés.
   A taskok helye, az utolsó task és az eltérő nehézség összekeveredhet a similarity hatásával.
   A taskonkénti végső forgetting több későbbi task eredménye, nem a következő pár izolált hatása.
5. Végső kutatási állításhoz legalább három sorrend × három független seed,
   egységes, teljes evaluation split és mentett konfiguráció/performance matrix szükséges.
   A WP4 már elfogadott max10/patience3 protokollját érdemes új, külön WP5 futásokban használni,
   a régi eredmények átírása nélkül. A sorrendek és distance-protokoll előre rögzítendők,
   kizárólag train-alapú similarityvel, test-alapú sorrend- vagy hiperparaméter-választás nélkül.
6. A similarity–forgetting kapcsolatot több sorrend/módszer felett is vizsgálni kell.
   A jelenlegi elemző nem indítja ezt a tanítást, és nem jelenti a teljes WP5 lezárását.

A következő implementációs rész ezért a train-only similarity-generálás reprodukálható
mintavétellel, explicit preprocessinggel és provenance-szel, majd az előre rögzített
sorrendfutások célgépi futtatási előkészítése. Addig a WP4 replay/EWC algoritmusok nem változnak.


## Tényleges ellenőrzés

A `.venv/bin/python -B scripts/check_wp5.py` parancs: **12 tests, OK, 0 skipped**. A tesztek lefedik a kézzel számolt távolságokat/exposure-t, a
ties/konstans korrelációkat, a hibás input elutasítását, az új mappás exportot,
a források változatlanságát, a CLI és notebook ML nélküli előnézetét és a
szintetikus PNG/SVG exportot. A teljes WP4 tesztcsomagot ebben a fázisban nem
futtattuk újra; WP4 algoritmuskód nem változott. A 233 követett korábbi
eredmény/notebook fájl a kiinduló HEAD-hez képest bájtszinten változatlan.


## Következő kódoldali rész elkészült

A `wp5_teljes_cuda.ipynb` már előkészíti a reprodukálható train-only similarityt
és a négy rögzített sorrend × öt módszer × három seed teljes célgépi körét.
Ez új protokoll, nem a régi egyseedes futások átírása. Az előzetes notebook
változatlanul használható. [Végső futtatás, kimenetek és korlátok](WP5_VEGSO_FUTTATAS.md).
A valódi similarity és tanítás továbbra is célgépi teendő.
