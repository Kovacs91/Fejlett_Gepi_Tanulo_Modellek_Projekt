# WP4 első rész – replay memóriakeretek

Ez a rész a memóriakeret változtatásának végrehajtható infrastruktúráját adja. **Nem tartalmaz új tanítási eredményeket, és nem zárja le a 4. munkacsomagot.**

## Kísérleti terv

A `configs/wp4_replay_budget.json` három teljes replay-kapacitást definiál: 200, 1000 és 2000 minta. A 2000 a WP3 meglévő kerete; a két kisebb keret a memória csökkentését vizsgálja. Ezek mintaszámok, nem MB-korlátok. Minden kereten ugyanaz az öt task, ugyanaz a sorrend, class-balanced mintavétel, optimizer és kiértékelés fut. A keret az addig látott taskok között egyenlően oszlik meg, egészrészes osztással; a tényleges tárolt mennyiség kisebb is lehet.

Az alapbeállítás közvetlenül a notebook `WP3_CONFIG` értékéből származik. A jelenlegi pilot seedje 42, taskonként 1 epoch. Ez a meglévő engineering protokoll megtartása; nem a több seedet igénylő végső kutatási protokoll teljesítése. A terv seedlistája bővíthető, de az új tudományos futási beállításokat külön kell elfogadni.

## Ellenőrzés tanítás nélkül

A repository gyökeréből:

```bash
python3 -B -m wp4
python3 -B -m unittest discover -s tests -v
```

Az első parancs JSON-tervet ír a standard kimenetre; nem hoz létre fájlt, nem importál PyTorch-ot, és nem hajtja végre a notebook celláit. Csak a három WP3 konfigurációs konstans literális értékeit és egymásra hivatkozásait olvassa. Az alaptesztek szintetikus artefaktumokkal és tensorhelyettesítőkkel dolgoznak. A `.venv` környezetben a `test_wp4_torch_integration.py` ezen felül valódi CPU/PyTorch-tanítást és mentést ellenőriz szintetikus taskokon; PyTorch nélkül ezek a tesztek kihagyásként jelennek meg, nem sikeres ellenőrzésként. MedMNIST-kutatási eredményt egyik teszt sem szolgáltat.

## Későbbi tanítási belépési pont

A notebook végén az új WP4 cella létrehozza a `WP4_BUDGET_PLAN` tervet és a `run_wp4_replay_budgets(output_dir)` függvényt. Az utóbbit **külön, kifejezetten** kell meghívni. A függvény a már meglévő `run_continual_experiment` replay ágát használja; előfeltétele a notebook importjainak és a közös WP3 konfiguráció-, modell-, buffer-, trainer-, metrika- és runner-definícióinak betöltése. A korábbi kísérletindító cellákat ne futtasd a WP4 előkészítéséhez: azok korábbi eredménynevekre írhatnak.

```python
wp4_status = run_wp4_replay_budgets("results/wp4_replay_budget_pilot_01")
```

A példahívás a notebookban komment marad. A könyvtárnak még nem szabad léteznie. Minden futás külön konfigurációhash-t tartalmazó nevet kap. Mentés: terv, futásonként config/run log, nyers performance matrix, metrikák, heatmap és státuszrekord. A hiányos vagy eltérő konfigurációval mentett futás nem kap completed státuszt. Hiba esetén a sorozat megáll, failure rekordot ír; újrafuttatáshoz új könyvtár kell. Resume és konkurens futások zárolása nem része ennek a résznek.

A WP4 wrapper nem használja a korábbi single-task referenciaértékeket (`single_reference=None`), mert azok protokollegyezsége itt nincs igazolva. Referenciához kötött FWT-ből így nem készül új összehasonlítás; a meglévő metrikadefiníciókat nem változtatjuk meg.

## Memória és nyomon követhetőség

A buffer a képek és címkék tényleges tensorpayloadját méri (`numel × element_size`), külön és összesítve. Mentjük a taskonkénti mintaszámot, az eredeti train-méretekhez viszonyított arányt és a kiválasztott train-indexeket. A régi `memory_bytes_float32` mező kompatibilitási okból megmarad: elméleti float32 RGB képbecslés, nem teljes memóriafogyasztás.

A tensorpayload nem tartalmazza a modell, optimizer, Python-objektumok, allocator vagy dataset-cache memóriaigényét; nem process RSS vagy GPU csúcsmemória. A túl kicsi keret, ismételt task és üres dataset hibát okoz. Ötnél kisebb keret a jelenlegi öt taskos tervhez nem engedélyezett.

## Ami még hátravan

- A három budget tényleges, azonos környezetben történő pilot tanítása és a mentett artefaktumok ellenőrzése.
- CUDA/MPS integráció és a teljes futás memóriaigényének külön mérése; a CPU replay buffer tenzortárhelyének regressziós ellenőrzése már elkészült.
- A memória–pontosság–felejtés és idő összesítése, Pareto-ábrák, a további WP4 összehasonlítások.
- A végső, több seedes kutatási futások és az azokkal kompatibilis referenciák.

## Elkülönített futtatókörnyezet

Python 3.12-es virtuális környezet használata ajánlott. Az ellenőrzött környezet Python 3.12.14 / macOS arm64; CPU volt a referenciaeszköz. A `requirements-wp4.lock.txt` a ténylegesen telepített csomagverziókat rögzíti, más operációs rendszeren nem garantálja azonos build létrejöttét.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-wp4.lock.txt
.venv/bin/python -m pip check
.venv/bin/python -B -m unittest discover -s tests -v
```

A `.venv` nem kerül Gitbe. A notebook korábbi TensorFlow `set_seed` importját eltávolítottuk: a notebook saját `set_seed` függvénye továbbra is változatlanul beállítja a Python, NumPy és PyTorch seedeket. TensorFlow nem szükséges ehhez a PyTorch-projekthez.

## CPU-integráció és a buffer tárhelyének javítása

A `wp4.runtime.load_runtime(output_dir)` a notebook kijelölt replay-definícióit tölti be új névtérbe, CPU-eszközzel és üres dataset-cache-sel. Nem futtat notebookbeli felső szintű tanítási vagy mentési utasításokat, és nem hozza létre az output könyvtárat. Csak replay-hoz készült; nem helyettesíti az összes WP3 módszer notebook-környezetét. A definíciók betöltése önmagában nem indít tanítást.

A régi buffer-levágás `[:budget]` nézetet készített, ezért a nagyobb eredeti tárhely megmaradt. Most mind a kép-, mind a címketenzor levágása `.clone()` másolatot készít. A kiválasztott minták és sorrendjük azonos marad. A CPU-tesztek az öt taskon keresztül megtartott buffer-tárhelyet ellenőrzik, nem a folyamat teljes memóriaigényét. Másolás közben átmenetileg mindkét tárhely létezhet; az allocator és külső tenzorreferenciák is befolyásolhatják a process RSS-t.

Célzott parancs:

```bash
.venv/bin/python -B -m unittest discover -s tests -p test_wp4_torch_integration.py -v
```

A végrehajtott ellenőrzések és a mérési határok: [CPU-ellenőrzési jelentés](WP4_CPU_ELLENORZES.md). A három MedMNIST budget-futás továbbra is hátravan.


## Több seedes végső mérés

A felhasználó a pilot helyett három seedes végső mérési rácsot választott, max 10 epoch/task és patience 3 validációs early stopping mellett. A külön végső konfigurációk, explicit futtatási parancsok és értelmezési határok: [végső protokoll](WP4_VEGSO_PROTOKOLL.md). A fenti pilot-leírás és a korábbi eredmények változatlan történeti előkészítésként maradnak meg.


## Frissítés: teljes WP4 kódoldali összehasonlítás

A korábbi pilot/replay leírás mellett elkészült a teljes, azonos protokollú 21 futásos
módszer-összehasonlítás kódja, paraméter- és erőforrásprofilokkal, Pareto- és adapterábrákkal.
Belépési pont: `wp4_teljes_cuda.ipynb`. [Aktuális teljes útmutató](WP4_TELJES_FUTTATAS.md).
A tényleges célgépi mérések még hátravannak; a régi pilot eredmények továbbra sem kompatibilis végső referenciák.
