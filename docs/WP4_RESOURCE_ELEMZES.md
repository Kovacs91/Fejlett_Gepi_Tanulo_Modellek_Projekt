# WP4 – accuracy/resource összehasonlítás, replay rész

A PDF 4. munkacsomagának harmadik pontja accuracy-vs-resource összehasonlítást kér,
a kötelező elemzések között erőforrás/performance Pareto-front szerepel.
Ez a megvalósítás a replay budgetek összehasonlítását készíti elő, tanítás nélkül.
A teljes, háromseedes CUDA-mérés még a célgépen futtatandó; itt nincs új kutatási eredmény.

## Használat

A `wp4_cuda.ipynb` végén az elemzés automatikusan indul, ha a teljes kilencfutásos
mérés összesítője már létrejött. A raw artefaktumokat ilyenkor újra ellenőrzi;
nem a korábban elmentett `budget_summary.json` számításait másolja át.
A kimenet új, a futásmappa melletti `*_resources` könyvtár. Meglévő könyvtárat nem ír felül.

Külön, a megfelelő projektkörnyezet Pythonjával, a repository gyökeréből:

```bash
python -B -m wp4.resources --results-dir results/SAJAT_TELJES_FUTAS --output-dir results/SAJAT_UJ_ELEMZES
```

A nevek helyőrzők: a saját teljes futásod mappáját és egy még nem létező elemzésmappát add meg.
`--no-plots` esetén csak CSV/JSON készül; nincs Matplotlib-függőség. Egyik mód sem importál
PyTorch-ot, nem épít modellt, nem tölt le adatot, és nem indít tanítást vagy kiértékelést.
Az eredeti futásmappába vagy annak alkönyvtárába nem enged elemzést írni.

## Kimenetek

- `resource_analysis.json`: seedenkénti ellenőrzött adatok, mean/sample SD, két Pareto-front,
  task-sorrend, confighash-ek, eredeti terv és raw artefaktumok SHA-256 leltára, értelmezési korlátok.
- `resource_comparison.csv`: budgetenkénti átlagpontosság, signed BWT/forgetting, bufferpayload,
  naplózott idő, mintaszórások, seedlista és Pareto-tagság.
- `accuracy_resource_pareto.png`: 300 DPI, kétpaneles ábra.
- `accuracy_resource_pareto.svg`: vektoros megfelelője.

A két tengelypár:

1. Final average test accuracy (%) maximalizálása és a **végső buffer tenzorpayloadjának** minimalizálása.
   A JSON/CSV byte-ban tárol, az ábra MiB-ben jelenít meg (1 MiB = 1024² byte).
2. Ugyanennek a pontosságnak maximalizálása és a **naplózott runner-idő** minimalizálása másodpercben.

Nem adunk össze byte-ot, paraméterszámot és másodpercet egy mesterséges költségmutatóba.
A payload csak a buffer képeinek/címkéinek tensoradata: nem process RSS, modell/optimizer/cache memória
vagy GPU csúcsmemória. A naplózott időbe kiértékelés és buffer-kezelés is beletartozik;
nem izolált compute/FLOP-mérés. A dataset-letöltés és teljes külső export ideje nem ezekkel azonos.

## Pareto-definíció és ellenőrzés

Egy pont dominál egy másikat, ha legalább akkora az átlagpontossága, legfeljebb akkora
az adott erőforrásigénye, és legalább az egyik reláció szigorú. Azonos célértékű pontok
mind megmaradnak. Külön front készül payloadra és időre, a seedek számtani átlagaiból.
A hibasávok **mintaszórások**, nem konfidenciaintervallumok; a front nem statisztikai szignifikanciateszt.
Nem ajánlunk automatikusan „legjobb” budgetet a tesztpontosság alapján.

A belépési pont újra használja a meglévő `validate_plan` és `verify_directory` függvényeket:
ellenőrzi a közös protokollt, teljes budget–seed rácsot, nyers mátrixot/metrikákat,
buffer-könyvelést, early stoppingot és completed státuszokat. Legalább három azonos seed
szükséges minden budgethez; pilotot, hiányos rácsot és hibás/nem véges erőforrásadatokat elutasít.
A summary értékeit a seedenkénti ellenőrzött értékekből számolja újra.

A raw fájlvalidáció nem igazolja kézzel összekevert vagy más gépről átmásolt artefaktumok
azonos futtatókörnyezetét. A teljes kísérletet ugyanabban a célgépi környezetben kell futtatni.
Hibás bemenet esetén nincs új elemzésmappa. Export közbeni I/O-hiba részleges új jelentésmappát
hagyhat; azt nem írjuk felül, a következő exporthoz új nevet kell választani.

## Adapteres rész és hátralévő munka

A 4. munkacsomag második pontjához a `main.ipynb` adapter runner már menti a
`backbone_parameters`, `adapter_parameters_total`, `adapter_parameters_per_task` és
`parameter_growth_percent` mezőket. Az adaptereket minden taskhoz előre létrehozza,
ezért a teljes allokált paraméterszám nem taskonként nő: a százalék az összes adapter/backbone arány.
Ez a protokoll itt változatlan marad.

A korábbi WP3 adapteres eredmények seed42/egyepochos pilotok. Nem hasonlítjuk őket a
háromseedes, validation early stoppingot használó végső replay-rácshoz közös Pareto-frontként.
A további módszerekkel történő, azonos protokollú accuracy–parameter/resource összehasonlítás
külön feladat. A teljes WP4 tehát még nem zárult le; az elemzés kódja és a tényleges mérés két külön készültségi szint.

## Ellenőrzés

```bash
python -B -m unittest discover -s tests -p 'test_wp4_resource*.py' -v
```

A szintetikus tesztek kézzel ellenőrzött dominanciát, tied pontokat, átlagot/mintaszórást,
hiányos seedrácsot, hibás metrikát, eredeti artefaktumok változatlanságát és valódi PNG/SVG-exportot vizsgálnak.
Nem tanítanak, és a szintetikus fixture számok nem kutatási eredmények. Matplotlib hiányában
az ábraexport teszt kihagyás, nem sikeres hardveres ellenőrzés.


## Frissítés: teljes WP4 kódoldali összehasonlítás

A korábbi pilot/replay leírás mellett elkészült a teljes, azonos protokollú 21 futásos
módszer-összehasonlítás kódja, paraméter- és erőforrásprofilokkal, Pareto- és adapterábrákkal.
Belépési pont: `wp4_teljes_cuda.ipynb`. [Aktuális teljes útmutató](WP4_TELJES_FUTTATAS.md).
A tényleges célgépi mérések még hátravannak; a régi pilot eredmények továbbra sem kompatibilis végső referenciák.
