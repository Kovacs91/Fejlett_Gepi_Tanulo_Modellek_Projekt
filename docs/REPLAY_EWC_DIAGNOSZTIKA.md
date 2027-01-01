# Rövid replay / EWC diagnosztika – a WP4 mérés lezárása után

A lezárt mérési kör: `results/wp4_methods_cuda_20270101T200142_200715Z`,
commit: `0dea6e604f6c7c5831a24f22976bc9a4a5415131` (`teszt2_5070`).
Az eredeti kódot, konfigurációkat és eredményeket ez az ellenőrzés nem módosítja.
A vizsgálat statikus kódolvasásra, mentett naplókra és számtani ellenőrzésre épül;
nincs új tanítás vagy hiperparaméter-hangolás.

## Replay: bizonyított működés, lehetséges magyarázat

Forrás: `main.ipynb`, `ExemplarBuffer` (30. cella), `run_continual_experiment` (36. cella).
A puffer train mintákat tárol, fix teljes kerettel és taskonkénti kvótával.
A mintavétel a teljes pufferből történik, majd task szerint csoportosít.
A tanításban az új task átlagos cross-entropy lossához minden nem üres régi-task
csoport átlagos lossát külön, egységnyi súllyal adjuk hozzá:

`L = L_current + sum(L_old_task_mean)`.

Ez nem a teljes replay-minibatch mintaszámmal súlyozott átlaglossa. Azonos átlaglossok
mellett három nem üres régi task összesen háromszoros súlyt kap az új taskhoz képest;
a kicsi és nagy régi csoport is egy-egy egységnyi súlyt kap. Ez bizonyított
implementációs tulajdonság, nem bizonyított magyarázata a mért pontosságromlásnak.

A modell train módban van. A külön current/old-task forward hívások ugyanazon
backbone BatchNorm rétegeinek futó statisztikáit egymás után frissítik. Eltérő
modalitásoknál ez lehetséges domain-keveredési hatás. A meglévő naplók nem tárolnak
külön loss-komponenseket vagy BN-statisztikákat, ezért a hatás mértéke nem igazolt.

Mentett eredmény: az OCTMNIST saját tanítás utáni átlaga a sequential ágon 71,80%,
a replay ágakon kb. 30–33%. A kisebb felejtés így részben alacsonyabb kezdeti
megtanulási szint mellett jelentkezik. A replay 1000 végső pontossága 47,19%,
a baseline-é 50,94%; három seed nem bizonyít szignifikáns különbséget.

## EWC: a becslés pontos jelentése

Forrás: `main.ipynb`, `EWC.update` (32. cella).
A mean-reduction cross-entropy loss backwardja után a kód `p.grad ** 2` értéket
akkumulál, majd a minibatch-ek számával oszt. Ez a minibatch átlaggradiensének
négyzete, nem a mintánkénti gradiensnégyzetek átlaga:

`(mean(g_i))² != mean(g_i²)`.

Számtani ellenpélda: `g_1=1`, `g_2=-1` mellett az első 0, a második 1.
Ezért az "empirikus diagonális Fisher" címke pontatlan: a jelenlegi implementáció
minibatch-gradiens alapú közelítést használ. Ennek javítása megváltoztatná a
módszert és a regularizáció skáláját; külön verziózott kísérletet igényel.

A kód csak backbone paramétereket véd, és BN futó statisztikákat nem regularizál.
A Fisher összeadódik, a referencia minden task végén a legutóbbi súlyállapotra áll.
Ez online közelítés; nem a korábbi taskok külön referenciapontú penalty-jainak összege.
A konfiguráció lambda=5000, fisher_batches=50. A mentett Fisher-tömegek nem nullák,
tehát a konszolidáció nem maradt ki. A végső tömegek seed42/43/44 mellett
48026,08 / 1085,42 / 1303,63; a különbség okát ezekből a naplókból nem lehet bizonyítani.
A penalty és a current loss aránya nincs naplózva; ezért a megfelelő lambda nem igazolt.

## Döntés és következő lépés

A WP4 a jelenlegi, rögzített implementációk lezárt összehasonlítása; a negatív eredményeket
megőrizzük. A replay/BN hatás csak gyanú; az EWC becslési forma eltérése bizonyított.
Nem állítjuk, hogy az összes módszer optimalizált vagy kanonikus implementáció.
Most a WP5 similarity–order–forgetting kapcsolat elemzése kap elsőbbséget.

Esetleges későbbi ablation: külön current/replay/penalty loss napló, mintaszámmal
súlyozott replay loss és explicit BN-politika, illetve mintánkénti Fisher-becslés.
Ezek külön konfigurációk, új eredménymappák és validation alapján választott
beállítások legyenek. A meglévő teszteredmények nem használhatók hangolásra.
