# WP5 – task similarity és sorrendérzékenység

Ellenőrzött futások: 60. Primary similarity: pixel_wasserstein.
Az alábbi következtetések a mentett teljes mérésből származnak. A seed-szórás tanítási variabilitás, nem független sorrendismétlés.

## Csökkenti-e a hasonló taskok közelsége a felejtést?

A legkisebb és legnagyobb szomszédtávolságú sorrendcsoportot hasonlítjuk össze, seedenként párosítva. Negatív eltérés: kisebb forgetting a közelebbi taskokat tartalmazó megfigyelt sorrendekben. Ez nem oksági hatásbecslés.

- pixel_wasserstein / sequential: +5.19 ± 6.38 pp; közeli sorrendek: similar_first; távoli sorrendek: dissimilar_alternating.
- pixel_wasserstein / replay: -3.05 ± 4.65 pp; közeli sorrendek: similar_first; távoli sorrendek: dissimilar_alternating.
- pixel_wasserstein / ewc: +5.82 ± 5.30 pp; közeli sorrendek: similar_first; távoli sorrendek: dissimilar_alternating.
- pixel_wasserstein / freeze: +0.00 ± 0.00 pp; közeli sorrendek: similar_first; távoli sorrendek: dissimilar_alternating.
- pixel_wasserstein / adapter: +0.00 ± 0.00 pp; közeli sorrendek: similar_first; távoli sorrendek: dissimilar_alternating.

A Pearson/Spearman eredmények a JSON/CSV kimenetben leíró értékek. Konstans változó esetén null szerepel, nem kitalált nulla korreláció. Négy közös taskokat tartalmazó sorrendből nem állítunk szignifikáns kapcsolatot.

## Módszerek több sorrend felett

| Változat | Accuracy (%) | Forgetting (pp) | Megfigyelt accuracy-sorrendspan (pp) |
|---|---:|---:|---:|
| adapter | 73.31 ± 0.36 | 0.00 ± 0.00 | 2.15 |
| freeze | 64.92 ± 0.03 | 0.00 ± 0.00 | 3.02 |
| replay | 48.13 ± 0.65 | 5.99 ± 0.83 | 6.75 |
| sequential | 46.83 ± 1.10 | 39.70 ± 1.64 | 8.44 |
| ewc | 45.86 ± 1.29 | 35.03 ± 1.28 | 6.69 |

A vizsgált sorrendek felett legmagasabb átlagpontosságú változat: adapter. Ez megfigyelt rangsor a rögzített protokollon; nem általános optimalitási vagy szignifikanciaállítás.

## Referenciák és archiválás

A kompatibilis single/joint/random-init referenciák ellenőrzöttek. FWT, külön single learning gain és joint gap az order-summary táblában szerepel.
Checkpoint-archívum teljes: True. A hiányzó checkpointok mellett a numerikus táblázatok ellenőrizhetők, a modellarchívum nem igazolt.

## Korlátok és feltételes ajánlás

- Closest/furthest labels follow measured train-only distances; predefined order names are not assumed to prove similarity.
- Paired seed means describe the observed fixed orders only; no causal or statistical-significance claim.
- Task position, last task, task difficulty and frozen first-task representation remain confounded with order.
- Similarity sampling uncertainty is not estimated by training seeds.
- Future test results may describe observed winners, never tune hyperparameters or choose new training orders.
- A report without references has no FWT/single/joint conclusions; missing checkpoints are disclosed.

Az ajánlás a mért sorrendérzékenység és erőforrásigény figyelembevételével használható. A similarity önmagában nem ad garantált sorrendet; a first/last task és a freezing/adapter első-task hatását is közölni kell. A replay/EWC negatív eredményeit megőrizzük, javításuk csak külön, validation-alapú ablation lehet.
