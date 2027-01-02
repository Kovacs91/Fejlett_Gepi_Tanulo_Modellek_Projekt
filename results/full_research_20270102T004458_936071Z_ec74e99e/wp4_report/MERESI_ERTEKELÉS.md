# WP4 – lezárt mérési kör értelmezése

Ellenőrzött futások: 21. Sorrend: pathmnist → dermamnist → octmnist → pneumoniamnist → organamnist.
Átlag ± seed-mintaszórás; a rangsor megfigyelt eredmény, nem szignifikanciateszt.

| Változat | Accuracy (%) | Forgetting (pp) | Persistent payload (MiB) | Runner idő (s) |
|---|---:|---:|---:|---:|
| adapter | 73.03 ± 0.78 | 0.00 ± 0.00 | 49.38 | 394.21 ± 11.40 |
| freeze | 61.95 ± 2.23 | 0.00 ± 0.00 | 42.74 | 278.56 ± 63.84 |
| sequential | 50.94 ± 0.77 | 35.02 ± 0.76 | 42.74 | 305.46 ± 62.70 |
| ewc | 49.81 ± 0.31 | 31.50 ± 4.29 | 128.01 | 415.87 ± 123.51 |
| replay_b1000 | 47.19 ± 4.15 | 19.93 ± 7.01 | 51.72 | 514.72 ± 81.49 |
| replay_b2000 | 45.32 ± 5.36 | 20.96 ± 7.30 | 60.70 | 456.26 ± 70.06 |
| replay_b200 | 43.93 ± 4.24 | 23.18 ± 8.13 | 44.53 | 481.97 ± 152.30 |

A legmagasabb megfigyelt átlagpontosság: adapter. Ez a rögzített sorrendre és a meglévő implementációkra vonatkozik.

## Negatív eredmények és kompromisszumok

- adapter: accuracy-eltérés SFT-hez +22.09 ± 1.37 pp; forgetting-eltérés -35.02 pp.
- freeze: accuracy-eltérés SFT-hez +11.01 ± 2.57 pp; forgetting-eltérés -35.02 pp.
- ewc: accuracy-eltérés SFT-hez -1.13 ± 0.63 pp; forgetting-eltérés -3.52 pp.
- replay_b1000: accuracy-eltérés SFT-hez -3.75 ± 4.01 pp; forgetting-eltérés -15.09 pp.
- replay_b2000: accuracy-eltérés SFT-hez -5.62 ± 5.47 pp; forgetting-eltérés -14.06 pp.
- replay_b200: accuracy-eltérés SFT-hez -7.01 ± 4.50 pp; forgetting-eltérés -11.84 pp.

A kisebb forgetting önmagában nem jelent jobb tanulást: alacsonyabb saját-task pontosság mellett is előfordulhat. A freezing/adapter stabilitása az első taskon megszerzett, később fagyasztott reprezentációhoz kötött.

## Erőforrás/performance Pareto-frontok

- persistent_tensors: adapter, freeze
- allocated_model_parameters: adapter, freeze
- observed_wall_time: adapter, freeze
- cuda_peak_allocated: adapter, freeze

Adaptertöbblet: 1,740,800 paraméter, a backbone-hoz képest 15.58%. A taskmodulok előre allokáltak.

## Értelmezési és archiválási korlátok

- Persistent tensor payload = model parameters + model buffers + replay payload + EWC Fisher/reference tensors; excludes optimizer, gradients, activations, Python and dataset cache.
- CUDA peaks include runtime allocations and activations; allocator-reserved memory is recorded separately.
- RSS is process-lifetime high water, not resettable per-run; never used for Pareto ranking.
- Means and seed sample SD describe variation; Pareto membership is not statistical significance.
- No test-driven hyperparameter selection, cross-order ranking, joint upper-reference comparison or reference-based FWT.
- One fixed order; first-task representation affects freezing/adapters. No universal best-method claim.
- Original checkpoints are absent from Git; final-model archive is not certified by this report.
- CRLF reconstruction is hash-verified in temporary copies; original result files remain untouched.
- Replay task-mean loss sum, shared BatchNorm and minibatch-gradient EWC are retained approximations; not causal explanations.

A loss/BatchNorm/Fisher diagnosztika lehetséges magyarázatokat ad, de új ablation nélkül nem bizonyítja azok hatását. A negatív eredményeket megőrizzük; a tesztpontosság nem használható a lezárt kör utólagos hangolására.
A similarity és sorrendfüggés következő vizsgálata a WP5. Új WP4 tanítás ehhez a riporthoz nem történt.
