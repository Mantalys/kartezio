# Melanoma nuclei benchmark: classic 1+4, MCTS, graft (1+2+2)

Exploratory runs on the dataset of Cortacero et al. 2023
(https://doi.org/10.6084/m9.figshare.24101619, CC BY), with the **current**
Kartezio primitives, so scores are not a reproduction of the paper.
100 generations, 404 evaluations per run, AP50.

| Script | What it does |
|---|---|
| `melanoma_benchmark.py` | classic 1+4 and MCTS |
| `experimental.py` | graft evolution: 2 mutants + 2 graphs built on top of the active nodes of the others |
| `graph_metrics.py` | reruns the three methods and measures the shape of the graphs |

| Results | Content |
|---|---|
| `results/melanoma_100gen/` | classic and graft, 10 seeds; MCTS, 5 seeds |
| `results/melanoma_100gen_graphs/` | graph metrics, **stopped at 18 of 30 runs**; summaries use seeds 0-4 |

## Caveats

* Seeds do not make runs reproducible: selection breaks fitness ties with the
  measured execution time. Comparisons "at equal seed" are not true pairs.
* MCTS uses a budget of 100 evaluations per generation, hence 4 generations.
* Few seeds and large spread: no method is shown to be better.
