"""Shape of the graphs explored by classic 1+4, MCTS and graft evolution.

Reruns the three methods with the same seeds, describing every evaluated graph
and the elite after each generation.

    python paper/graph_metrics.py --generations 100 --seeds 10
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import melanoma_benchmark as benchmark  # sets the thread environment first
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

METHODS = ("classic", "mcts", "graft")
METRICS = {
    "nodes": "active function nodes",
    "depth": "longest chain of functions",
    "linearity": "depth / nodes (1 = pure sequence)",
    "width": "most functions at the same depth",
    "merges": "functions combining two different sources",
    "reuse": "inputs or functions feeding several nodes",
    "paths": "distinct input-to-output paths",
    "inputs": "input channels used",
}


def describe(decoder, genotype):
    graph = benchmark.active_graph(decoder, genotype)
    kind = nx.get_node_attributes(graph, "kind")
    functions = [n for n in graph if kind[n] == "function"]
    level, paths = {}, {}
    for node in nx.topological_sort(graph):
        sources = list(graph.predecessors(node))
        step = 1 if kind[node] == "function" else 0
        level[node] = step + max((level[s] for s in sources), default=0)
        paths[node] = sum(paths[s] for s in sources) if sources else 1
    depth = max((level[n] for n in functions), default=0)
    per_level = np.bincount([level[n] for n in functions], minlength=1)
    return {
        "nodes": len(functions),
        "depth": depth,
        "linearity": depth / len(functions) if functions else 1.0,
        "width": int(per_level.max()),
        "merges": sum(graph.in_degree(n) > 1 for n in functions),
        "reuse": sum(graph.out_degree(n) > 1 for n in graph),
        "paths": sum(paths[n] for n in graph if kind[n] == "output"),
        "inputs": sum(kind[n] == "input" for n in graph),
    }


def report(results, out):
    rows = []
    for r in results:
        for scope, graphs in (
            ("generated", r["generated_graphs"]),
            ("final elite", r["elite_graphs"][-1:]),
        ):
            mean = pd.DataFrame(graphs).mean().to_dict()
            rows.append({"scope": scope, "method": r["method"], "seed": r["seed"], **mean})
    table = pd.DataFrame(rows)
    table.to_csv(out / "graph_metrics.csv", index=False)
    for scope, group in table.groupby("scope"):
        print(f"\n{scope} (mean over seeds)")
        print(group.groupby("method")[list(METRICS)].mean().T.to_string(float_format="%.2f"))
    scores = pd.DataFrame(results)
    print(scores.groupby("method")[["train_ap50", "test_ap50"]].agg(["mean", "std"]))

    for key, filename in (("generated_graphs", "generated"), ("elite_graphs", "elite")):
        figure, axes = plt.subplots(2, 4, figsize=(18, 8))
        for axis, (metric, title) in zip(axes.flat, METRICS.items(), strict=True):
            for i, method in enumerate(METHODS):
                runs = [r for r in results if r["method"] == method]
                curves = []
                for r in runs:
                    values = pd.Series([g[metric] for g in r[key]], dtype=float)
                    if key == "generated_graphs":
                        values = values.rolling(40, min_periods=1).mean()
                        x = np.arange(1, len(values) + 1)
                    else:  # one elite per generation, placed on the evaluation axis
                        x = np.linspace(4, r["evaluations"], len(values))
                    curves.append(values.to_numpy())
                axis.plot(x, np.mean(curves, axis=0), color=f"C{i}", label=method)
            axis.set_title(title, fontsize=10)
            axis.set_xlabel("evaluations")
        axes.flat[0].legend()
        figure.tight_layout()
        figure.savefig(out / f"graph_metrics_{filename}.png", dpi=120)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    benchmark.prepare_data()
    out = benchmark.ROOT / "results" / f"melanoma_{args.generations}gen_graphs"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(benchmark.run, method, seed, args.generations, out)
            for seed in range(args.seeds)
            for method in METHODS
        ]
        for job in as_completed(jobs):
            r = job.result()
            results.append(r)
            print(
                f"[{len(results)}/{len(jobs)}] {r['method']:8s} seed {r['seed']}: "
                f"train {r['train_ap50']:.3f} test {r['test_ap50']:.3f}",
                flush=True,
            )
    results.sort(key=lambda r: (r["method"], r["seed"]))
    (out / "results.json").write_text(json.dumps(results))
    report(results, out)


if __name__ == "__main__":
    main()
