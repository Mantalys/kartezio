"""Classic 1+4 CGP vs MCTS on the melanoma nuclei dataset of Cortacero et al. (2023).

Uses the current Kartezio primitives (not the 2023 library), so scores are not
a reproduction of the paper. Both methods get the same seeds and the same number
of evaluations: classic = G generations x 4, MCTS = (G*4/100) generations x 100.

    python paper/melanoma_benchmark.py --generations 100 --seeds 5
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MPLBACKEND"] = "Agg"

import argparse
import hashlib
import json
import random
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from kartezio.core.endpoints import MarkerControlledWatershed
from kartezio.core.fitness import AveragePrecision
from kartezio.evolution import KartezioTrainer, MCTSConfig
from kartezio.mutation import AccumulateBehavior
from kartezio.primitives.matrix import default_matrix_lib
from kartezio.readers import ImageRGBReader, RoiPolygonReader
from kartezio.types import DataType

ROOT = Path(__file__).parent
ARCHIVE = ROOT / "data" / "SourceDataNatureCom.zip"
ARCHIVE_URL = "https://ndownloader.figshare.com/files/42287322"
ARCHIVE_MD5 = "4b72dd61162cb83af484ed2f7edf7fe4"
PREFIX = "SourceData/2-melanoma_nuclei/dataset/"
DATASET = ROOT / "data" / PREFIX

N_NODES, N_CHILDREN, MCTS_BUDGET = 30, 4, 100
NODE_RATE, OUTPUT_RATE = 0.15, 0.2  # values of the 2023 paper


def prepare_data():
    if DATASET.joinpath("dataset.csv").exists():
        return
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        print(f"Downloading {ARCHIVE_URL}")
        urllib.request.urlretrieve(ARCHIVE_URL, ARCHIVE)
    with ARCHIVE.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != ARCHIVE_MD5:
            raise RuntimeError(f"Corrupted archive: {ARCHIVE}")
    with zipfile.ZipFile(ARCHIVE) as z:
        z.extractall(
            ROOT / "data", [n for n in z.namelist() if n.startswith(PREFIX)]
        )


def load(subset):
    """The published CSV says 'testing' where read_dataset() expects 'test'."""
    table = pd.read_csv(DATASET / "dataset.csv")
    x_reader = ImageRGBReader(str(DATASET))
    y_reader = RoiPolygonReader(str(DATASET))
    x, y = [], []
    for row in table[table["set"] == subset].itertuples():
        image = x_reader.read(row.input)
        x.append(image.datalist)
        y.append(y_reader.read(row.label, shape=image.shape).datalist)
    assert x, f"empty subset: {subset}"
    return x, y


def active_graph(decoder, genotype):
    """Active nodes of the single-chromosome genotype, as a networkx DiGraph."""
    adapter, chromosome = decoder.adapter, "chromosome_0"
    graph, seen = nx.DiGraph(), set()

    def visit(node):
        if node in seen:
            return
        seen.add(node)
        if node < adapter.n_inputs:
            graph.add_node(node, label="RGB"[node], kind="input")
            return
        index = node - adapter.n_inputs
        function = adapter.get_function(genotype, chromosome, DataType.MATRIX, index)
        graph.add_node(
            node, label=decoder.name_of(DataType.MATRIX, function), kind="function"
        )
        arity = decoder.arity_of(DataType.MATRIX, function)
        for source in adapter.get_active_edges(
            genotype, chromosome, DataType.MATRIX, index, arity
        ):
            visit(int(source))
            graph.add_edge(int(source), node)

    for i, source in enumerate(adapter.get_outputs(genotype, chromosome)):
        visit(int(source))
        name = ["image", "markers"][i]
        graph.add_node(f"out{i}", label=name, kind="output")
        graph.add_edge(int(source), f"out{i}")
    return graph


def draw(graph, title, path):
    for depth, nodes in enumerate(nx.topological_generations(graph)):
        for node in nodes:
            graph.nodes[node]["layer"] = depth
    positions = nx.multipartite_layout(graph, subset_key="layer")
    colors = {"input": "#B6D7A8", "function": "#FFFFFF", "output": "#F9CB9C"}
    plt.figure(figsize=(13, 6))
    nx.draw_networkx_edges(graph, positions, node_size=2200, arrowsize=14)
    for node, data in graph.nodes(data=True):
        plt.text(
            *positions[node],
            data["label"],
            ha="center",
            va="center",
            fontsize=9,
            bbox={"boxstyle": "round", "fc": colors[data["kind"]], "ec": "black"},
        )
    plt.title(title)
    plt.axis("off")
    plt.margins(0.08)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def build_model():
    model = KartezioTrainer(
        n_inputs=3,
        n_nodes=N_NODES,
        libraries=default_matrix_lib(),
        endpoint=MarkerControlledWatershed(),
        fitness=AveragePrecision(threshold=0.5),
    )
    model.set_mutation_rates(node_rate=NODE_RATE, out_rate=OUTPUT_RATE)
    model.set_behavior(AccumulateBehavior())
    model.set_n_children(N_CHILDREN)
    return model


def run(method, seed, generations, out):
    cv2.setNumThreads(1)
    random.seed(seed)
    np.random.seed(seed)
    train_x, train_y = load("training")
    test_x, test_y = load("testing")

    model = build_model()
    fitness = model.model.evolver.fitness

    iterations = generations
    if method == "mcts":
        iterations = generations * N_CHILDREN // MCTS_BUDGET
        model.use_MCTS(MCTSConfig(evaluation_budget=MCTS_BUDGET))
    elif method == "graft":
        from experimental import GraftStrategy

        model.model.evolver.strategy = GraftStrategy.from_strategy(
            model.strategy, model.decoder
        )

    # Record the best training score after every evaluation, for both methods.
    curve = []
    batch = fitness.batch

    def tracked_batch(*args, **kwargs):
        scores = batch(*args, **kwargs)
        for individual in scores:
            score = 1.0 - float(np.mean(individual))
            curve.append(max(score, curve[-1] if curve else 0.0))
        return scores

    # Keep every evaluated genotype, to describe the explored graphs afterwards.
    generated = []
    decode = model.decoder.decode

    def tracked_decode(genotype, x):
        generated.append(genotype.clone())
        return decode(genotype, x)

    fitness.batch = tracked_batch
    model.decoder.decode = tracked_decode
    start = time.perf_counter()
    elite, history = model.fit(iterations, train_x, train_y)
    duration = time.perf_counter() - start
    fitness.batch = batch
    model.decoder.decode = decode

    def score(x, y):
        prediction, seconds = model.decoder.decode(elite, x)
        return 1.0 - float(batch(y, [prediction])[0]), seconds

    train_score, _ = score(train_x, train_y)
    test_score, seconds_per_image = score(test_x, test_y)
    from graph_metrics import describe

    graph = active_graph(model.decoder, elite)
    functions = [d["label"] for _, d in graph.nodes(data=True) if d["kind"] == "function"]

    name = f"{method}_seed{seed}"
    draw(
        graph,
        f"{name} | AP50 train {train_score:.3f}, test {test_score:.3f}",
        out / f"{name}_graph.png",
    )
    np.savez(out / f"{name}_genotype.npz", **elite._chromosomes["chromosome_0"].sequence)
    result = {
        "method": method,
        "seed": seed,
        "generations": iterations,
        "evaluations": len(curve),
        "train_ap50": train_score,
        "test_ap50": test_score,
        "active_nodes": len(functions),
        "functions": functions,
        "fit_seconds": duration,
        "inference_seconds_per_image": seconds_per_image,
        "curve": curve,
        "generated_graphs": [describe(model.decoder, g) for g in generated],
        "elite_graphs": [
            describe(model.decoder, state.individuals[0].genotype) for state in history
        ],
        "stats": getattr(model.strategy, "stats", None),
    }
    (out / f"{name}.json").write_text(json.dumps(result))
    return result


def report(results, out, suffix=""):
    table = pd.DataFrame(results).drop(
        columns=["curve", "functions", "stats", "generated_graphs", "elite_graphs"],
        errors="ignore",
    )
    table = table.sort_values(["method", "seed"])
    table.to_csv(out / f"runs{suffix}.csv", index=False)
    columns = ["train_ap50", "test_ap50", "active_nodes", "fit_seconds"]
    print(table.to_string(index=False, float_format="%.3f"))
    print(table.groupby("method")[columns].agg(["mean", "std", "median"]).T.to_string())

    plt.figure(figsize=(8, 5))
    for i, method in enumerate(sorted({r["method"] for r in results})):
        color = f"C{i}"
        curves = [r["curve"] for r in results if r["method"] == method]
        size = min(map(len, curves))
        curves = np.array([c[:size] for c in curves])
        x = np.arange(1, size + 1)
        plt.plot(x, curves.mean(axis=0), color=color, label=f"{method} (mean)")
        plt.fill_between(x, curves.min(axis=0), curves.max(axis=0), color=color, alpha=0.15)
    plt.xlabel("evaluations")
    plt.ylabel("best training AP50")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / f"convergence{suffix}.png", dpi=130)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    assert args.generations * N_CHILDREN % MCTS_BUDGET == 0, "use multiples of 25"

    prepare_data()
    out = ROOT / "results" / f"melanoma_{args.generations}gen"
    out.mkdir(parents=True, exist_ok=True)

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(run, method, seed, args.generations, out)
            for seed in range(args.seeds)
            for method in ("classic", "mcts")
        ]
        for job in as_completed(jobs):
            r = job.result()
            results.append(r)
            print(
                f"{r['method']:8s} seed {r['seed']}: train {r['train_ap50']:.3f} "
                f"test {r['test_ap50']:.3f} in {r['fit_seconds']:.0f}s",
                flush=True,
            )
    report(results, out)


if __name__ == "__main__":
    main()
