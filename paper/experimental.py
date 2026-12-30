"""1 + 2 + 2 "graph over graph" evolution, compared with the classic 1+4.

Each generation, from the elite:
  * 2 children are ordinary mutations of the elite (degree 1),
  * 2 children are grafts (degree 2): the active nodes of the elite and of the two
    mutants are copied into one genome, and a new graph is drawn on top of them,
    every copied node being connectable like an input.
A graft is a regular 30-node genome, so it can become the elite and be mutated.

    python paper/experimental.py --generations 100 --seeds 10
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import melanoma_benchmark as benchmark  # sets the thread environment first
import numpy as np
import pandas as pd

from kartezio.evolution.strategy import OnePlusLambda
from kartezio.types import DataType

CHROMOSOME, MATRIX = "chromosome_0", DataType.MATRIX
MIN_NEW_NODES = 8  # slots always left free for the graph built on top


class GraftStrategy(OnePlusLambda):
    N_MUTANTS = 2

    @classmethod
    def from_strategy(cls, strategy, decoder):
        new = cls(strategy.initializer, strategy.mutation_handler)
        new.n_children = strategy.n_children
        new.decoder = decoder
        # Diagnostics: who improves the elite, and how good each kind of child is.
        new.stats = {
            kind: {"improvements": 0, "scores": [], "donor_nodes": []}
            for kind in ("mutant", "graft")
        }
        return new

    def active_nodes(self, genotype):
        """Indices of the active function nodes, in topological (index) order."""
        adapter = self.decoder.adapter
        todo = [int(o) for o in adapter.get_outputs(genotype, CHROMOSOME)]
        active = set()
        while todo:
            node = todo.pop() - adapter.n_inputs
            if node < 0 or node in active:
                continue
            active.add(node)
            function = adapter.get_function(genotype, CHROMOSOME, MATRIX, node)
            arity = self.decoder.arity_of(MATRIX, function)
            edges = adapter.get_active_edges(genotype, CHROMOSOME, MATRIX, node, arity)
            todo.extend(int(e) for e in edges)
        return sorted(active)

    def transplant(self, donors):
        """Copy the donors' active nodes into the first slots of a new genome.

        Returns the genome, the number of used slots and, for each donor kept, its
        outputs expressed in the new genome.
        """
        adapter = self.decoder.adapter
        info = adapter.chromosomes_infos[MATRIX]
        capacity = adapter.n_nodes - MIN_NEW_NODES
        nodes, outputs = {}, []  # (function, sources, parameters) -> address
        for donor in donors:
            added = dict(nodes)
            address = {i: i for i in range(adapter.n_inputs)}
            for node in self.active_nodes(donor):
                function = int(adapter.get_function(donor, CHROMOSOME, MATRIX, node))
                arity = self.decoder.arity_of(MATRIX, function)
                edges = adapter.get_active_edges(donor, CHROMOSOME, MATRIX, node, arity)
                key = (
                    function,
                    tuple(address[int(e)] for e in edges),
                    tuple(adapter.get_parameters(donor, CHROMOSOME, MATRIX, node)),
                )
                added.setdefault(key, adapter.n_inputs + len(added))
                address[adapter.n_inputs + node] = added[key]
            if len(added) <= capacity:  # a donor is copied whole or not at all
                nodes = added
                donor_outputs = adapter.get_outputs(donor, CHROMOSOME)
                outputs.append([address[int(o)] for o in donor_outputs])

        genotype = adapter.new_genotype()
        for (function, sources, parameters), target in nodes.items():
            slot = target - adapter.n_inputs
            edges = np.random.randint(target, size=info.n_edges)
            edges[: len(sources)] = sources
            adapter.set_function(genotype, CHROMOSOME, MATRIX, slot, function)
            adapter.set_edges(genotype, CHROMOSOME, MATRIX, slot, edges)
            adapter.set_parameters(genotype, CHROMOSOME, MATRIX, slot, parameters)
        return genotype, len(nodes), outputs

    def graft(self, donors):
        adapter = self.decoder.adapter
        info = adapter.chromosomes_infos[MATRIX]
        genotype, used, _ = self.transplant(donors)
        for slot in range(used, adapter.n_nodes):
            function = np.random.randint(info.n_functions)
            edges = np.random.randint(adapter.n_inputs + slot, size=info.n_edges)
            parameters = np.random.randint(256, size=info.n_parameters)
            adapter.set_function(genotype, CHROMOSOME, MATRIX, slot, function)
            adapter.set_edges(genotype, CHROMOSOME, MATRIX, slot, edges)
            adapter.set_parameters(genotype, CHROMOSOME, MATRIX, slot, parameters)
        for output in range(adapter.n_outputs):
            source = np.random.randint(adapter.n_inputs + used, adapter.out_idx)
            adapter.set_output(genotype, CHROMOSOME, output, source)
        self.stats["graft"]["donor_nodes"].append(used)
        return genotype

    def step(self, population, x, y, decoder, fitness):
        elite = population.get_elite()
        for i in range(1, 1 + self.N_MUTANTS):
            population.individuals[i] = self.mutation_handler.mutate(elite.clone())
        donors = [elite] + population.individuals[1 : 1 + self.N_MUTANTS]
        for i in range(1 + self.N_MUTANTS, population.size):
            population.individuals[i] = self.graft(donors)

        predictions = decoder.decode_population(population, x)
        population.set_raw_fitness(fitness.batch(y, predictions, reduction="raw"))

        errors = population.get_raw().mean(axis=1)
        for i in range(1, population.size):
            kind = "mutant" if i <= self.N_MUTANTS else "graft"
            self.stats[kind]["scores"].append(float(1.0 - errors[i]))
        best = 1 + int(np.argmin(errors[1:]))
        if errors[best] < errors[0]:
            kind = "mutant" if best <= self.N_MUTANTS else "graft"
            self.stats[kind]["improvements"] += 1
        return self.selection(population)


def check_transplant():
    """Copied nodes must compute exactly what they computed in their donor."""
    np.random.seed(123)
    model = benchmark.build_model()
    model.model.initialize(1)
    strategy = GraftStrategy.from_strategy(model.strategy, model.decoder)
    x, _ = benchmark.load("training")
    donors = [strategy.initializer.random() for _ in range(3)]
    genotype, used, outputs = strategy.transplant(donors)
    assert len(outputs) == len(donors)
    for donor, donor_outputs in zip(donors, outputs, strict=True):
        for i, source in enumerate(donor_outputs):
            model.decoder.adapter.set_output(genotype, CHROMOSOME, i, source)
        expected, _ = model.decoder.decode(donor, x[:2])
        actual, _ = model.decoder.decode(genotype, x[:2])
        for e, a in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(e[0], a[0])
    print(f"transplant check passed ({len(donors)} donors, {used} shared nodes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    benchmark.prepare_data()
    check_transplant()
    out = benchmark.ROOT / "results" / f"melanoma_{args.generations}gen"
    out.mkdir(parents=True, exist_ok=True)

    def path(method, seed):
        return out / f"{method}_seed{seed}.json"

    todo = [
        (method, seed)
        for seed in range(args.seeds)
        for method in ("classic", "graft")
        if method == "graft" or not path(method, seed).exists()  # reuse baseline
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(benchmark.run, method, seed, args.generations, out)
            for method, seed in todo
        ]
        for job in as_completed(jobs):
            r = job.result()
            print(
                f"{r['method']:8s} seed {r['seed']}: train {r['train_ap50']:.3f} "
                f"test {r['test_ap50']:.3f} in {r['fit_seconds']:.0f}s",
                flush=True,
            )

    results = [
        json.loads(path(method, seed).read_text())
        for method in ("classic", "graft")
        for seed in range(args.seeds)
    ]
    benchmark.report(results, out, suffix="_experimental")

    scores = pd.DataFrame(results).pivot(index="seed", columns="method")
    for column in ("train_ap50", "test_ap50"):
        difference = scores[column]["graft"] - scores[column]["classic"]
        print(
            f"{column}: graft - classic = {difference.mean():+.3f} on average, "
            f"graft better on {(difference > 0).sum()}/{len(difference)} seeds"
        )
    for kind in ("mutant", "graft"):
        stats = [r["stats"][kind] for r in results if r["method"] == "graft"]
        values = np.concatenate([s["scores"] for s in stats])
        print(
            f"{kind}: {sum(s['improvements'] for s in stats)} elite improvements, "
            f"AP50 of children median {np.median(values):.3f}, "
            f"90th percentile {np.percentile(values, 90):.3f}"
        )
    used = np.concatenate(
        [r["stats"]["graft"]["donor_nodes"] for r in results if r["method"] == "graft"]
    )
    print(f"copied nodes per graft: mean {used.mean():.1f}, max {used.max()}")


if __name__ == "__main__":
    main()
