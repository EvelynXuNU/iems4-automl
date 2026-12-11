from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from .common import ACTIVATIONS, Candidate


def domain(low=16, high=1024):
    return [Candidate(b, a) for b in range(low, high + 1) for a in ACTIVATIONS]


def roulette_probabilities(fitness):
    fitness = np.asarray(fitness, dtype=float)
    if fitness.ndim != 1 or not len(fitness) or not np.isfinite(fitness).all() or np.any(fitness < 0):
        raise ValueError("Roulette fitness must be finite and nonnegative")
    if fitness.sum() == 0:
        return np.full(len(fitness), 1 / len(fitness))
    return fitness / fitness.sum()


def crossover(first, second):
    """The single internal cut in a two-gene [B, activation] chromosome."""
    return Candidate(first.batch_size, second.activation), Candidate(second.batch_size, first.activation)


def mutate(candidate, rng, probability, low=16, high=1024):
    if not 0 <= probability <= 1:
        raise ValueError("Mutation probability must be in [0,1]")
    b, a = candidate.batch_size, candidate.activation
    if rng.random() < probability:
        # Global integer resampling gives every permissible B positive probability.
        b = int(rng.integers(low, high + 1))
    if rng.random() < probability:
        a = str(rng.choice(ACTIVATIONS))
    return Candidate(b, a)


@dataclass
class Individual:
    id: int
    candidate: Candidate
    fitness: float
    age: int = 0
    parents: tuple = ()
    origin: str = "initial"

    def to_dict(self):
        return asdict(self)


def replace_oldest(population, children):
    """All incumbents age once; replace oldest, breaking ties by oldest birth ID.

    Fitness is deliberately absent from survival. No historical-best elitism.
    """
    if len(children) > len(population):
        raise ValueError("More children than population slots")
    for individual in population:
        individual.age += 1
    removed = sorted(population, key=lambda i: (-i.age, i.id))[:len(children)]
    removed_ids = {i.id for i in removed}
    return [i for i in population if i.id not in removed_ids] + children, removed


def _check(budget, low, high):
    if not 16 <= low <= high <= 1024 or not 1 <= budget <= (high - low + 1) * 3:
        raise ValueError("Budget/domain outside the finite assignment space")


def genetic_search(objective, budget=30, seed=1, population_size=10, offspring=5,
                   mutation=0.25, low=16, high=1024, callback=None):
    _check(budget, low, high)
    if not 2 <= population_size <= budget or not 1 <= offspring <= population_size:
        raise ValueError("Invalid population or offspring count")
    if not 0 <= mutation <= 1:
        raise ValueError("Mutation probability must be in [0,1]")
    rng = np.random.default_rng(seed)
    space = domain(low, high)
    seen, trials, generations, population, individuals = set(), [], [], [], []
    result = {"method": "ga", "seed": seed, "budget": budget,
              "settings": {"population_size": population_size, "offspring": offspring,
                           "mutation": mutation, "low": low, "high": high},
              "trials": trials, "generations": generations, "individuals": individuals,
              "duplicate_proposals": 0}
    started = time.perf_counter()

    def evaluate(candidate, generation, parents=(), origin="initial"):
        value = float(objective(candidate))
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Expected finite fitness in [0,1]")
        individual = Individual(len(trials), candidate, value, parents=parents, origin=origin)
        seen.add(candidate)
        trials.append({"evaluation": len(trials) + 1, "generation": generation,
                       "candidate": candidate.to_dict(), "fitness": value,
                       "elapsed_seconds": time.perf_counter() - started})
        individuals.append(individual.to_dict())
        if callback:
            callback(result)
        return individual

    def snapshot(generation, removed=()):
        scores = [i.fitness for i in population]
        generations.append({"generation": generation, "mean": float(np.mean(scores)),
                            "maximum": max(scores), "unique_genomes": len({i.candidate for i in population}),
                            "population": [i.to_dict() for i in population],
                            "removed": [i.id for i in removed]})
        if callback:
            callback(result)

    initial = rng.choice(len(space), size=population_size, replace=False)
    population = [evaluate(space[int(i)], 0) for i in initial]
    snapshot(0)
    generation = 0
    while len(trials) < budget:
        generation += 1
        children = []
        for _ in range(min(offspring, budget - len(trials))):
            child = None
            parents = ()
            origin = "crossover+mutation"
            for _attempt in range(100):
                indexes = rng.choice(len(population), size=2,
                                     p=roulette_probabilities([i.fitness for i in population]))
                first, second = [population[int(i)] for i in indexes]
                crossed = crossover(first.candidate, second.candidate)[int(rng.integers(2))]
                proposal = mutate(crossed, rng, mutation, low, high)
                if proposal not in seen:
                    child, parents = proposal, (first.id, second.id)
                    break
                result["duplicate_proposals"] += 1
            if child is None:
                # A collapsed population must not cause an infinite duplicate loop.
                remaining = [c for c in space if c not in seen]
                child = remaining[int(rng.integers(len(remaining)))]
                origin = "diversity_restart"
            children.append(evaluate(child, generation, parents, origin))
        population, removed = replace_oldest(population, children)
        snapshot(generation, removed)
    winner = max(population, key=lambda i: (i.fitness, -i.id))
    result.update(winner=winner.candidate.to_dict(), winner_fitness=winner.fitness,
                  winner_id=winner.id, historical_best=max(t["fitness"] for t in trials),
                  seconds=time.perf_counter() - started, complete=True)
    if callback:
        callback(result)
    return result


@threadpool_limits.wrap(limits=1)
def bayesian_search(objective, budget=30, seed=1, initial_points=6, low=16, high=1024,
                    callback=None, verbose=2):
    from bayes_opt import BayesianOptimization
    from bayes_opt.acquisition import ExpectedImprovement
    from sklearn.gaussian_process.kernels import Matern

    _check(budget, low, high)
    if not 1 <= initial_points <= budget or low == high:
        raise ValueError("BO requires >=1 initial point and a nonconstant batch interval")
    rng = np.random.default_rng(seed)
    space, seen, trials = domain(low, high), set(), []
    # Non-float parameter support is documented as experimental in pinned version 3.1.0.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Non-float parameters.*")
        optimizer = BayesianOptimization(
            f=None, pbounds={"batch_size": (low, high, int), "activation": ACTIVATIONS},
            acquisition_function=ExpectedImprovement(xi=0.005),
            random_state=seed, verbose=verbose,
        )
    # ARD avoids treating the 1008-wide B interval as comparable to a one-hot category.
    optimizer.set_gp_params(kernel=Matern(length_scale=[max((high-low)/4, 1), 1, 1, 1], nu=2.5),
                            alpha=1e-6, normalize_y=True, n_restarts_optimizer=2)
    result = {"method": "bo", "seed": seed, "budget": budget, "trials": trials,
              "settings": {"initial_points": initial_points, "low": low, "high": high,
                           "acquisition": "ExpectedImprovement(xi=0.005)",
                           "kernel": "ARD Matern(nu=2.5), integer + one-hot categorical"},
              "duplicate_proposals": 0}
    started = time.perf_counter()
    for step in range(budget):
        proposal, origin = None, "initial" if step < initial_points else "acquisition"
        if step >= initial_points:
            for _ in range(10):
                p = optimizer.suggest()
                candidate = Candidate(int(p["batch_size"]), str(p["activation"]))
                if candidate not in seen:
                    proposal = candidate
                    break
                result["duplicate_proposals"] += 1
        if proposal is None:
            remaining = [c for c in space if c not in seen]
            proposal = remaining[int(rng.integers(len(remaining)))]
            if step >= initial_points:
                origin = "duplicate_fallback"
        value = float(objective(proposal))
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Expected finite fitness in [0,1]")
        optimizer.register(params=proposal.to_dict(), target=value)
        seen.add(proposal)
        trials.append({"evaluation": step + 1, "candidate": proposal.to_dict(), "fitness": value,
                       "origin": origin, "elapsed_seconds": time.perf_counter() - started})
        if callback:
            callback(result)
    winner = max(trials, key=lambda t: t["fitness"])
    result.update(winner=winner["candidate"], winner_fitness=winner["fitness"],
                  seconds=time.perf_counter() - started, complete=True)
    if callback:
        callback(result)
    return result


def random_search(objective, budget=30, seed=1, low=16, high=1024, callback=None):
    _check(budget, low, high)
    rng = np.random.default_rng(seed)
    space, trials = domain(low, high), []
    started = time.perf_counter()
    result = {"method": "random", "seed": seed, "budget": budget, "trials": trials,
              "settings": {"low": low, "high": high}}
    for i in rng.choice(len(space), size=budget, replace=False):
        candidate = space[int(i)]
        value = float(objective(candidate))
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Expected finite fitness in [0,1]")
        trials.append({"evaluation": len(trials)+1, "candidate": candidate.to_dict(),
                       "fitness": value, "elapsed_seconds": time.perf_counter()-started})
        if callback:
            callback(result)
    winner = max(trials, key=lambda t: t["fitness"])
    result.update(winner=winner["candidate"], winner_fitness=winner["fitness"],
                  seconds=time.perf_counter()-started, complete=True)
    if callback:
        callback(result)
    return result
