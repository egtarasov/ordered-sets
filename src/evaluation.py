import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from .baselines import make_baselines, tree_conditions
from .candidate_generation import LazyIntervalClassifier
from .data import ROOT, describe, load_datasets
from .pattern_structure import reference_counts
from .ranking_metrics import METRICS
from .topk_selection import MIN_MARGIN, MIN_WEIGHT, STRATEGIES, select_top_k, vote


SEEDS = (17, 29, 43, 71, 101)
BUDGETS = (1, 3, 5, 10)
WIDTH_CAP = 1.0
NEAR_BEST_F1 = 0.005


@dataclass(frozen=True)
class Configuration:
    metric: str
    strategy: str
    k: int | None
    max_width: float | None = None


PRIMARY = Configuration("custom", "shared", 5)
CAPPED = Configuration("custom", "shared", 5, WIDTH_CAP)
FULL = Configuration("custom", "shared", None)
GRID = tuple(
    Configuration(metric, strategy, k)
    for metric in (*METRICS, "random")
    for strategy in STRATEGIES
    for k in BUDGETS
)
TUNABLE = tuple(config for config in GRID if config.metric != "random")


def classification_scores(y, prediction):
    return {
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
    }


def fit_interval(dataset, training):
    started = perf_counter()
    model = LazyIntervalClassifier(dataset.X[training], dataset.y[training], training)
    return model, perf_counter() - started


def _query_configurations(configs, pool, random_seed, fallback):
    """Share the exhaustive study's rankings while timing each configuration."""
    rankings = {}
    for config in configs:
        if config.k is None:
            continue
        if config.metric not in rankings:
            started = perf_counter()
            order = pool.order(config.metric, random_seed)
            rankings[config.metric] = order, perf_counter() - started
    for config in configs:
        started = perf_counter()
        if config.k is None:
            selected = np.arange(len(pool.source_ids))
            ranking_seconds = 0
        else:
            order, ranking_seconds = rankings[config.metric]
            selected = select_top_k(order, pool.labels, config.k, config.strategy)
        decision = vote(pool.labels[selected], pool.weights[selected], fallback)
        yield config, decision, selected, ranking_seconds + perf_counter() - started


def _evaluate_lazy(model, dataset, testing, seed, configs):
    gathered = defaultdict(list)
    by_width = defaultdict(list)
    for config in configs:
        by_width[config.max_width].append(config)
    for row_id in testing:
        for width_cap, group in by_width.items():
            started = perf_counter()
            pool = model.candidates(dataset.X[row_id], max_width=width_cap)
            generation_seconds = perf_counter() - started
            for config, decision, selected, seconds in _query_configurations(
                group, pool, [seed, int(row_id)], model.fallback
            ):
                gathered[config].append((
                    decision, pool.generated, len(pool.source_ids), len(selected),
                    generation_seconds + seconds,
                ))
    return gathered


def _lazy_summary(entries, y):
    decisions, generated, scored, selected, seconds = zip(*entries, strict=True)
    prediction = np.array([decision.label for decision in decisions])
    abstain = np.array([decision.abstain for decision in decisions])
    errors = prediction != y
    return {
        **classification_scores(y, prediction),
        "abstention_rate": float(abstain.mean()),
        "covered_f1": classification_scores(y[~abstain], prediction[~abstain])["f1"]
        if np.any(~abstain) else None,
        "covered_errors": int(np.count_nonzero(errors & ~abstain)),
        "abstained_errors": int(np.count_nonzero(errors & abstain)),
        "generated": float(np.mean(generated)),
        "scored": float(np.mean(scored)),
        "retained": float(np.mean(selected)),
        "predict_ms": float(np.mean(seconds) * 1000),
    }


def _validation_choice(dataset, training, seed):
    inner_train, validation = train_test_split(
        training, test_size=0.25, random_state=seed, stratify=dataset.y[training]
    )
    model, _ = fit_interval(dataset, inner_train)
    outcomes = _evaluate_lazy(model, dataset, validation, seed, TUNABLE)
    f1s = {
        config: float(f1_score(
            dataset.y[validation], [e[0].label for e in outcomes[config]], zero_division=0
        ))
        for config in TUNABLE
    }
    best = max(f1s.values())
    eligible = [config for config in TUNABLE if f1s[config] >= best - NEAR_BEST_F1]
    choice = min(eligible, key=lambda config: (config.k, -f1s[config]))
    return choice, {
        "configuration": asdict(choice), "f1": f1s[choice], "best_f1": best,
        "train_size": len(inner_train), "validation_size": len(validation),
        "grid": [{"configuration": asdict(config), "f1": f1s[config]} for config in TUNABLE],
    }


def _evaluate_baselines(dataset, training, testing, seed):
    results = {}
    for name, model in make_baselines(seed).items():
        started = perf_counter()
        model.fit(dataset.X[training], dataset.y[training])
        fit_ms = (perf_counter() - started) * 1000
        test_X = dataset.X[testing]
        started = perf_counter()
        prediction = model.predict(test_X)
        predict_ms = (perf_counter() - started) * 1000 / len(test_X)
        results[name] = {
            **classification_scores(dataset.y[testing], prediction),
            "fit_ms": fit_ms, "predict_ms": predict_ms,
        }
        if name == "tree":
            results[name]["mean_path_conditions"] = float(tree_conditions(model, test_X).mean())
        if name == "knn":
            results[name]["neighbors"] = model[-1].n_neighbors
    return results


def _coverage_benchmark(model, dataset, testing):
    rng = np.random.default_rng(2001)
    bounds = [
        (np.minimum(model.X, query), np.maximum(model.X, query))
        for query in dataset.X[rng.choice(testing, size=12, replace=False)]
    ]
    for lower, upper in bounds:
        expected = reference_counts(model.X, model.y, lower, upper)
        actual = model.index.counts(lower, upper)
        for actual_count, expected_count in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(actual_count, expected_count)

    def time_implementation(counts):
        rounds = []
        for _ in range(3):
            started = perf_counter()
            for lower, upper in bounds:
                counts(lower, upper)
            rounds.append((perf_counter() - started) * 1000 / len(bounds))
        return float(np.median(rounds))

    reference_ms = time_implementation(
        lambda lower, upper: reference_counts(model.X, model.y, lower, upper)
    )
    packed_ms = time_implementation(model.index.counts)
    return {
        "reference_ms": reference_ms, "indexed_ms": packed_ms,
        "speedup": reference_ms / packed_ms, "queries": len(bounds),
        "boxes_per_query": len(model.X), "counts_equal": True,
    }


def _case_studies(model, dataset, testing, decisions, seed):
    """Pick one example per confusion cell, then use the lowest-margin unused rows."""
    truth = dataset.y[testing]
    predicted = np.array([decision.label for decision in decisions])
    margins = np.array([decision.margin for decision in decisions])
    picked = []
    for actual, prediction in ((0, 0), (1, 1), (0, 1), (1, 0)):
        matches = np.flatnonzero((truth == actual) & (predicted == prediction))
        if len(matches):
            picked.append(int(matches[np.argmin(testing[matches])]))
    for index in np.lexsort((testing, margins)):
        if len(picked) == 4:
            break
        if index not in picked:
            picked.append(int(index))

    examples = []
    for index in picked:
        row = int(testing[index])
        query = dataset.X[row]
        pool = model.candidates(query)
        selected, decision = pool.choose(
            PRIMARY.metric, PRIMARY.strategy, PRIMARY.k, model.fallback
        )
        candidates = []
        for candidate in selected:
            supporter, opposer = model.examples(pool, candidate, query)
            contrast = None
            if opposer is not None and supporter is not None:
                feature = int(np.argmax(abs(model.X[supporter] - model.X[opposer]) / model.scale))
                contrast = {
                    "feature": dataset.features[feature],
                    "supporter_value": float(model.X[supporter, feature]),
                    "opposer_value": float(model.X[opposer, feature]),
                }
            candidates.append({
                "source_id": int(pool.source_ids[candidate]),
                "class": int(pool.labels[candidate]),
                "tp": int(pool.tp[candidate]), "fp": int(pool.fp[candidate]),
                "fn": int(pool.fn[candidate]), "tn": int(pool.tn[candidate]),
                "precision": float(pool.scores["precision"][candidate]),
                "support": float(pool.scores["support"][candidate]),
                "locality": float(pool.scores["locality"][candidate]),
                "score": float(pool.scores[PRIMARY.metric][candidate]),
                "vote_weight": float(pool.weights[candidate]),
                "intervals": np.column_stack((pool.lower[candidate], pool.upper[candidate])).tolist(),
                "supporter_id": int(model.source_ids[supporter]) if supporter is not None else None,
                "opposer_id": int(model.source_ids[opposer]) if opposer is not None else None,
                "contrast": contrast,
            })
        examples.append({
            "seed": seed, "row_id": row, "features": query.tolist(), "true_label": int(truth[index]),
            "decision": asdict(decision), "configuration": asdict(PRIMARY),
            "candidates": candidates,
        })
    return examples


def _stability(dataset, indices, seeds):
    remainder, probes = train_test_split(
        indices, test_size=0.12, random_state=3031, stratify=dataset.y[indices]
    )
    splits = []
    for seed in seeds:
        training, _ = train_test_split(
            remainder, test_size=0.25, random_state=seed, stratify=dataset.y[remainder]
        )
        model, _ = fit_interval(dataset, training)
        ranked_ids = []
        predicted = []
        for row in probes:
            pool = model.candidates(dataset.X[row])
            order = pool.order(PRIMARY.metric)
            ranked_ids.append(pool.source_ids[order])
            selected = order[:PRIMARY.k]
            predicted.append(vote(pool.labels[selected], pool.weights[selected], model.fallback).label)
        splits.append((seed, training, ranked_ids, np.asarray(predicted)))

    def jaccard(a, b):
        left, right = set(a[:PRIMARY.k]), set(b[:PRIMARY.k])
        return len(left & right) / len(left | right)

    pairs = []
    for (seed_a, train_a, ranks_a, y_a), (seed_b, train_b, ranks_b, y_b) in combinations(splits, 2):
        common = np.intersect1d(train_a, train_b)
        raw, conditional, top_one = [], [], []
        for a, b in zip(ranks_a, ranks_b, strict=True):
            raw.append(jaccard(a, b))
            a_common, b_common = a[np.isin(a, common)], b[np.isin(b, common)]
            conditional.append(jaccard(a_common, b_common))
            top_one.append(a_common[0] == b_common[0])
        pairs.append({
            "seeds": [seed_a, seed_b], "common_sources": len(common),
            "top_k_jaccard": float(np.mean(raw)),
            "common_top_k_jaccard": float(np.mean(conditional)),
            "common_top_one_agreement": float(np.mean(top_one)),
            "prediction_agreement": float(np.mean(y_a == y_b)),
        })
    return {"queries": len(probes), "configuration": asdict(PRIMARY), "pairs": pairs}


def _run_dataset(dataset, seeds, progress):
    indices = dataset.unique_rows()
    aggregate = {"eda": describe(dataset), "splits": []}
    for seed in seeds:
        progress(f"{dataset.name}: split {seed}")
        training, testing = train_test_split(
            indices, test_size=0.25, random_state=seed, stratify=dataset.y[indices]
        )
        choice, validation = _validation_choice(dataset, training, seed)
        model, fit_seconds = fit_interval(dataset, training)
        gathered = _evaluate_lazy(model, dataset, testing, seed, (*GRID, CAPPED, FULL))
        scores = {
            config: _lazy_summary(entries, dataset.y[testing])
            for config, entries in gathered.items()
        }
        aggregate["splits"].append({
            "seed": seed, "training_size": len(training), "test_size": len(testing),
            "test_class_counts": np.bincount(dataset.y[testing], minlength=2).tolist(),
            "index_fit_ms": fit_seconds * 1000,
            "baselines": _evaluate_baselines(dataset, training, testing, seed),
            "validation": validation,
            "validation_selected_test": scores[choice],
            "grid": [
                {"configuration": asdict(config), **scores[config]} for config in GRID
            ],
            "capped": scores[CAPPED], "full": scores[FULL],
        })
        if seed == seeds[0]:
            aggregate["coverage_benchmark"] = _coverage_benchmark(model, dataset, testing)
            if dataset.name == "banknote":
                decisions = [entry[0] for entry in gathered[PRIMARY]]
                aggregate["examples"] = _case_studies(model, dataset, testing, decisions, seed)
    progress(f"{dataset.name}: stability probes")
    aggregate["stability"] = _stability(dataset, indices, seeds)
    return aggregate


def run_study(seeds=SEEDS, progress=print):
    """Run the notebook's full study, returning JSON-serializable results."""
    seeds = tuple(seeds)
    if len(seeds) < 2 or len(seeds) != len(set(seeds)):
        raise ValueError("Supply at least two distinct seeds")
    with threadpool_limits(limits=1):
        return {
            "protocol": {
                "seeds": list(seeds), "budgets": list(BUDGETS), "width_cap": WIDTH_CAP,
                "primary": asdict(PRIMARY), "validation_f1_tolerance": NEAR_BEST_F1,
                "abstention_minimum_weight": MIN_WEIGHT, "abstention_minimum_margin": MIN_MARGIN,
                "python": platform.python_version(), "numpy": np.__version__,
                "scikit_learn": sklearn.__version__, "machine": platform.machine(),
                "system": platform.system(),
            },
            "datasets": {dataset.name: _run_dataset(dataset, seeds, progress) for dataset in load_datasets()},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/results.json")
    args = parser.parse_args()
    results = run_study(progress=lambda message: print(message, flush=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
