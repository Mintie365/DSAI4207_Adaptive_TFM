"""Independently verify selection routing, cache identity, and scored results."""
from collections import Counter
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score, roc_auc_score

from evaluate import CACHE, HERE, NEW, N_LABELS, SIZES, STRATEGIES, snapshot, sha
from src.utils import fingerprint, read_json, write_json


def choose_row(row):
    return max((0, 2, 1), key=row.__getitem__)


def verify_cache(config):
    rows = read_json(CACHE / "meta_predictions.json")
    logical = {(r["query_id"], r["strategy"]) for r in rows}
    key_counts = Counter(r["cache_key"] for r in rows)
    assert len(rows) == len(logical) == 15000
    assert logical == set(product({r["query_id"] for r in rows}, STRATEGIES))
    assert len(key_counts) == 14931 and Counter(key_counts.values()) == {1: 14862, 2: 69}
    cached = {p.stem for p in (CACHE / "greedy").glob("*.json")}
    assert cached == set(key_counts)
    looked_up = {}
    for row in rows:
        key = row["cache_key"]
        if key not in looked_up:
            record = read_json(CACHE / "greedy" / f"{key}.json")
            assert key == record["key"] == fingerprint(record["identity"])
            assert record["identity"] == {
                "dataset_manifest": config["dataset_fingerprint"], "query_id": row["query_id"],
                "prompt_hash": row["prompt_hash"], "operation": "greedy", "inference": config["qwen"]}
            assert record["prediction_sha256"] == fingerprint(record["prediction"])
            looked_up[key] = record
        assert all(row[name] == value for name, value in looked_up[key]["prediction"].items())
    return len(cached)


def verify():
    path = HERE / "verification.json"
    checks = read_json(path)
    assert checks["complete"]
    config = read_json(HERE / "experiment_config.json")
    seal = read_json(HERE / "selector_predictions_seal.json")
    assert sha(HERE / "summary.md") == checks["summary_sha256"]
    assert sha(HERE / "selector_predictions.csv") == seal["sha256"]
    assert sha(HERE / "experiment_config.json") == seal["config_sha256"]
    assert {p.name: sha(p) for p in (HERE / "models").iterdir()} == seal["model_sha256"]
    assert {p.name: sha(p) for p in (HERE / "figures").glob("*.png")} == checks["figure_sha256"]
    assert verify_cache(config) == 14931
    assert len(snapshot()) == checks["source_sha256_files_unchanged"]
    sealed_table = pd.read_csv(HERE / "selector_predictions.csv", float_precision="round_trip")
    p = sealed_table[[f"p_correct_{s}" for s in STRATEGIES]].to_numpy()
    assert sum(sealed_table.groupby(["split", "method"]).size()) == 25000
    assert np.array_equal(sealed_table.chosen_strategy, np.asarray(STRATEGIES)[list(map(choose_row, p))])
    difference = np.sort(p, axis=1)[:, 2] - np.sort(p, axis=1)[:, 1]
    assert np.array_equal(difference, sealed_table.strategy_probability_margin)

    correct = pd.read_csv(HERE / "meta_training_correctness.csv").set_index("query_id")
    oof = pd.read_csv(HERE / "oof_metrics.csv").set_index(["method", "fold", "strategy"])
    for method in NEW:
        frame = sealed_table.loc[sealed_table.method.eq(method) & sealed_table.split.eq("meta_training_oof")]
        assert len(frame) == frame.query_id.nunique() == SIZES["meta_training"]
        assert sorted(frame.groupby("fold").size()) == [1000] * 5
        labels = correct.loc[frame.query_id, [f"correct_{s}" for s in STRATEGIES]].to_numpy()
        is_informative = np.isin(labels.sum(1), [1, 2])
        for i, s in enumerate(STRATEGIES):
            for subset, mask in [("pooled", np.ones(len(labels), dtype=bool)), ("informative", is_informative)]:
                y = labels[mask, i]
                proba = frame.loc[mask, f"p_correct_{s}"]
                assert np.isclose(roc_auc_score(y, proba), oof.loc[(method, subset, s), "roc_auc"], atol=1e-12)
        selected = np.asarray([STRATEGIES.index(s) for s in frame.chosen_strategy])
        observed = labels[np.arange(len(labels)), selected]
        assert observed.sum() == oof.loc[(method, "pooled", "adaptive"), "correct_count"]

    contrasts = pd.read_csv(HERE / "paired_comparisons.csv")
    for split in ("validation", "test"):
        frame = pd.read_csv(HERE / f"{split}_scored_predictions.csv", dtype={"pattern": str}).set_index("query_id")
        metrics = pd.read_csv(HERE / f"{split}_metrics.csv").set_index("method")
        assert len(frame) == SIZES[split]
        gold = frame.gold_intent_id.to_numpy()
        methods = list(metrics.index)
        outcomes = {}
        for method in methods:
            classified = frame[f"predicted_intent_id_{method}"].to_numpy()
            outcomes[method] = classified == gold
            row = metrics.loc[method]
            assert outcomes[method].sum() == row.correct_count
            assert np.isclose(outcomes[method].mean(), row.accuracy)
            assert (classified == N_LABELS).sum() == row.invalid_count
            assert np.isclose(f1_score(gold, classified, labels=list(range(N_LABELS)), average="macro"), row.macro_f1)
            if method in NEW:
                frozen = sealed_table.loc[sealed_table.method.eq(method) & sealed_table.split.eq(split)]
                selected = frame.loc[frozen.query_id, f"strategy_{method}"].to_numpy()
                assert np.array_equal(frozen.chosen_strategy, selected)
                routed = np.column_stack(
                    [frame.loc[frozen.query_id, f"predicted_intent_id_fixed_{s}"] for s in STRATEGIES])
                chosen = np.asarray([STRATEGIES.index(s) for s in selected])
                assert np.array_equal(routed[np.arange(len(routed)), chosen],
                                      frame.loc[frozen.query_id, f"predicted_intent_id_{method}"])
            for baseline in ("balanced", "similar"):
                base_outcomes = frame[f"predicted_intent_id_fixed_{baseline}"].to_numpy() == gold
                switched = frame[f"strategy_{method}"].to_numpy() != baseline
                assert (switched & outcomes[method] & ~base_outcomes).sum() == row[f"beneficial_vs_{baseline}"]
                assert (switched & ~outcomes[method] & base_outcomes).sum() == row[f"harmful_vs_{baseline}"]
                assert (switched & (outcomes[method] == base_outcomes)).sum() == row[f"neutral_switches_vs_{baseline}"]
        pairs = contrasts.loc[contrasts.split.eq(split)]
        assert len(pairs) == 12
        correction = []
        for r in pairs.sort_values("mcnemar_p", kind="stable").itertuples():
            lhs, rhs = outcomes[r.method], outcomes[r.reference]
            win, lose = int((lhs & ~rhs).sum()), int((~lhs & rhs).sum())
            assert (win, lose) == (r.wins, r.losses)
            p0 = binomtest(win, win + lose, .5).pvalue if win + lose else 1.0
            assert np.isclose(p0, r.mcnemar_p, atol=1e-14, rtol=0)
            correction.append(min(1.0, p0 * (12 - len(correction))))
            assert np.isclose(max(correction), r.holm_p, atol=1e-14, rtol=0)
    checks["independent_end_to_end_checks_passed"] = True
    checks["verified_prompt_payload_digests"] = 14931
    checks["independent_switch_tables_verified"] = 32
    checks["independent_paired_comparisons_verified"] = 24
    write_json(path, checks)
    print("Independent checks passed. All cache payloads, routes, switch outcomes, metrics and seals verified.", flush=True)


if __name__ == "__main__":
    verify()
