"""Fit CLINC150 correctness selectors, seal decisions, and score archived outputs."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import importlib.util
from itertools import product
from pathlib import Path
import os
import sys
from time import time

from filelock import FileLock
import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.label_parsing import parse_intent
from src.meta_features import FEATURES, STRATEGIES
from src.meta_selectors import TabPFNV2Selector
from src.utils import ROOT, fingerprint, read_json, versions, write_json

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "clinc150_8shot"
DATA, ARCHIVE, CACHE = ORIGINAL / "data", ORIGINAL / "results", HERE / "cache"
BANKING = HERE.parent / "banking77_8shot_ground_truth"
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))
os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(CACHE / "tabpfn"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

banking_spec = importlib.util.spec_from_file_location("banking_correctness_methods", BANKING / "evaluate.py")
banking = importlib.util.module_from_spec(banking_spec)
banking_spec.loader.exec_module(banking)
choose, holm, probability_metrics = banking.choose, banking.holm, banking.probability_metrics
numeric_metrics, oracle_choices = banking.numeric_metrics, banking.oracle_choices
paired_bootstrap, switching_counts = banking.paired_bootstrap, banking.switching_counts

SEED, FOLDS, RESAMPLES = 42, 5, 5000
N_LABELS, TIE_ORDER, LIKELIHOOD_TOL = 150, (0, 2, 1), 1e-6
SIZES = {"meta_training": 5000, "validation": 3000, "test": 4500}
FIXED = tuple(f"fixed_{s}" for s in STRATEGIES)
OLD = ("lr_likelihood", "tabpfn_likelihood")
NEW = ("lr_ground_truth", "tabpfn_ground_truth")
ORACLE, PRIMARY = "oracle", "balanced"
BASELINES = ("balanced", "similar")
COLUMNS = [f"correct_{s}" for s in STRATEGIES]
ARCHIVE_METHOD = dict(zip((*FIXED, *OLD, ORACLE),
                          ("always_similar", "always_diverse", "always_balanced",
                           "logistic_regression", "tabpfn_v2", "oracle_retrospective")))
PATTERNS = tuple(map("".join, product("01", repeat=3)))
PROB_COLS = [f"p_correct_{s}" for s in STRATEGIES]
MAIN_EXPECTED = {"validation": [2750, 2766, 2774, 2770, 2755, 2831],
                 "test": [4098, 4097, 4119, 4107, 4110, 4236]}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def jsonl(path):
    import json
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def table(path, key):
    return pd.read_csv(path, float_precision="round_trip", keep_default_na=False).set_index(key, verify_integrity=True)


def csv(frame, path, **kwargs):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, **kwargs)
    tmp.replace(path)


def checkpoint_info():
    info = read_json(ORIGINAL / "models/tabpfn_v2_metadata.json")["checkpoint"]
    local = ROOT / "data/hub_cache" / ("models--" + info["repository"].replace("/", "--"))
    local = local / "snapshots" / info["revision"] / info["filename"]
    assert sha(local) == info["sha256"]
    return {**info, "path": str(local.relative_to(ROOT))}


def snapshot():
    protocol = read_json(ARCHIVE / "frozen_protocol.json")
    for scope, paths in [(ORIGINAL, protocol["files"]), (ROOT, protocol["source_hashes"])]:
        for relative, digest in paths.items():
            assert sha(scope / relative) == digest, relative
    files = [ORIGINAL / file for file in protocol["files"]]
    files += [ROOT / file for file in protocol["source_hashes"]]
    files += sorted(DATA.glob("*.csv")) + sorted(DATA.glob("*.json"))
    files += sorted((DATA / "embeddings").glob("*.*"))
    files += sorted((ORIGINAL / "cache").glob("*_plans.jsonl"))
    files += sorted((ORIGINAL / "cache").glob("*_bootstrap.npz"))
    files += sorted(ARCHIVE.glob("*_features.csv"))
    files += sorted(ARCHIVE.glob("*_inference_identity.json"))
    files += sorted(ARCHIVE.glob("*_sealed_predictions.json"))
    files += sorted(ARCHIVE.glob("*_fixed_predictions.jsonl"))
    files += sorted(ARCHIVE.glob("*_paired_comparisons.csv"))
    files += [ARCHIVE / name for name in (
        "meta_label_scores.jsonl", "test_metrics.csv", "frozen_protocol.json", "verification.json")]
    files += [ROOT / checkpoint_info()["path"], BANKING / "evaluate.py"]
    files += [HERE.parent / "banking77_8shot_final_test/evaluation_metrics.py"]
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in sorted(set(files)) if path.is_file()}
    path = CACHE / "source_hashes.json"
    if path.exists():
        assert read_json(path) == hashes
    else:
        write_json(path, hashes)
    print(f"Verified {len(hashes)} source hashes.", flush=True)
    return hashes


def configuration():
    original = read_json(ARCHIVE / "frozen_protocol.json")
    assert original["best_fixed_selected_using_validation"] == PRIMARY
    assert original["config"]["features"] == FEATURES
    return {
        "original_protocol": original["config"],
        "dataset_fingerprint": read_json(DATA / "manifest.json")["fingerprint"],
        "intent_count": N_LABELS, "strategies": STRATEGIES, "features_in_model_order": FEATURES,
        "qwen": read_json(ARCHIVE / "score_inference_identity.json"),
        "embedding": read_json(DATA / "embeddings/index.json")["config"]["embedding"],
        "seed": SEED, "internal_cv": {"n_folds": FOLDS, "shuffle": True, "strata": "S/D/B correctness pattern"},
        "supervision": "Three independent binary greedy correctness labels; invalid prediction = incorrect",
        "logistic_regression": {"scaler": "StandardScaler fit on training partition only",
                                "C": 1.0, "class_weight": None, "max_iter": 2000},
        "tabpfn": {"version": "v2", "device": "mps", "n_estimators": 4, "checkpoint": checkpoint_info(),
                   "foundation_weight_finetuning": False, "final_prediction_batch_size": 1000},
        "route": "Argmax over the three estimated correctness probabilities",
        "exact_probability_tie_order": [STRATEGIES[i] for i in TIE_ORDER],
        "calibration": "No posthoc calibration; ten equal-width diagnostic bins",
        "fixed_baseline_rule": "Maximum original Validation accuracy with S/B/D tie order",
        "primary_fixed_from_validation": PRIMARY, "secondary_fixed": "similar",
        "statistics": {"resamples": RESAMPLES, "seed": SEED, "ci": "Query-paired 95% percentile",
                       "test": "Two-sided exact McNemar", "adjustment": "Holm across 12 prespecified contrasts per split"},
        "test_role": "Previously examined, supplementary only; use gold only after sealing all decisions",
        "versions": {**versions(), **{p: importlib.metadata.version(p) for p in ("tabpfn", "scipy", "matplotlib")}},
    }


def queries(split):
    data = table(DATA / f"{split}_queries.csv", "example_id")
    assert len(data) == SIZES[split] and set(data.columns) == {"text", "source_split", "partition"}
    assert (data.partition == split).all()
    return data.rename_axis("query_id")


def features(split, ids):
    data = table(ARCHIVE / f"{split}_features.csv", "query_id")
    assert set(data.columns) == set(FEATURES) and set(data.index) == set(ids)
    assert np.isfinite(data.to_numpy()).all()
    return data.loc[ids, FEATURES]


def gold_for(split, query_table, names):
    data = table(DATA / f"{split}.csv", "example_id")
    assert set(data.index) == set(query_table.index)
    aligned = data.loc[query_table.index]
    gold = aligned.label.to_numpy()
    assert np.array_equal(np.asarray(names)[gold], aligned.label_name.to_numpy())
    assert np.array_equal(aligned.text.to_numpy(), query_table.text.to_numpy())
    assert set(gold) == set(range(N_LABELS))
    return gold


def records_index(records, ids):
    by_key = {(row["query_id"], row["strategy"]): row for row in records}
    assert len(records) == len(by_key) == (len(ids) * 3)
    assert set(by_key) == set(product(ids, STRATEGIES))
    return by_key


def fixed_outputs(split, ids, names, generation=None):
    if generation is None:
        path = ARCHIVE / f"{split}_fixed_predictions.jsonl"
        sealed = read_json(ARCHIVE / f"{split}_sealed_predictions.json")
        assert sealed["n"] == len(ids) and sealed["prediction_sha256"] == sha(path)
        rows = jsonl(path)
    else:
        path = CACHE / "meta_predictions.json"
        assert sha(path) == generation["predictions_sha256"]
        rows = read_json(path)
    by_key = records_index(rows, ids)
    plans_path = ORIGINAL / f"cache/{split}_plans.jsonl"
    assert sha(plans_path) == read_json(ARCHIVE / "plan_manifest.json")[split]["sha256"]
    plan_rows = jsonl(plans_path)
    plans = {row["query_id"]: row for row in plan_rows}
    assert len(plan_rows) == len(plans) == len(ids) and set(plans) == set(ids)
    identity = read_json(ARCHIVE / ("score_inference_identity.json" if generation else f"{split}_inference_identity.json"))
    identity.pop("clinc_prompt_version")
    identity_hash = fingerprint(identity)
    if generation:
        assert generation["inference_identity_hash"] == identity_hash
    codes = {name: i for i, name in enumerate(names)}
    codes[None] = N_LABELS
    matrix = np.empty((len(ids), 3), dtype=int)
    for index, q in enumerate(ids):
        plan = plans[q]
        for i, s in enumerate(STRATEGIES):
            row = by_key[q, s]
            ordered = sorted(plan["demonstrations"][s], key=lambda item: (-item["similarity"], item["example_id"]))
            demos = [item["example_id"] for item in ordered]
            assert row["demo_ids"] == demos and len(set(demos)) == 8 and set(demos) <= set(plan["candidate_ids"])
            assert row["prompt_hash"] == plan["prompt_hashes"][s] and row["prompt_tokens"] == plan["prompt_tokens"][s]
            assert row["actual_device"] == "mps" and row["inference_identity_hash"] == identity_hash
            assert 0 <= row["generated_tokens"] <= 32
            assert all(row[key] == val for key, val in parse_intent(row["raw_output"], names).items())
            matrix[index, i] = codes[row["predicted_label"]]
    return matrix, by_key


def historical_choices(split, ids):
    seal = read_json(ARCHIVE / f"{split}_sealed_predictions.json")
    predictions = {}
    for method, prefix in zip(OLD, ("logistic_regression", "tabpfn_v2")):
        path = ARCHIVE / f"{prefix}_{split}_choices.csv"
        assert sha(path) == seal["choices"][prefix]
        by_id = table(path, "query_id")
        assert set(by_id.index) == set(ids)
        rows = by_id.loc[ids]
        p = rows[[f"probability_class_{i}" for i in range(3)]].to_numpy()
        selected = rows.strategy_class.to_numpy()
        assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1.0)
        assert np.array_equal(selected, p.argmax(axis=1))
        assert np.array_equal(np.asarray(STRATEGIES)[selected], rows.strategy.to_numpy())
        predictions[method] = (selected, p)
    return predictions


def pattern_array(correct):
    return np.array(["".join(str(int(c)) for c in row) for row in correct])


def describe(values, thresholds):
    result = {"n": len(values)}
    if len(values):
        result.update(mean=float(values.mean()), std=float(values.std()))
        for name, quantile in [("min", 0), ("q05", .05), ("q25", .25), ("median", .5),
                               ("q75", .75), ("q95", .95), ("max", 1)]:
            result[name] = float(np.quantile(values, quantile))
        result.update({f"proportion_le_{t:g}": float((values <= t).mean()) for t in thresholds})
    return result


def analyze_meta(x, y, raw, names, gold):
    path = ARCHIVE / "meta_label_scores.jsonl"
    scores = records_index(jsonl(path), x.index)
    assert Counter(r["prompt_hash"] for r in scores.values()) == Counter(r["prompt_hash"] for r in raw.values())
    matrix = np.empty(y.shape, dtype=float)
    for i, q in enumerate(x.index):
        for j, strategy in enumerate(STRATEGIES):
            record = scores[q, strategy]
            assert record["target_label"] == names[gold[i]] and not record["includes_eos"]
            assert all(record[k] == raw[q, strategy][k] for k in ("demo_ids", "prompt_hash", "prompt_tokens"))
            assert np.isclose(record["sum_log_likelihood"] / record["label_token_count"],
                              record["mean_log_likelihood"], atol=0, rtol=np.finfo(np.float32).eps)
            matrix[i, j] = record["mean_log_likelihood"]
    assert np.isfinite(matrix).all() and (matrix <= 0).all()
    top = matrix.max(1)
    order = np.asarray(TIE_ORDER)
    within = (top[:, None] - matrix) <= LIKELIHOOD_TOL
    picked = order[np.argmax(within[:, order], axis=1)]
    historical = table(ARCHIVE / "meta_training_dataset.csv", "query_id").loc[x.index]
    assert np.array_equal(historical.target_class.to_numpy(), picked)
    assert np.array_equal(historical.target_strategy.to_numpy(), np.asarray(STRATEGIES)[picked])
    assert np.allclose(historical[FEATURES].to_numpy(), x.to_numpy(), atol=5e-16, rtol=0)
    assert np.array_equal(historical[[f"{s}_log_likelihood" for s in STRATEGIES]].to_numpy(), matrix)
    assert np.array_equal(historical.tied_strategies, within.sum(1))
    ordered = np.sort(matrix, axis=1)
    gap = ordered[:, 2] - ordered[:, 1]
    assert np.allclose(gap, historical.score_margin, atol=1e-14, rtol=0)
    selected_right = y[np.arange(len(y)), picked]
    bits = pattern_array(y)
    count = y.sum(axis=1)
    informative = (count > 0) & (count < 3)
    signed = np.full(len(y), np.nan)
    signed[informative] = (np.where(y[informative], matrix[informative], -np.inf).max(1) -
                          np.where(~y[informative], matrix[informative], -np.inf).max(1))

    labels = x.assign(**dict(zip(COLUMNS, y.T.astype(int))),
                      original_likelihood_meta_label=np.asarray(STRATEGIES)[picked])
    csv(labels, HERE / "meta_training_correctness.csv")
    detail = pd.DataFrame({"query_id": x.index, "pattern": bits, "n_correct": count, "informative": informative,
                           "likelihood_strategy": np.asarray(STRATEGIES)[picked],
                           "likelihood_selected_correct": selected_right, "top_two_log_likelihood_margin": gap,
                           "best_correct_minus_best_incorrect_log_likelihood": signed,
                           "effective_tie": within.sum(1) > 1})
    csv(detail, HERE / "likelihood_margins_by_query.csv", index=False)

    groups = {"overall": np.ones(len(y), dtype=bool), "all_succeed": count == 3, "all_fail": count == 0,
              "informative": informative, "exactly_one_correct": count == 1, "two_correct": count == 2,
              "any_correct": count > 0, **{f"pattern_{pattern}": bits == pattern for pattern in PATTERNS}}
    summaries, margin_rows = {}, []
    for name, mask in groups.items():
        summaries[name] = {"count": int(mask.sum()), "proportion": float(mask.mean()),
                           "likelihood_correct": int(selected_right[mask].sum()),
                           "likelihood_alignment": float(selected_right[mask].mean()) if mask.any() else None}
        for measures, values in [("top_two_log_likelihood", gap[mask]),
                                 ("best_correct_minus_best_incorrect", signed[mask & informative])]:
            margin_rows.append({"group": name, "margin": measures,
                                **describe(values, (-LIKELIHOOD_TOL, 0, LIKELIHOOD_TOL, .0001, .001, .01, .1))})
    references = {s: float(y[informative, i].mean()) for i, s in enumerate(STRATEGIES)}
    references["uniform_random_expected"] = float(count[informative].mean() / 3)
    alignment = {**summaries, "n": len(y), "oracle_accuracy": float((count > 0).mean()),
                 "likelihood_label_meta_training_accuracy": float(selected_right.mean()),
                 "informative_baselines": references,
                 "informative_likelihood_minus_reference": {
                     s: float(selected_right[informative].mean()) - value for s, value in references.items()},
                 "likelihood_strategy_counts": {s: int((picked == i).sum()) for i, s in enumerate(STRATEGIES)},
                 "effective_likelihood_tie_count": int((within.sum(1) > 1).sum()),
                 "negative_signed_margin_informative": int((signed[informative] < 0).sum()),
                 "zero_signed_margin_informative": int((signed[informative] == 0).sum()),
                 "positive_signed_margin_informative": int((signed[informative] > 0).sum()),
                 "likelihood_score_tolerance": LIKELIHOOD_TOL}
    alignment["all_success_share_within_top_two_margin"] = {
        str(t): {"n": int((gap <= t).sum()), "all_success_n": int(((gap <= t) & (count == 3)).sum()),
                 "all_success_share": float((count[gap <= t] == 3).mean()) if (gap <= t).any() else None}
        for t in (LIKELIHOOD_TOL, .0001, .001, .01, .1)}
    csv(pd.DataFrame(margin_rows), HERE / "likelihood_margin_analysis.csv", index=False)
    write_json(HERE / "likelihood_correctness_alignment.json", alignment)
    return pd.Series(bits, index=x.index), picked, alignment


def model_batches(method, train_x, train_y, query_x, spec, model_dir=None):
    scores = np.empty((len(query_x), len(STRATEGIES)))
    for index, strategy in enumerate(STRATEGIES):
        if method == NEW[0]:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=SEED))
        else:
            tab = spec["tabpfn"]
            checkpoint = {**tab["checkpoint"], "path": str(ROOT / tab["checkpoint"]["path"])}
            model = TabPFNV2Selector({"seed": SEED, "tabpfn": tab}, checkpoint).model
        model.fit(train_x, train_y[:, index].astype(int))
        assert np.array_equal(model.classes_, [0, 1])
        if method == NEW[0]:
            scores[:, index] = model.predict_proba(query_x)[:, 1]
            if model_dir:
                joblib.dump(model, model_dir / f"{method}_{strategy}.joblib")
        else:
            assert model.devices_ == (model.devices_[0],) and model.devices_[0].type == "mps"
            assert getattr(model, "tuned_classification_thresholds_", None) is None
            for offset in range(0, len(query_x), tab["final_prediction_batch_size"]):
                sl = slice(offset, offset + tab["final_prediction_batch_size"])
                scores[sl, index] = model.predict_proba(query_x[sl])[:, 1]
            if model_dir:
                model.save_fit_state(model_dir / f"{method}_{strategy}.tabpfn_fit")
        print(f"{method} / {strategy}. Fit {len(train_x)} rows, predicted {len(query_x)}.", flush=True)
    choose(scores)
    return scores


def fit_checkpoint(method, train_x, train_y, query_x, spec, name, model_dir=None):
    input_fingerprints = [hashlib.sha256(np.ascontiguousarray(item).tobytes()).hexdigest()
                          for item in (train_x, train_y, query_x)]
    key = fingerprint({"inputs": input_fingerprints, "config": spec, "method": method,
                       "code": sha(Path(__file__))})
    path = CACHE / "selectors" / f"{name}_{method}_{key[:16]}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as prior:
            assert prior["key"].item() == key
            scores = prior["scores"]
        assert scores.shape == (len(query_x), 3)
        choose(scores)
        return scores
    scores = model_batches(method, train_x, train_y, query_x, spec, model_dir)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, key=key, scores=scores)
    tmp.replace(path)
    return scores


def selector_table(split, method, ids, probabilities, folds=None):
    ordered = np.sort(probabilities, axis=1)
    selected = choose(probabilities)
    return pd.DataFrame({"split": split, "method": method, "query_id": ids,
                         "chosen_strategy": np.asarray(STRATEGIES)[selected],
                         "exact_top_probability_tie": (ordered[:, 2] == ordered[:, 1]),
                         "strategy_probability_margin": ordered[:, 2] - ordered[:, 1],
                         "fold": folds if folds is not None else "",
                         **dict(zip(PROB_COLS, probabilities.T))})


def add_switches(row, correct, selection):
    chosen = correct[np.arange(len(correct)), selection]
    for s in BASELINES:
        base = STRATEGIES.index(s)
        reference = correct[:, base]
        moves = switching_counts(reference, chosen, selection != base)
        for field, value in moves.items():
            column = "adaptive_gain" if field == "gain_vs_similar" else field
            row[f"{column}_vs_{s}"] = value
        headroom = int((~reference & correct.any(1)).sum())
        row[f"recoverable_errors_vs_{s}"] = headroom
        row[f"gross_rescue_rate_vs_{s}"] = moves["beneficial"] / headroom if headroom else np.nan
        row[f"net_oracle_headroom_realized_vs_{s}"] = ((moves["beneficial"] - moves["harmful"]) / headroom
                                                    if headroom else np.nan)
    return row


def oof_predictions(x, y, patterns, spec):
    strata = patterns.copy()
    rare = strata.map(strata.value_counts()).lt(FOLDS)
    strata.loc[rare] = "rare"
    if 0 < rare.sum() < FOLDS:
        strata.loc[rare] = strata.loc[~rare].mode().iloc[0]
    folds = np.zeros(len(y), dtype=int)
    prevalence = np.empty_like(y, dtype=float)
    scores = {method: np.full(y.shape, np.nan) for method in NEW}
    splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    for fold, (train, held_out) in enumerate(splitter.split(x, strata), start=1):
        assert not np.intersect1d(train, held_out).size and (folds[held_out] == 0).all()
        folds[held_out] = fold
        prevalence[held_out] = y[train].mean(axis=0)
        for method in NEW:
            scores[method][held_out] = fit_checkpoint(method, x[train], y[train], x[held_out], spec, f"fold{fold}")
    assert (folds > 0).all() and len(set(folds)) == FOLDS
    return scores, folds, prevalence


def write_oof(scores, folds, prevalence, correct):
    n_correct = correct.sum(1)
    masks = {"pooled": np.ones(len(correct), dtype=bool), "informative": (n_correct > 0) & (n_correct < 3),
             **{str(i): folds == i for i in range(1, FOLDS + 1)}}
    rows, bins = [], []
    for method, probabilities in scores.items():
        selection = choose(probabilities)
        for name, mask in masks.items():
            for i, strategy in enumerate(STRATEGIES):
                y, p = correct[mask, i].astype(int), probabilities[mask, i]
                ref = prevalence[mask, i]
                metrics, reliability = probability_metrics(y, p)
                rows.append({"method": method, "fold": name, "strategy": strategy, **metrics,
                             "prevalence_reference_brier": brier_score_loss(y, ref),
                             "prevalence_reference_log_loss": log_loss(y, ref, labels=[0, 1])})
                if name in ("pooled", "informative"):
                    bins.extend({"method": method, "fold": name, "strategy": strategy, **r} for r in reliability)
            outcomes, selected = correct[mask], selection[mask]
            joined = outcomes[np.arange(len(selected)), selected]
            row = {"method": method, "fold": name, "strategy": "adaptive", "n": len(joined),
                   "accuracy": joined.mean(), "correct_count": int(joined.sum()),
                   "oracle_accuracy": outcomes.any(1).mean(),
                   "oracle_gap": outcomes.any(1).mean() - joined.mean()}
            row.update({f"fixed_{s}_accuracy": outcomes[:, i].mean() for i, s in enumerate(STRATEGIES)})
            row.update({f"selected_{s}": int((selected == i).sum()) for i, s in enumerate(STRATEGIES)})
            rows.append(add_switches(row, outcomes, selected))
    csv(pd.DataFrame(rows), HERE / "oof_metrics.csv", index=False)
    csv(pd.DataFrame(bins), HERE / "oof_calibration_bins.csv", index=False)
    return masks


def probability_margins(split, method, correct, selected, probabilities):
    sorted_p = np.sort(probabilities, axis=1)
    gap = sorted_p[:, 2] - sorted_p[:, 1]
    chosen = correct[np.arange(len(correct)), selected]
    n_right = correct.sum(1)
    masks = {("all", ""): np.ones(len(gap), dtype=bool),
             ("informative", ""): (n_right > 0) & (n_right < 3),
             ("noninformative", ""): (n_right == 0) | (n_right == 3)}
    for baseline in BASELINES:
        index = STRATEGIES.index(baseline)
        prior, switched = correct[:, index], selected != index
        masks.update({("switched", baseline): switched,
                      ("beneficial", baseline): switched & ~prior & chosen,
                      ("harmful", baseline): switched & prior & ~chosen,
                      ("neutral", baseline): switched & (prior == chosen),
                      ("unchanged", baseline): ~switched})
    return [{"split": split, "method": method,
             "probability_target": "binary_correctness" if method in NEW else "likelihood_strategy_class",
             "group": group, "reference": baseline, **describe(gap[mask], (0, .005, .01, .02, .05, .1))}
            for (group, baseline), mask in masks.items()]


def pattern_rows(split, correct, likelihood_pick=None):
    bits = pattern_array(correct)
    picked_correct = correct[np.arange(len(bits)), likelihood_pick] if likelihood_pick is not None else None
    rows = []
    for pattern in PATTERNS:
        group = bits == pattern
        row = {"split": split, "pattern": pattern, "split_n": len(bits),
               "count": int(group.sum()), "proportion": group.mean(), "n_correct_strategies": pattern.count("1"),
               "informative": pattern.count("1") in (1, 2)}
        if picked_correct is not None:
            row["likelihood_selected_correct_count"] = int(picked_correct[group].sum())
            row["likelihood_selected_correct_rate"] = picked_correct[group].mean() if group.any() else np.nan
        rows.append(row)
    return rows


def evaluate_split(split, ids, gold, outputs, locked_new):
    n = len(gold)
    correct = outputs == gold[:, None]
    historical = historical_choices(split, ids)
    applied = {method: (choose(p), p) for method, p in locked_new.items()}
    selections = {m: np.full(n, i) for i, m in enumerate(FIXED)}
    selections.update({m: picked for m, (picked, _) in {**historical, **applied}.items()})
    selections[ORACLE] = oracle_choices(correct)
    if split == "validation":
        top = max(TIE_ORDER, key=lambda i: correct[:, i].sum())
        assert STRATEGIES[top] == PRIMARY
    routed = {m: outputs[np.arange(n), selection] for m, selection in selections.items()}
    outcomes = {m: prediction == gold for m, prediction in routed.items()}
    acc_boot, f1_boot = paired_bootstrap(gold, np.column_stack(list(routed.values())), RESAMPLES, SEED, n_labels=N_LABELS)
    columns = {method: i for i, method in enumerate(routed)}
    stats = []
    for method, prediction in routed.items():
        method_metrics = numeric_metrics(gold, prediction, n_labels=N_LABELS)
        independently = f1_score(gold, prediction, labels=np.arange(N_LABELS), average="macro", zero_division=0)
        assert np.isclose(method_metrics["macro_f1"], independently, atol=1e-14, rtol=0)
        assert method_metrics["accuracy"] == accuracy_score(gold, prediction)
        row = {"split": split, "method": method, "n": n, **method_metrics,
               "oracle_accuracy": correct.any(1).mean(), "oracle_gap": correct.any(1).mean() - method_metrics["accuracy"]}
        for field, bootstrap in [("accuracy", acc_boot), ("macro_f1", f1_boot)]:
            row[f"{field}_ci_low"], row[f"{field}_ci_high"] = np.quantile(bootstrap[:, columns[method]], [.025, .975])
        for i, s in enumerate(STRATEGIES):
            row[f"selected_{s}"] = int((selections[method] == i).sum())
            row[f"selection_rate_{s}"] = row[f"selected_{s}"] / n
        stats.append(add_switches(row, correct, selections[method]))
    metrics = pd.DataFrame(stats).set_index("method", verify_integrity=True)
    archived = table(ARCHIVE / f"{split}_metrics.csv", "method")
    assert metrics.loc[list(ARCHIVE_METHOD), "correct_count"].tolist() == MAIN_EXPECTED[split]
    for new_name, old_name in ARCHIVE_METHOD.items():
        for field in ("accuracy", "macro_f1", "invalid_rate", "invalid_count", "correct_count"):
            assert np.isclose(metrics.loc[new_name, field], archived.loc[old_name, field], atol=1e-12, rtol=0)
    contrasts = [(m, f"fixed_{s}") for m in (*OLD, *NEW) for s in BASELINES]
    contrasts += [(NEW[0], OLD[0]), (NEW[1], OLD[1]), (NEW[1], NEW[0]), (OLD[1], OLD[0])]
    comparisons = []
    for method, ref in contrasts:
        wins = int((outcomes[method] & ~outcomes[ref]).sum())
        losses = int((~outcomes[method] & outcomes[ref]).sum())
        row = {"split": split, "method": method, "reference": ref, "n": n,
               "wins": wins, "losses": losses, "concordant": n - wins - losses,
               "accuracy_difference": (wins - losses) / n,
               "macro_f1_difference": metrics.loc[method, "macro_f1"] - metrics.loc[ref, "macro_f1"],
               "mcnemar_p": binomtest(wins, wins + losses, .5).pvalue if wins + losses else 1.0}
        if ref in ("fixed_balanced", "fixed_similar"):
            base = ref.removeprefix("fixed_")
            assert wins == metrics.at[method, f"beneficial_vs_{base}"]
            assert losses == metrics.at[method, f"harmful_vs_{base}"]
        for field, bootstrap in [("accuracy", acc_boot), ("macro_f1", f1_boot)]:
            diff = bootstrap[:, columns[method]] - bootstrap[:, columns[ref]]
            row[f"{field}_ci_low"], row[f"{field}_ci_high"] = np.quantile(diff, [.025, .975])
        comparisons.append(row)
    comparisons = pd.DataFrame(comparisons)
    comparisons["holm_p"] = holm(comparisons.mcnemar_p)
    csv(metrics.reset_index()[["split", "method", *metrics.columns.drop("split")]], HERE / f"{split}_metrics.csv", index=False)
    np.savez_compressed(CACHE / f"{split}_bootstrap.npz", accuracy=acc_boot, macro_f1=f1_boot, methods=list(routed))
    routing = pd.DataFrame({"query_id": ids, "gold_intent_id": gold, "pattern": pattern_array(correct),
                            **{f"predicted_intent_id_{m}": p for m, p in routed.items()},
                            **{f"strategy_{m}": np.asarray(STRATEGIES)[p] for m, p in selections.items()}})
    csv(routing, HERE / f"{split}_scored_predictions.csv", index=False)
    margins = [row for m, (picked, p) in {**historical, **applied}.items()
               for row in probability_margins(split, m, correct, picked, p)]
    return comparisons, pattern_rows(split, correct), margins


def run():
    with FileLock(str(HERE / ".evaluation.lock"), timeout=0):
        historical = snapshot()
        spec = configuration()
        config_path = HERE / "experiment_config.json"
        decisions_file = HERE / "selector_predictions.csv"
        seal_path = HERE / "selector_predictions_seal.json"
        model_dir = HERE / "models"
        if seal_path.exists():
            assert fingerprint(read_json(config_path)) == fingerprint(spec)
        else:
            write_json(config_path, spec)
        state = read_json(CACHE / "generation_status.json")
        assert state["complete"] and state["rows"] == 15000 and state["distinct_generations"] == 14931
        assert state["original_likelihood_sha256"] == sha(ARCHIVE / "meta_label_scores.jsonl")
        names = read_json(DATA / "label_mapping.json")["id_to_label"]
        assert len(set(names)) == len(names) == N_LABELS
        query = {s: queries(s) for s in SIZES}
        feature = {s: features(s, q.index) for s, q in query.items()}
        train_query = query["meta_training"]
        train_x = feature["meta_training"]
        train_gold = gold_for("meta_training", train_query, names)
        train_fixed, greedy = fixed_outputs("meta_training", train_query.index, names, state)
        train_y = train_fixed == train_gold[:, None]
        patterns, likelihood_pick, _ = analyze_meta(train_x, train_y, greedy, names, train_gold)
        print("Verified 15,000 greedy rows against likelihood and plans.", flush=True)
        by_prompt = Counter(r["cache_key"] for r in greedy.values())
        assert len(by_prompt) == 14931 and Counter(by_prompt.values()) == {1: 14862, 2: 69}
        sorted_splits = ("validation", "test")
        if not seal_path.exists():
            oof, folds, prevalence = oof_predictions(train_x.to_numpy(), train_y, patterns, spec)
            write_oof(oof, folds, prevalence, train_y)
            results = [selector_table("meta_training_oof", method, train_query.index, p, folds) for method, p in oof.items()]
            external_x = pd.concat([feature[s] for s in sorted_splits]).to_numpy()
            model_dir.mkdir(exist_ok=True)
            external_scores = {m: fit_checkpoint(m, train_x.to_numpy(), train_y, external_x, spec, "full", model_dir)
                               for m in NEW}
            at = SIZES["validation"]
            for split, idx in zip(sorted_splits, (slice(None, at), slice(at, None))):
                results.extend(selector_table(split, m, feature[split].index, p[idx]) for m, p in external_scores.items())
            decisions = pd.concat(results, ignore_index=True)
            assert len(decisions) == 25000 and not decisions.duplicated(["split", "method", "query_id"]).any()
            csv(decisions, decisions_file, index=False)
            seal = {"sealed_unix": time(), "sha256": sha(decisions_file), "rows": len(decisions),
                    "gold_columns": [], "decision_inputs": ["Meta-training correctness and four features per split"],
                    "config_sha256": sha(HERE / "experiment_config.json"),
                    "model_sha256": {p.name: sha(p) for p in sorted(model_dir.iterdir()) if p.is_file()},
                    "baseline": PRIMARY}
            assert len(seal["model_sha256"]) == 6
            write_json(seal_path, seal)
            print("All Validation and Test selector decisions are sealed. Starting archived-output scoring.", flush=True)

        else:
            print("Using existing sealed decisions. No selector fitting or model changes.", flush=True)
            seal = read_json(seal_path)
        assert seal["baseline"] == PRIMARY and not seal["gold_columns"]
        assert seal["sha256"] == sha(decisions_file) and seal["config_sha256"] == sha(config_path)
        assert seal["model_sha256"] == {p.name: sha(p) for p in sorted(model_dir.iterdir()) if p.is_file()}

        locked = pd.read_csv(decisions_file, float_precision="round_trip", keep_default_na=False)
        assert len(locked) == seal["rows"] == 25000
        assert not locked.duplicated(["split", "method", "query_id"]).any()
        meta_locked = locked.loc[locked.split.eq("meta_training_oof")].set_index(["method", "query_id"], verify_integrity=True)
        oof = {}
        for method in NEW:
            selected = meta_locked.loc[method].loc[train_query.index]
            oof[method] = selected[PROB_COLS].to_numpy()
            assert np.array_equal(selected.chosen_strategy.to_numpy(), np.asarray(STRATEGIES)[choose(oof[method])])
        pairs, pattern_data, margin_data = [], pattern_rows("meta_training", train_y, likelihood_pick), []
        for method, probabilities in oof.items():
            margin_data.extend(probability_margins("meta_training_oof", method, train_y, choose(probabilities), probabilities))
        for split in sorted_splits:
            assert sha(decisions_file) == seal["sha256"]
            split_locked = locked.loc[locked.split.eq(split)].set_index(["method", "query_id"], verify_integrity=True)
            predictions = {}
            ids = query[split].index
            for method in NEW:
                selected = split_locked.loc[method].loc[ids]
                p = selected[PROB_COLS].to_numpy()
                assert np.array_equal(selected.chosen_strategy.to_numpy(), np.asarray(STRATEGIES)[choose(p)])
                predictions[method] = p
            outputs, _ = fixed_outputs(split, ids, names)
            gold = gold_for(split, query[split], names)
            comparisons, rows, margins = evaluate_split(split, ids, gold, outputs, predictions)
            pairs.append(comparisons)
            pattern_data.extend(rows)
            margin_data.extend(margins)
        csv(pd.concat(pairs, ignore_index=True), HERE / "paired_comparisons.csv", index=False)
        csv(pd.DataFrame(pattern_data), HERE / "correctness_patterns.csv", index=False)
        csv(pd.DataFrame(margin_data), HERE / "strategy_probability_margins.csv", index=False)
        assert historical == snapshot()
        assert sha(decisions_file) == seal["sha256"] == read_json(HERE / "selector_predictions_seal.json")["sha256"]
        write_json(HERE / "verification.json", {
            "numerical_evaluation_complete": True, "source_sha256_files_unchanged": len(historical),
            "historical_metrics_verified": 12, "meta_training_query_count": SIZES["meta_training"],
            "meta_training_greedy_rows": len(greedy), "original_likelihood_rows_verified": len(greedy),
            "original_likelihood_targets_reconstructed": len(train_gold),
            "distinct_qwen_meta_training_generations": len(by_prompt), "duplicate_strategy_rows": 69,
            "validation_qwen_predictions_reused": 9000, "test_qwen_predictions_reused": 13500,
            "new_validation_or_test_qwen_generations": 0, "new_likelihood_generations": 0,
            "oof_predictions_per_method": 5000, "sealed_predictions": len(locked),
            "selector_predictions_sha256_before_test_scoring": seal["sha256"],
            "test_gold_used_for_fitting_calibration_thresholds_or_selection": False,
            "primary_fixed_from_validation": PRIMARY, "secondary_fixed": "similar",
            "paired_bootstrap_resamples_per_split": RESAMPLES, "holm_contrasts_per_split": 12,
            "selector_device": "mps", "foundation_weights_finetuned": False})
        print("Stage 2 numerical evaluation complete.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", action="store_true")
    if parser.parse_args().snapshot:
        snapshot()
    else:
        run()
