"""Fit correctness selectors and evaluate them against archived predictions."""
import argparse
import hashlib
import importlib.metadata
from itertools import product
from pathlib import Path
import sys

from filelock import FileLock
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import json
from src.meta_features import FEATURES, STRATEGIES
from src.meta_selectors import TabPFNV2Selector
from src.utils import ROOT, read_json, versions, write_json

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "banking77_8shot_final_test"
P = ROOT / "results/phase3"
V = ROOT / "results/phase2/full_validation"
SPLITS = ROOT / "data/splits"
sys.path.insert(0, str(REF))
from evaluation_metrics import numeric_metrics, oracle_choices, paired_bootstrap, switching_counts

SEED = 42
FOLDS = 5
RESAMPLES = 5000
TIE_ORDER = (0, 2, 1)
FIXED = tuple(f"fixed_{s}" for s in STRATEGIES)
ORIGINAL = ("lr_likelihood", "tabpfn_likelihood")
NEW = ("lr_ground_truth", "tabpfn_ground_truth")
COLUMNS = [f"correct_{strategy}" for strategy in STRATEGIES]
ORACLE = "oracle"
INVALID = 77


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes():
    files = [
        *SPLITS.glob("*.csv"), SPLITS / "label_mapping.json", SPLITS / "split_manifest.json",
        *P.glob("*.csv"), P / "meta_label_scores.jsonl", P / "experiment_config.json",
        P / "tabpfn_checkpoint.json", *P.glob("predictions/*.csv"), *P.glob("models/*"),
        V / "predictions_gold_free.jsonl", V / "experiment_config.json",
        REF / "frozen_protocol.json", REF / "qwen_config.json", REF / "cache/plans.json",
        *[REF / "results" / filename for filename in (
            "new_predictions.jsonl", "similar_reused.jsonl", "test_features.csv",
            "logistic_regression_test.csv", "tabpfn_v2_test.csv", "sealed_predictions.json",
        )],
    ]
    return {str(path.relative_to(ROOT)): sha256(path) for path in sorted(files) if path.is_file()}


def config(device):
    checkpoint = read_json(P / "tabpfn_checkpoint.json")
    snapshot = ROOT / "data/hub_cache" / ("models--" + checkpoint["repository"].replace("/", "--"))
    path = snapshot / "snapshots" / checkpoint["revision"] / checkpoint["filename"]
    assert sha256(path) == checkpoint["sha256"]
    checkpoint["path"] = str(path.relative_to(ROOT))
    protocol = read_json(REF / "frozen_protocol.json")
    return {
        "seed": SEED, "dataset": "PolyAI/banking77",
        "split_sizes": {"demonstration_pool": 7000, "meta_training": 2000, "validation": 1003, "test": 3080},
        "dataset_manifest": read_json(SPLITS / "split_manifest.json")["fingerprint"],
        "shots": 8, "top_n": 32, "mmr_lambda": 0.5, "embedding": read_json(ROOT / "data/embeddings/index.json")["encoder"],
        "features": FEATURES, "strategies": STRATEGIES, "tie_order": [STRATEGIES[i] for i in TIE_ORDER],
        "probability_tie_rule": "Exact ties resolved in the specified order",
        "qwen": protocol["qwen_reference"], "prompt": read_json(REF / "qwen_config.json")["prompt"],
        "logistic_regression": {"C": 1.0, "class_weight": None, "max_iter": 2000, "preprocessing": "StandardScaler fit within training fold"},
        "tabpfn": {"version": "v2", "n_estimators": 4, "device": device, "checkpoint": checkpoint, "foundation_weight_finetuning": False},
        "cv": {"folds": FOLDS, "splitter": "Shuffled StratifiedKFold over correctness patterns", "rare_patterns": "Patterns with fewer than five samples share one stratum, merged into the largest stratum if needed"},
        "calibration": {"posthoc": False, "diagnostic": "10 equal-width bins, ECE, prevalence reference"},
        "best_fixed_rule": "Highest Validation accuracy, ties Similar then Balanced then Diverse",
        "statistics": {"bootstrap_resamples": RESAMPLES, "bootstrap_seed": SEED,
                       "ci": "paired 95% percentile for accuracy and macro-F1 differences",
                       "test": "two-sided exact McNemar", "correction": "Holm across unique contrasts separately per split"},
        "test_role": "Previously examined. Supplementary, with test gold used solely for evaluation.",
        "versions": {**versions(), **{p: importlib.metadata.version(p) for p in ("tabpfn", "scipy", "matplotlib")}},
    }


def read_split(split):
    frame = pd.read_csv(SPLITS / f"{split}.csv", keep_default_na=False).set_index("example_id", verify_integrity=True)
    frame.index.name = "query_id"
    return frame


def feature_table(path, query_ids):
    frame = pd.read_csv(path, float_precision="round_trip").set_index("query_id", verify_integrity=True)
    assert list(frame.columns) == FEATURES and set(frame.index) == set(query_ids)
    assert np.isfinite(frame.to_numpy()).all()
    return frame.loc[query_ids]


def journal(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def strategy_outputs(records, query_ids, intents):
    lookup = {intent: i for i, intent in enumerate(intents)}
    lookup[None] = INVALID
    eligible = [r for r in records if r["strategy"] in STRATEGIES]
    by_key = {(r["query_id"], r["strategy"]): r for r in eligible}
    assert len(by_key) == len(eligible) == len(query_ids) * 3
    assert set(by_key) == set(product(query_ids, STRATEGIES))
    for row in eligible:
        assert row["valid"] == (row["predicted_label"] is not None)
        assert "raw_output" in row and len(set(row["demonstration_ids"])) == 8
    return np.array([[lookup[by_key[q, s]["predicted_label"]] for s in STRATEGIES] for q in query_ids])


def likelihood_choices(split, ids):
    if split == "meta_training":
        path = P / "meta_training_dataset.csv"
        return [pd.read_csv(path).set_index("query_id", verify_integrity=True).loc[ids, "target_class"].to_numpy()]
    suffixes = ("logistic_regression", "tabpfn_v2")
    paths = [P / "predictions" / f"{m}_validation.csv" if split == "validation"
             else REF / "results" / f"{m}_test.csv" for m in suffixes]
    results = []
    for path in paths:
        frame = pd.read_csv(path).set_index("query_id", verify_integrity=True)
        assert set(frame.index) == set(ids)
        results.append(frame.loc[ids, "strategy_class"].to_numpy())
    return results


def correctness_alignment(features, correct, choices):
    bits = ["".join(map(str, row)) for row in correct.astype(int)]
    patterns = pd.Series(bits, index=features.index, name="pattern")
    n = len(correct)
    count = correct.sum(axis=1)
    informative = (count > 0) & (count < 3)
    selected = correct[np.arange(n), choices]
    table = features.assign(**dict(zip(COLUMNS, correct.T.astype(int))),
                            original_likelihood_meta_label=np.asarray(STRATEGIES)[choices])
    table.to_csv(HERE / "meta_training_correctness.csv")
    groups = []
    for pattern in map("".join, product("01", repeat=3)):
        mask = patterns.eq(pattern).to_numpy()
        groups.append({
            "pattern": pattern, "count": int(mask.sum()), "proportion": float(mask.mean()),
            "n_correct_strategies": pattern.count("1"),
            "likelihood_selected_correct_count": int(selected[mask].sum()),
            "likelihood_selected_correct_rate": float(selected[mask].mean()) if mask.any() else None,
        })
    pd.DataFrame(groups).to_csv(HERE / "correctness_patterns.csv", index=False)

    def subgroup(mask):
        return {"count": int(mask.sum()), "proportion": float(mask.mean()),
                "likelihood_correct": int(selected[mask].sum()),
                "likelihood_alignment": float(selected[mask].mean()) if mask.any() else None}

    reference = {s: float(correct[informative, i].mean()) for i, s in enumerate(STRATEGIES)} if informative.any() else {}
    if informative.any():
        reference["uniform_random_expected"] = float(count[informative].mean() / 3)
    alignment = {
        "n": n, "patterns": groups, "overall": subgroup(np.ones(n, dtype=bool)),
        "all_succeed": subgroup(count == 3), "all_fail": subgroup(count == 0),
        "informative": subgroup(informative), "exactly_one_correct": subgroup(count == 1),
        "two_correct": subgroup(count == 2), "any_correct": subgroup(count > 0),
        "likelihood_label_meta_training_accuracy": float(selected.mean()),
        "correctness_oracle_accuracy": float((count > 0).mean()),
        "informative_baselines": reference,
        "informative_likelihood_minus_reference": {
            key: float(selected[informative].mean()) - value for key, value in reference.items()
        },
        "likelihood_strategy_counts": {s: int((choices == i).sum()) for i, s in enumerate(STRATEGIES)},
    }
    write_json(HERE / "likelihood_correctness_alignment.json", alignment)
    return patterns, alignment


def choose(probabilities):
    assert probabilities.ndim == 2 and probabilities.shape[1] == 3
    assert np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
    order = np.asarray(TIE_ORDER)
    return order[np.argmax(probabilities[:, order], axis=1)]


def fit_predict(method, train_x, train_y, query_x, spec):
    scores = np.empty((len(query_x), len(STRATEGIES)))
    for i, strategy in enumerate(STRATEGIES):
        binary_y = train_y[:, i].astype(int)
        if method == "lr_ground_truth":
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=SEED))
        else:
            tab = spec["tabpfn"]
            checkpoint = {**tab["checkpoint"], "path": str(ROOT / tab["checkpoint"]["path"])}
            model = TabPFNV2Selector({"seed": SEED, "tabpfn": tab}, checkpoint).model
        model.fit(train_x, binary_y)
        assert np.array_equal(model.classes_, [0, 1])
        scores[:, i] = model.predict_proba(query_x)[:, 1]
        print(f"{method} {strategy}: context {len(train_x)}, predictions {len(query_x)}", flush=True)
    return scores


def probability_metrics(y, probability):
    bins = np.minimum((probability * 10).astype(int), 9)
    reliability = []
    for bin_index in range(10):
        present = bins == bin_index
        n = int(present.sum())
        reliability.append({
            "bin": bin_index, "bin_low": bin_index / 10, "bin_high": (bin_index + 1) / 10, "n": n,
            "mean_probability": float(probability[present].mean()) if n else np.nan,
            "observed_frequency": float(y[present].mean()) if n else np.nan,
        })
    ece = sum(r["n"] * abs(r["mean_probability"] - r["observed_frequency"]) for r in reliability if r["n"]) / len(y)
    return {
        "n": len(y), "prevalence": y.mean(), "mean_probability": probability.mean(),
        "roc_auc": roc_auc_score(y, probability) if len(np.unique(y)) == 2 else np.nan,
        "pr_auc_average_precision": average_precision_score(y, probability),
        "brier_score": brier_score_loss(y, probability), "log_loss": log_loss(y, probability, labels=[0, 1]),
        "ece_10_bins": ece,
    }, reliability


def prediction_table(split, method, ids, scores, folds=None):
    selection = choose(scores)
    table = pd.DataFrame({
        "split": split, "method": method, "query_id": ids,
        "chosen_strategy": np.asarray(STRATEGIES)[selection],
        **{f"p_correct_{s}": scores[:, i] for i, s in enumerate(STRATEGIES)},
    })
    if folds is not None:
        table["fold"] = folds
    return table


def oof_evaluation(x, y, ids, patterns, spec):
    stratum = patterns.copy()
    rare = stratum.map(stratum.value_counts()).lt(FOLDS)
    stratum.loc[rare] = "rare"
    if 0 < rare.sum() < FOLDS:
        stratum.loc[rare] = stratum.loc[~rare].mode().iloc[0]
    splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    folds = np.zeros(len(x), dtype=int)
    prevalence_reference = np.empty_like(y, dtype=float)
    metrics, reliability, predictions = [], [], []
    oof = {m: np.full(y.shape, np.nan) for m in NEW}
    for fold, (train, held_out) in enumerate(splitter.split(x, stratum), start=1):
        assert not np.intersect1d(train, held_out).size and (folds[held_out] == 0).all()
        folds[held_out] = fold
        prevalence_reference[held_out] = y[train].mean(axis=0)
        print(f"OOF fold {fold}/{FOLDS}", flush=True)
        for method, scores in oof.items():
            scores[held_out] = fit_predict(method, x[train], y[train], x[held_out], spec)
    assert (folds > 0).all()
    for method, scores in oof.items():
        predictions.append(prediction_table("meta_training_oof", method, ids, scores, folds))
        selection = choose(scores)
        adaptive = y[np.arange(len(y)), selection]
        n_correct = y.sum(axis=1)
        for name, mask in [("pooled", np.ones(len(y), dtype=bool)),
                           ("informative", (0 < n_correct) & (n_correct < 3)),
                           *((str(fold), folds == fold) for fold in range(1, FOLDS + 1))]:
            for index, strategy in enumerate(STRATEGIES):
                values, bins = probability_metrics(y[mask, index], scores[mask, index])
                reference = prevalence_reference[mask, index]
                metrics.append({
                    "method": method, "fold": name, "strategy": strategy, **values,
                    "prevalence_reference_brier": brier_score_loss(y[mask, index], reference),
                    "prevalence_reference_log_loss": log_loss(y[mask, index], reference, labels=[0, 1]),
                })
                if name == "pooled":
                    reliability.extend({"method": method, "strategy": strategy, **r} for r in bins)
            row = {"method": method, "fold": name, "strategy": "adaptive", "n": int(mask.sum()),
                   "accuracy": adaptive[mask].mean(), "correct_count": int(adaptive[mask].sum()),
                   "oracle_accuracy": y[mask].any(axis=1).mean()}
            for i, s in enumerate(STRATEGIES):
                row[f"fixed_{s}_accuracy"] = y[mask, i].mean()
                row[f"net_gain_vs_{s}"] = row["accuracy"] - row[f"fixed_{s}_accuracy"]
                row[f"selected_{s}"] = int((selection[mask] == i).sum())
            row.update(switching_counts(y[mask, 0], adaptive[mask], selection[mask] != 0))
            metrics.append(row)
    pd.DataFrame(metrics).to_csv(HERE / "oof_metrics.csv", index=False)
    return predictions, pd.DataFrame(reliability), pd.DataFrame(metrics)


def holm(pvalues):
    order = np.argsort(pvalues, kind="stable")
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(np.asarray(pvalues)[order] * np.arange(len(order), 0, -1)))
    return adjusted


def analyze(split, ids, gold, fixed_outputs, new_scores, best_fixed):
    n = len(ids)
    fixed_correct = fixed_outputs == gold[:, None]
    choices = {m: np.full(n, i) for i, m in enumerate(FIXED)}
    choices.update(zip(ORIGINAL, likelihood_choices(split, ids)))
    choices.update({m: choose(scores) for m, scores in new_scores.items()})
    choices[ORACLE] = oracle_choices(fixed_correct)
    prediction = {m: fixed_outputs[np.arange(n), c] for m, c in choices.items()}
    correct = {m: out == gold for m, out in prediction.items()}
    if split == "validation":
        best_fixed = max((FIXED[i] for i in TIE_ORDER), key=lambda m: correct[m].sum())
    rates = []
    for method, out in prediction.items():
        row = {"split": split, "method": method, "n": n, **numeric_metrics(gold, out)}
        row.update({f"selected_{s}": int((choices[method] == i).sum()) for i, s in enumerate(STRATEGIES)})
        row.update({f"selection_rate_{s}": row[f"selected_{s}"] / n for s in STRATEGIES})
        row.update({"best_fixed_from_validation": best_fixed, "oracle_accuracy": correct[ORACLE].mean(),
                    "oracle_gap": correct[ORACLE].mean() - row["accuracy"]})
        for name, reference in [("similar", FIXED[0]), ("best_fixed", best_fixed)]:
            sw = switching_counts(correct[reference], correct[method], choices[reference] != choices[method])
            for field, value in sw.items():
                stem = "adaptive_gain" if field == "gain_vs_similar" else field
                row[f"{stem}_vs_{name}"] = value
        rates.append(row)
    rates = pd.DataFrame(rates)
    rates.to_csv(HERE / f"{split}_metrics.csv", index=False)

    references = tuple(dict.fromkeys((FIXED[0], best_fixed)))
    contrasts = [(m, r) for m in (*ORIGINAL, *NEW) for r in references]
    contrasts.extend([(NEW[0], ORIGINAL[0]), (NEW[1], ORIGINAL[1]), (NEW[1], NEW[0]), (ORIGINAL[1], ORIGINAL[0])])
    acc_boot, f1_boot = paired_bootstrap(gold, np.column_stack(list(prediction.values())), RESAMPLES, SEED)
    method_index = {m: i for i, m in enumerate(prediction)}
    indexed = rates.set_index("method")
    pairs = []
    for method, reference in contrasts:
        wins = int((correct[method] & ~correct[reference]).sum())
        losses = int((~correct[method] & correct[reference]).sum())
        alpha, beta = method_index[method], method_index[reference]
        acc_ci = np.quantile(acc_boot[:, alpha] - acc_boot[:, beta], [0.025, 0.975])
        f1_ci = np.quantile(f1_boot[:, alpha] - f1_boot[:, beta], [0.025, 0.975])
        pairs.append({
            "split": split, "method": method, "reference": reference, "n": n,
            "reference_is_similar": reference == FIXED[0], "reference_is_validation_best_fixed": reference == best_fixed,
            "wins": wins, "losses": losses, "concordant": n - wins - losses,
            "accuracy_difference": (wins - losses) / n, "accuracy_ci_low": acc_ci[0], "accuracy_ci_high": acc_ci[1],
            "macro_f1_difference": indexed.at[method, "macro_f1"] - indexed.at[reference, "macro_f1"],
            "macro_f1_ci_low": f1_ci[0], "macro_f1_ci_high": f1_ci[1],
            "mcnemar_p": binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0,
        })
    pairs = pd.DataFrame(pairs)
    pairs["holm_p"] = holm(pairs.mcnemar_p.to_numpy())
    return best_fixed, rates, pairs


def main(device):
    from report import generate_report
    with FileLock(str(HERE / ".evaluation.lock"), timeout=0):
        spec = config(device)
        frozen = read_json(HERE / "cache/source_hashes.json")
        assert source_hashes() == frozen
        write_json(HERE / "experiment_config.json", spec)
        status = read_json(HERE / "cache/generation_status.json")
        assert status["complete"] and status["distinct_generations"] == 5982
        labels = read_json(SPLITS / "label_mapping.json")["id_to_label"]
        intents = [labels[str(i)] for i in range(77)]
        train = read_split("meta_training")
        train_x = feature_table(P / "meta_features_train.csv", train.index)
        raw = read_json(HERE / "cache/meta_predictions.json")
        assert len(raw) == status["rows"] == 6000
        fixed = strategy_outputs(raw, train.index, intents)
        train_y = fixed == train.label.to_numpy()[:, None]
        pattern, alignment = correctness_alignment(train_x, train_y, likelihood_choices("meta_training", train.index)[0])
        print("Meta-training alignment calculated. Starting five-fold evaluation.", flush=True)
        predictions, reliability, oof = oof_evaluation(train_x.to_numpy(), train_y, train.index, pattern, spec)

        # Predict both splits with models fitted on Meta-training only. The test
        # feature CSV carries IDs and the four features, with no gold columns.
        val_features = pd.read_csv(P / "meta_features_validation.csv", float_precision="round_trip").set_index("query_id", verify_integrity=True)
        test_features = pd.read_csv(REF / "results/test_features.csv", float_precision="round_trip").set_index("query_id", verify_integrity=True)
        for table, n in [(val_features, 1003), (test_features, 3080)]:
            assert len(table) == n and list(table) == FEATURES and np.isfinite(table.to_numpy()).all()
        query_x = pd.concat([val_features, test_features]).to_numpy()
        full = {m: fit_predict(m, train_x.to_numpy(), train_y, query_x, spec) for m in NEW}
        split_at = len(val_features)
        val_scores = {m: score[:split_at] for m, score in full.items()}
        test_scores = {m: score[split_at:] for m, score in full.items()}
        for split, feature, scores in [("validation", val_features, val_scores), ("test", test_features, test_scores)]:
            predictions.extend(prediction_table(split, m, feature.index, p) for m, p in scores.items())
        changes = pd.concat(predictions, ignore_index=True)
        assert len(changes) == 12166 and not changes.duplicated(["split", "method", "query_id"]).any()
        changes.to_csv(HERE / "selector_predictions.csv", index=False)
        frozen_predictions = sha256(HERE / "selector_predictions.csv")

        val = read_split("validation").loc[val_features.index]
        validation_records = journal(V / "predictions_gold_free.jsonl")
        vfixed = strategy_outputs(validation_records, val.index, intents)
        best, val_metrics, val_pairs = analyze("validation", val.index, val.label.to_numpy(), vfixed, val_scores, None)
        spec["best_fixed_selected_on_validation"] = best
        write_json(HERE / "experiment_config.json", spec)

        test = read_split("test").loc[test_features.index]
        test_records = []
        for name in ["similar_reused.jsonl", "new_predictions.jsonl"]:
            test_records.extend(journal(REF / "results" / name))
        tfixed = strategy_outputs(test_records, test.index, intents)
        _, test_metrics, test_pairs = analyze("test", test.index, test.label.to_numpy(), tfixed, test_scores, best)
        expected = [[881, 859, 872, 875, 881, 901], [2736, 2708, 2740, 2733, 2736, 2826]]
        for frame, counts in zip([val_metrics, test_metrics], expected):
            got = frame.set_index("method").loc[[*FIXED, *ORIGINAL, ORACLE], "correct_count"].tolist()
            assert got == counts
        pairs = pd.concat([val_pairs, test_pairs], ignore_index=True)
        pairs.to_csv(HERE / "paired_comparisons.csv", index=False)
        generate_report(HERE, alignment, reliability, oof, val_metrics, test_metrics, pairs, best)
        assert sha256(HERE / "selector_predictions.csv") == frozen_predictions
        assert source_hashes() == frozen
        write_json(HERE / "verification.json", {
            "complete": True, "historical_source_hashes_unchanged": len(frozen),
            "historical_accuracy_cells_verified": 12,
            "meta_training_rows": len(train), "meta_training_strategy_predictions": len(raw),
            "distinct_qwen_meta_training_generations": status["distinct_generations"],
            "validation_qwen_predictions_reused": int(vfixed.size), "test_qwen_predictions_reused": int(tfixed.size),
            "new_validation_or_test_qwen_generations": 0, "out_of_fold_rows_per_method": len(train),
            "selector_predictions_sha256_before_test_evaluation": frozen_predictions,
            "test_gold_used_for_fitting_calibration_thresholds_or_model_selection": False,
            "best_fixed_selected_on_validation": best, "bootstrap_resamples_per_split": RESAMPLES,
            "tabpfn_model_device": device, "tabpfn_foundation_weights_finetuned": False,
        })
        print("Stage 2 complete.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps"], default="mps")
    parser.add_argument("--snapshot", action="store_true", help="Record original input hashes before evaluation")
    args = parser.parse_args()
    if args.snapshot:
        path = HERE / "cache/source_hashes.json"
        hashes = source_hashes()
        if path.exists():
            assert read_json(path) == hashes
        else:
            write_json(path, hashes)
        print(f"Verified {len(hashes)} original input hashes.")
    else:
        main(args.device)
