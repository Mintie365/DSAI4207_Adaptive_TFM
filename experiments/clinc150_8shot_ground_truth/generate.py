"""Generate and cache CLINC150 Meta-training outputs under the frozen 8-shot protocol."""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

from filelock import FileLock

from src.experiment_cache import PredictionCache
from src.label_parsing import parse_intent
from src.llm_inference import QwenInference
from src.meta_features import STRATEGIES
from src.utils import ROOT, fingerprint, read_json, write_json

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "clinc150_8shot"
sys.path.insert(0, str(ORIGINAL))

from common import build_prompt, qwen_config, sha

sys.path.pop(0)


def lines(path):
    import json
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def run(limit=None):
    data = ORIGINAL / "data"
    results = ORIGINAL / "results"
    protocol = read_json(results / "frozen_protocol.json")
    config = protocol["config"]
    assert config["sizes"] == {"demonstration_pool": 10000, "meta_training": 5000, "validation": 3000, "test": 4500}
    assert config["k"] == 8 and config["top_n"] == 32 and config["mmr_lambda"] == .5
    assert config["in_scope_only"] and config["prompt_version"] == "clinc150-icl-v1"
    manifest = read_json(data / "manifest.json")
    assert sha(data / "manifest.json") == protocol["files"]["data/manifest.json"]
    assert sha(results / "plan_manifest.json") == protocol["files"]["results/plan_manifest.json"]
    names = read_json(data / "label_mapping.json")["id_to_label"]
    reference = read_json(results / "score_inference_identity.json")
    assert reference == read_json(results / "validation_inference_identity.json") == read_json(results / "test_inference_identity.json")
    engine_reference = {k: v for k, v in reference.items() if k != "clinc_prompt_version"}
    reference_hash = fingerprint(engine_reference)
    plan_path = ORIGINAL / "cache/meta_training_plans.jsonl"
    assert sha(plan_path) == read_json(results / "plan_manifest.json")["meta_training"]["sha256"]
    plans = lines(plan_path)
    scores = lines(results / "meta_label_scores.jsonl")
    by_key = {(r["query_id"], r["strategy"]): r for r in scores}
    assert len(plans) == len({p["query_id"] for p in plans}) == 5000
    assert len(scores) == len(by_key) == 15000
    historical_hashes = Counter(r["prompt_hash"] for r in scores)
    assert len(historical_hashes) == 14931 and Counter(historical_hashes.values()) == {1: 14862, 2: 69}
    historical_greedy_hashes = {
        row["prompt_hash"]
        for split in ("validation", "test")
        for row in lines(results / f"{split}_fixed_predictions.jsonl")
    }
    assert historical_hashes.keys().isdisjoint(historical_greedy_hashes)
    assert all(sha(ROOT / name) == template_hash for name, template_hash in protocol["source_hashes"].items())
    prediction_path = HERE / "cache/meta_predictions.json"
    state_path = HERE / "cache/generation_status.json"
    rows = []
    engine = None
    new = 0
    reused = 0
    with FileLock(str(HERE / ".generation.lock"), timeout=0):
        cache = PredictionCache(HERE / "cache/greedy")
        for index, plan in enumerate(plans, start=1):
            q = plan["query_id"]
            assert len(set(plan["candidate_ids"])) == 32
            groups = defaultdict(list)
            for s in STRATEGIES:
                prompt = build_prompt(plan["text"], plan["demonstrations"][s], names)
                original = by_key[q, s]
                assert prompt.prompt_hash == plan["prompt_hashes"][s] == original["prompt_hash"]
                assert prompt.demonstration_ids == original["demo_ids"]
                assert set(prompt.demonstration_ids) <= set(plan["candidate_ids"])
                groups[prompt.prompt_hash].append((s, prompt, original))
            for prompt_hash, members in groups.items():
                prompt = members[0][1]
                assert all(other.messages == prompt.messages for _, other, _ in members)
                identity = {
                    "dataset_manifest": manifest["fingerprint"],
                    "query_id": q,
                    "prompt_hash": prompt_hash,
                    "operation": "greedy",
                    "inference": reference,
                }
                payload = cache.get(identity)
                if payload is None:
                    if limit is not None and new >= limit:
                        print(f"Smoke complete. Cached {new} generations.", flush=True)
                        return
                    if engine is None:
                        engine = QwenInference(qwen_config(), str(ROOT / "data/hub_cache"))
                        differences = [k for k in engine_reference if engine.identity.get(k) != engine_reference[k]]
                        if engine.identity != engine_reference:
                            raise RuntimeError(f"Original inference identity mismatch: {differences}")
                    payload = engine.predict_prepared(prompt, names)
                    cache.put(identity, payload)
                    new += 1
                else:
                    reused += 1
                assert payload["prompt_hash"] == prompt_hash
                assert payload["inference_identity_hash"] == reference_hash
                assert all(payload[k] == v for k, v in parse_intent(payload["raw_output"], names).items())
                assert 0 <= payload["generated_tokens"] <= 32
                for s, ordered, original in members:
                    assert payload["prompt_tokens"] == original["prompt_tokens"] == plan["prompt_tokens"][s]
                    rows.append({
                        "query_id": q, "strategy": s, "demo_ids": ordered.demonstration_ids,
                        "candidate_ids": plan["candidate_ids"],
                        "cache_key": fingerprint(identity), "actual_device": reference["device"],
                        **payload,
                    })
            if index % 100 == 0:
                print(f"{index}/5000 queries, {new} new and {reused} resumed generations.", flush=True)
        assert len(rows) == len({(row["query_id"], row["strategy"]) for row in rows}) == 15000
        assert len({row["cache_key"] for row in rows}) == 14931 == new + reused
        write_json(prediction_path, rows)
        write_json(state_path, {
            "complete": True, "rows": len(rows), "queries": 5000,
            "distinct_generations": new + reused, "new_this_run": new, "reused_this_run": reused,
            "duplicate_strategy_rows": len(rows) - new - reused,
            "inference_identity_hash": reference_hash, "manifest_fingerprint": manifest["fingerprint"],
            "original_likelihood_sha256": sha(results / "meta_label_scores.jsonl"),
            "predictions_sha256": sha(prediction_path),
        })
        print(f"Complete. {len(rows)} logical records, {new} new and {reused} resumed generations.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Stop after this many new generations")
    run(parser.parse_args().limit)
