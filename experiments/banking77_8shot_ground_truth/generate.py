"""Resume original-control greedy generations for the 2,000 Meta-training queries."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from filelock import FileLock

from src.experiment_cache import PredictionCache
from src.label_parsing import parse_intent
from src.llm_inference import QwenInference
from src.meta_features import STRATEGIES, inputs
from src.prompting import build_prompt
from src.retrieval import SemanticRetriever
from src.selection import select_demonstrations
from src.utils import ROOT, fingerprint, write_json

HERE = Path(__file__).resolve().parent
REFERENCE = ROOT / "experiments/banking77_8shot_final_test"
PHASE3 = ROOT / "results/phase3"


def run(limit=None):
    config, phase1, frames, arrays, labels, manifest, _ = inputs()
    protocol = json.loads((REFERENCE / "frozen_protocol.json").read_text())
    config = json.loads((REFERENCE / "qwen_config.json").read_text())
    reference = protocol["qwen_reference"]
    reference_hash = fingerprint(reference)
    score_rows = [json.loads(line) for line in (PHASE3 / "meta_label_scores.jsonl").read_text().splitlines()]
    hashes = {(row["query_id"], row["strategy"]): row["prompt_hash"] for row in score_rows}
    queries = frames["meta_training"]
    assert len(hashes) == len(score_rows) == 6000
    retriever = SemanticRetriever(
        frames["demonstration_pool"], arrays["demonstration_pool"],
        phase1["retrieval"]["exclude_identical_text"],
    )
    engine = None
    rows = []
    new = 0
    with FileLock(str(HERE / ".generation.lock"), timeout=0):
        cache = PredictionCache(HERE / "cache" / "greedy")
        for index, row in enumerate(queries.itertuples()):
            embedding = arrays["meta_training"][index]
            neighbors = retriever.retrieve(embedding, 32, query_id=row.example_id, query_text=row.text)
            groups = defaultdict(list)
            for strategy in STRATEGIES:
                demos = select_demonstrations(embedding, neighbors, strategy, 8, 42, mmr_lambda=.5)["demonstrations"]
                prompt = build_prompt(row.text, demos, labels, k=8)
                assert prompt.prompt_hash == hashes[row.example_id, strategy]
                groups[prompt.prompt_hash].append((strategy, prompt))

            for prompt_hash, group in groups.items():
                prompt = group[0][1]
                assert all(other.messages == prompt.messages for _, other in group)
                identity = {
                    "dataset_manifest": manifest["fingerprint"],
                    "query_id": row.example_id,
                    "prompt_hash": prompt_hash,
                    "model": reference,
                }
                prediction = cache.get(identity)
                if prediction is None:
                    if limit is not None and new >= limit:
                        print(f"Smoke complete. Cached {new} new generations.", flush=True)
                        return
                    if engine is None:
                        engine = QwenInference(config, str(ROOT / phase1["paths"]["hub_cache"]))
                        if engine.identity != reference:
                            differences = [key for key in reference if reference[key] != engine.identity.get(key)]
                            raise RuntimeError(f"Qwen inference differs from the historical protocol: {differences}")
                    prediction = engine.predict_prepared(prompt, labels)
                    cache.put(identity, prediction)
                    new += 1
                assert prediction["prompt_hash"] == prompt_hash
                assert prediction["inference_identity_hash"] == reference_hash
                assert all(prediction[key] == value for key, value in parse_intent(prediction["raw_output"], labels).items())
                for strategy, strategy_prompt in group:
                    rows.append({
                        "query_id": row.example_id,
                        "strategy": strategy,
                        "candidate_ids": [d.example_id for d in neighbors],
                        "demonstration_ids": strategy_prompt.demonstration_ids,
                        "cache_key": fingerprint(identity),
                        **prediction,
                    })
            if (index + 1) % 100 == 0:
                print(f"{index + 1}/2000 queries, {new} new generations in this run", flush=True)
        assert len(rows) == 6000 and len({r["cache_key"] for r in rows}) == 5982
        write_json(HERE / "cache" / "meta_predictions.json", rows)
        write_json(HERE / "cache" / "generation_status.json", {
            "complete": True, "rows": len(rows), "distinct_generations": 5982,
            "new_this_run": new, "reused_this_run": 5982 - new,
            "inference_identity_hash": reference_hash,
        })
        print(f"Complete. {new} new generations, {len(rows)} query-strategy records.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Stop after this many new generations")
    run(parser.parse_args().limit)
