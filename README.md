# Adaptive Demonstration Selection for In-Context Intent Classification

This repository contains the experiment runners and selected saved outputs for Banking77, HWU64 and CLINC150. To inspect completed runs, start with the metric CSVs under `results/banking77/` or `results/clinc150/`, and the saved prediction and evaluation outputs under `results/hwu64/`. HWU64 includes both likelihood-based (LL) and ground-truth (GT) experiment results, together with configuration files and a smoke test.

## Project overview

For each query, MiniLM retrieves 32 demonstrations by cosine similarity between normalized 384-dimensional embeddings. Each strategy chooses eight from that same pool. **Similar** takes the closest eight. **Diverse** starts with the closest example and repeatedly maximizes the minimum cosine distance to those already chosen. **Balanced** uses maximal marginal relevance with λ = 0.5. Each prompt orders its examples by query similarity and uses the frozen Qwen2.5-1.5B-Instruct classifier.

Logistic regression (LR) and TabPFN-v2 use four features of the candidate pool. Their input order is maximum similarity, mean similarity, intent-label entropy in bits and the proportion belonging to the most frequent label. **Likelihood supervision (LL)** assigns one of three strategy labels using the highest mean teacher-forced log-likelihood of the gold intent tokens. **Ground-truth supervision (GT)** compares each strategy’s parsed greedy prediction with the gold intent. Each selector fits three binary correctness predictors and routes using their estimated probabilities. Held-out gold labels enter the evaluation after routing.

## Repository structure

| Path | Purpose |
| --- | --- |
| `configs/` | Banking77 data/retrieval, Qwen and selector settings in `phase1.yaml`, `phase2.yaml` and `phase3.yaml`; shared TabPFN checkpoint identity and SHA-256. |
| `src/` | Data preparation, embeddings, retrieval, selection, prompting, parsing, feature extraction, likelihood scoring, selector training and evaluation. |
| `scripts/`, `reference/` | Banking77 orchestration, shared resource downloader and expected Banking77 split fingerprints. |
| `experiments/banking77_8shot_final_test/` | Banking77 LL test runner, numeric evaluation and figures. |
| `experiments/clinc150_8shot/` | CLINC150 LL preparation, prompt plans, scoring, training, inference and analysis. `common.py` holds the dataset-specific protocol. |
| `experiments/*_8shot_ground_truth/` | Banking77 and CLINC150 GT generation, binary fitting, out-of-fold (OOF) evaluation, paired tests and figures. |
| `experiments/hwu64/` | Historical HWU64 LL pipeline and three-head GT extension. Uses its own `src/` package and `configs/hwu64.yaml`. |
| `experiments/hwu64_unified/` | Later joint LL/GT implementation with separate settings, split and prompt manifests, resumable generation and OOF training. |
| `results/<dataset>/` | Archived experiment outputs. `ll/` and `gt/` distinguish supervision methods. HWU64 includes prediction CSVs, evaluation summaries, diagnostics and configurations. |
| `tests/` | Shared offline tests with synthetic data, a label-vocabulary fixture and mocked inference. |

## Requirements and installation

Use Python 3.12. The recovered environment used 3.12.14. Banking77, CLINC150 and the later HWU64 runner require native Apple Silicon MPS for full Qwen and TabPFN execution. The historical HWU64 runner also selects CUDA when available. Its full TabPFN fit requires MPS or CUDA. CPU suffices for the offline tests, LR, and inspection of the saved tables.

Run these commands from the directory containing this README. The shell examples use Bash.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests
```

The requirements pin the direct dependencies using the recovered environment and the historical HWU64 requirements. ReportLab is used by the historical HWU64 PDF command. The experiment commands below use its numeric evaluation function directly. Fresh installation and end-to-end GPU execution were outside the packaging checks.

## Pretrained models

| Role | Hugging Face repository | Revision |
| --- | --- | --- |
| Frozen classifier and tokenizer | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Sentence encoder | `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| TabPFN classifier | `Prior-Labs/TabPFN-v2-clf` | `275f19d2add9c2c0de38f9ebaded3856599fa2e7` |

For a full run, obtain read access to these repositories and authenticate with Hugging Face locally if the Hub requires it. Run the downloader online before using the offline inference stages.

```bash
python scripts/download_resources.py
```

The downloader fills `data/hub_cache/` and verifies the TabPFN file named in `configs/tabpfn_checkpoint.json` before training. Keep the Hub snapshot layout, including its blob links, for the unified HWU64 integrity checks.

## Dataset preparation

| Dataset | Demonstration pool | Meta-training | Validation | Official test | Split handling |
| --- | ---: | ---: | ---: | ---: | --- |
| Banking77 | 7,000 | 2,000 | 1,003 | 3,080 | Partition the official training set and check the four saved split fingerprints. |
| HWU64 | 6,268 | 1,791 | 895 | 1,076 | Two stratified draws from official training rows, original numeric intent IDs and seed 42. |
| CLINC150 | 10,000 | 5,000 | 3,000 | 4,500 | Stratify official training rows. Keep the in-scope official validation and test splits. Exclude OOS groups. |

**Banking77.** The preparation stage downloads `PolyAI/banking77` at revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`. It writes official data to `data/raw/`, partitions to `data/splits/` and embeddings to `data/embeddings/`. The full LL command includes this stage. It can also run on its own.

```bash
python scripts/prepare.py all
```

**CLINC150.** Fetch the two upstream JSON files into the input directory. The LL runner checks the 150-label inventory and official split sizes. To use an existing download, set `CLINC150_RAW_DIR` to the directory containing both files.

```bash
mkdir -p data/raw/clinc150
rev=828f8093932c8fe6ca7936c3d2e52903b1c523de
for name in data_full.json domains.json; do
  curl -fL "https://raw.githubusercontent.com/clinc/oos-eval/$rev/data/$name" \
    -o "data/raw/clinc150/$name"
done
```

**HWU64.** The later runner reads the three official Parquet files. The historical runner reads Arrow IPC streams. The following preparation uses the same pinned files for both, verifies their saved digests and preserves row order and label IDs. For pre-existing Arrow files, point `HWU64_ARROW_DIR` to a directory containing `train.arrow`, `test.arrow` and `intents.arrow`.

```bash
python - <<'PY'
import hashlib
import json
import shutil
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

experiments = Path("experiments")
unified = experiments / "hwu64_unified"
manifest = json.loads((unified / "config/dataset_split_manifest.json").read_text())
parquet_dir = unified / "data/raw"
arrow_dir = experiments / "hwu64/data/raw"
for directory in (parquet_dir, arrow_dir):
    directory.mkdir(parents=True, exist_ok=True)
for name, checksum in manifest["raw_sha256"].items():
    folder = "intents" if name == "intents" else "data"
    source = hf_hub_download(manifest["dataset"], f"{folder}/{name}-00000-of-00001.parquet",
                             repo_type="dataset", revision=manifest["revision"], cache_dir="data/hub_cache")
    assert hashlib.sha256(Path(source).read_bytes()).hexdigest() == checksum
    shutil.copyfile(source, parquet_dir / f"{name}.parquet")
    table = pq.read_table(source)
    with pa.OSFile(str(arrow_dir / f"{name}.arrow"), "wb") as stream:
        with pa.ipc.new_stream(stream, table.schema) as writer:
            writer.write_table(table)
PY
```

## Running experiments

Complete the model and dataset preparation for your chosen dataset first. Each GT runner uses outputs of the corresponding LL workflow, including the original greedy validation and test predictions. Start in the repository root with the virtual environment active. The commands that generate predictions or train selectors can take substantial time.

**Banking77 LL**

```bash
bash scripts/run_8shot.sh from-scratch
```

The runner prepares data and features, generates validation predictions, scores the 2,000 meta-training rows, trains both selectors, seals test predictions and evaluates them. The original run reused 3,080 verified Similar predictions. The portable runner regenerates Similar under the same controls when its optional historical cache is absent.

**Banking77 GT**

```bash
bank_gt=experiments/banking77_8shot_ground_truth
PYTHONPATH=. python "$bank_gt/evaluate.py" --snapshot
PYTHONPATH=. python "$bank_gt/generate.py"
PYTHONPATH=. python "$bank_gt/evaluate.py" --device mps
```

**CLINC150 LL**

```bash
bash experiments/clinc150_8shot/run_experiment.sh
```

This runs `pipeline.py` through prepare, plans, score, LR/TabPFN training, validation, freeze and test. The wrapper interleaves the corresponding `analysis.py` stages and writes stage logs under the experiment directory. CLINC150 fits its own selectors.

**CLINC150 GT**

```bash
clinc_gt=experiments/clinc150_8shot_ground_truth
PYTHONPATH=. python "$clinc_gt/evaluate.py" --snapshot
PYTHONPATH=. python "$clinc_gt/generate.py"
PYTHONPATH=. python "$clinc_gt/evaluate.py"
PYTHONPATH=. python "$clinc_gt/report.py"
PYTHONPATH=. python "$clinc_gt/verify.py"
```

The report stage draws the GT figures and records their hashes for the verifier. It reads two archived Banking77 comparison tables shipped in this repository.

**HWU64 LL — historical pipeline**

```bash
(
  set -e
  cd experiments/hwu64
  for stage in prepare-data embed prepare-queries predict score-meta; do
    python run.py "$stage"
  done
  python -c 'from src.pipeline import evaluate_predictions; evaluate_predictions()'
)
```

**HWU64 GT — historical pipeline**

```bash
(cd experiments/hwu64 && python -m src.correctness_experiment)
```

The GT extension requires the completed historical LL validation and test choices. Both runners write locally under `experiments/hwu64/`.

**HWU64 — later joint LL/GT implementation**

```bash
hwu=experiments/hwu64_unified/code
python "$hwu/prepare.py"
python "$hwu/generate.py" smoke
python "$hwu/generate.py" full
python "$hwu/train.py"
```

Run preparation once in a fresh run directory. Generation resumes from its local SQLite ledger. Training writes OOF predictions and held-out routes under `selectors/`. The historical runner sets Qwen’s padding ID to EOS and uses balanced class weights for the GT LR heads. The later runner sets PAD to 151643 and EOS to 151645 and uses unweighted GT LR heads for the primary fit. It also fits a sensitivity variant. The two runs have distinct prompt identifiers and caches.

## Evaluation and figures

| Output | Implementation and archived location |
| --- | --- |
| Accuracy, macro-F1, invalid counts, retrospective oracle and switch counts | Banking77 LL uses `experiments/banking77_8shot_final_test/analysis.py`. CLINC150 LL uses `experiments/clinc150_8shot/analysis.py`. Each GT `evaluate.py` scores the chosen strategies alongside the fixed strategies. Start with `results/<dataset>/<ll or gt>/test_metrics.csv`. |
| OOF correctness probabilities | The Banking77 and CLINC150 GT evaluators fit three heads per selector within each training fold. `oof_metrics.csv` contains ROC-AUC, average precision, Brier score, log-loss and 10-bin ECE. `oof_calibration_bins.csv` holds the reliability bins. |
| Uncertainty and paired tests | LL analysis and GT evaluation compute paired query bootstrap intervals with 5,000 resamples and seed 42, exact McNemar tests and split-specific comparison families. The archived `paired_comparisons.csv` files give contrasts and adjusted p-values where applied. Banking77 LL validation has a separate `validation_statistical_comparisons.csv`. |
| HWU64 metrics | Saved LL and GT prediction tables, evaluation summaries, meta-training diagnostics and paired-comparison statistics are available under `results/hwu64/`. |
After the LL artifacts are present, these commands rebuild Banking77 test metrics and figures, then CLINC150 LL figures from its split metrics. The GT commands above include the figure stages. Historical HWU64 LL draws its figures inside `evaluate_predictions()`.

```bash
bash scripts/run_8shot.sh report
python experiments/clinc150_8shot/analysis.py finalize
```

## Reproducibility notes

Seed 42, Top-32 retrieval, eight demonstrations, MMR λ = 0.5, single-beam greedy decoding and 32 new tokens are recorded in the source/configurations. LL target ties within 1e-6 use Similar, Balanced, Diverse priority. The handlers preserve dataset-specific folds, comparison families and routing rules. The test sets had prior exposure, as recorded in the original protocols.

For a query-level check of the two training targets, join the archived LL `meta_training_dataset.csv` and GT `meta_training_correctness.csv` on `query_id`. The LL selector metadata beside the training table records the selected LR hyperparameters and TabPFN fit details.

The archived results and newly generated files have separate locations. Historical verification JSON describes the original runs and can refer to omitted journals or fitted states. A new run generates its own seals and checks. The saved HWU64 smoke diagnostic covers 20 meta-training queries and 60 strategy predictions. Additional LL and GT experiment outputs are archived under `results/hwu64/`. The saved files include held-out predictions and evaluation summaries， the repository provides the saved evaluation summaries and statistical comparison outputs where available.
