from pathlib import Path
import hashlib
import json
import os
import time

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(BASE / "logs/mpl"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
S = ("similar", "diverse", "balanced")
F = ("max_similarity", "mean_similarity", "entropy_bits", "top_label_vote")
SPLITS = ("meta_training", "validation", "test")
DS = "0dd289ccdeb185ec065d1ebcf5de1c443cd1620f"
HUB = ROOT / "data/hub_cache"
MODELS = {
    "encoder": ("sentence-transformers/all-MiniLM-L6-v2","1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "qwen": ("Qwen/Qwen2.5-1.5B-Instruct","989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "tabpfn": ("Prior-Labs/TabPFN-v2-clf","275f19d2add9c2c0de38f9ebaded3856599fa2e7"),
}
def snapshot(key):
    repo, rev = MODELS[key]
    return HUB / ('models--' + repo.replace('/', '--')) / 'snapshots' / rev

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()

def save(path, obj):
    path = BASE / path
    tmp = path.with_suffix('.writing')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)

def read(path):
    return json.loads((BASE/path).read_text())

def log(message):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S %z')} {message}"
    print(line, flush=True)
    with (BASE/'logs/execution.log').open('a') as f:
        print(line,file=f)

CKPT = snapshot("tabpfn")/"tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"
CKHASH = "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49"
GEN = dict(max_new_tokens=32, num_beams=1, do_sample=False, use_cache=True, eos_token_id=151645,pad_token_id=151643)
