"""Download pinned public resources; no training or inference."""
import sys, shutil, hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT,load_config,read_json,write_json
from src.phase2_data import load_phase2_config

def main():
 from huggingface_hub import snapshot_download,hf_hub_download
 cfg=load_phase2_config();cache=ROOT/'data/hub_cache'
 snapshot_download(cfg['model']['checkpoint'],revision=cfg['model']['revision'],cache_dir=cache,
                   allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
 encoder=load_config()['embedding']
 snapshot_download(encoder['model'],revision=encoder['revision'],cache_dir=cache,
                   allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
 cp=read_json(ROOT/'configs/tabpfn_checkpoint.json')
 source=hf_hub_download(cp['repository'],cp['filename'],revision=cp['revision'],cache_dir=cache)
 dest=ROOT/cp['path'];dest.parent.mkdir(parents=True,exist_ok=True)
 if not dest.exists():shutil.copyfile(source,dest)
 assert hashlib.sha256(dest.read_bytes()).hexdigest()==cp['sha256'],'TabPFN checkpoint identity mismatch'
 write_json(ROOT/'results/phase3/tabpfn_checkpoint.json',cp)
 print('Pinned Qwen, MiniLM and TabPFN-v2 resources are available. Banking77 is fetched by prepare.py.')
if __name__=='__main__':main()
