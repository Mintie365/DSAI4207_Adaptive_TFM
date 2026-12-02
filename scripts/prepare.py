"""Original data/embedding functions; omit obsolete demonstration-only CLI."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.utils import load_config,ROOT,read_json
from src.prepare_data import prepare_data,load_prepared
from src.embeddings import generate_embeddings,load_embeddings

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['data','embed','all']);a=p.parse_args();c=load_config()
 if a.stage in ('data','all'):
  if (Path(c['paths']['splits'])/'split_manifest.json').exists():frames,manifest=load_prepared(c)
  else:frames,manifest=prepare_data(c)
 else:frames,manifest=load_prepared(c)
 expected=read_json(ROOT/'reference/original_split_fingerprints.json')
 assert {k:v['fingerprint'] for k,v in manifest['splits'].items()}==expected,'Original sample split changed'
 if a.stage in ('embed','all'):
  if (Path(c['paths']['embeddings'])/'index.json').exists():load_embeddings(c,frames,manifest)
  else:generate_embeddings(c,frames,manifest)
if __name__=='__main__':main()
