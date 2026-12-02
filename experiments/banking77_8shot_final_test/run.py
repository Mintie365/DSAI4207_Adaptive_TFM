import sys,argparse
sys.dont_write_bytecode=True
from common import *
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','features','selectors','smoke','infer','seal','report']);p.add_argument('--limit',type=int);a=p.parse_args()
    if a.stage in ('prepare','features'):
        from prepare_features import prepare,features_and_reuse
        (prepare if a.stage=='prepare' else features_and_reuse)()
    elif a.stage=='selectors':
        from predict_selectors import predict
        predict()
    elif a.stage in ('smoke','infer'):
        from qwen_predictions import infer
        infer((a.limit or 8) if a.stage=='smoke' else a.limit,a.stage=='smoke')
    elif a.stage=='seal':
        from qwen_predictions import seal
        seal()
    else:
        from analysis import report
        report()
