"""Independent checks of review-v2 evaluation CSV and statistical summaries."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from .review_v2 import STRESSES, EVAL_SEEDS

def validate(out:Path):
    p=out/'raw_evaluation.csv'
    if not p.exists():raise FileNotFoundError(p)
    r=pd.read_csv(p)
    assert r[['method','train_seed','stress','eval_seed']].duplicated().sum()==0,'duplicate evaluation rows'
    assert r.dcr.between(0,100).all()
    assert r.trr.between(0,100).all()
    assert r.jain.between(0,1.00001).all()
    assert set(r.stress).issubset({s.name for s in STRESSES})
    assert set(r.eval_seed).issubset(set(EVAL_SEEDS))
    assert r.groupby(['stress','eval_seed']).generated.nunique().max()==1, 'non-identical task streams'
    assert np.isfinite(r[['dcr','trr','jain','energy_proxy']]).all().all()
    print('PASS',len(r),'records,',r.method.nunique(),'methods,',r.stress.nunique(),'stresses')
    print(r.groupby(['method','stress']).agg(models=('train_seed','nunique'),records=('eval_seed','count')).to_string())
    return r

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output',default='results_review_v2');args=a.parse_args()
    validate(Path(args.output))
