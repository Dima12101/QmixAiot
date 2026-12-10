"""Second-round reviewer study: prespecified stress tests and paired ablations.

This is a synthetic simulator study. Never select a stress regime post hoc to
claim superiority. All methods use the same test streams and feasibility rules.

Examples:
  python -m qmix_aiot.review_v2 train --method structured_no_gru --start-seed 100 --count 20
  python -m qmix_aiot.review_v2 eval --methods structured_qmix,structured_no_gru,structured_no_fairness,structured_no_energy,structured_optional_reject
  python -m qmix_aiot.review_v2 stats
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

import numpy as np
from scipy import stats

from .environment import EnvironmentConfig, IoTEdgeEnvironment
from .experiments import evaluate_policy
from .learning import Learner, generate_episode


METHODS = (
    'structured_qmix', 'structured_optional_reject',
    'structured_no_gru', 'structured_no_fairness', 'structured_no_energy',
)
ABLATIONS = METHODS[1:]
DEFAULT_OUTPUT = Path('results_review_v2')
DEFAULT_REFERENCE = Path('results_improved2026')
TRAIN_EPISODES = 110
EVAL_SEEDS = tuple(range(6000, 6008))  # never used for training or prior selection
TRAIN_SEEDS = tuple(range(100, 120))

@dataclass(frozen=True)
class Stress:
    name: str
    arrival: float
    cpu_range: tuple[float, float] | None = None
    memory_range: tuple[float, float] | None = None
    deadline_factor: float = 1.0
    max_queue: int = 8

# Defined before evaluating the methods; not selected for favourable outcomes.
STRESSES = (
    Stress('baseline_024', .24),
    Stress('baseline_036', .36),
    Stress('hetero_strong_024', .24, cpu_range=(10., 75.), memory_range=(10., 80.)),
    Stress('deadlines_tight_024', .24, deadline_factor=.70),
    Stress('contention_024', .24, max_queue=2),
    Stress('combined_024', .24, cpu_range=(10., 75.), memory_range=(10., 80.), deadline_factor=.70, max_queue=2),
)


def config(stress: Stress, horizon: int = 120) -> EnvironmentConfig:
    return EnvironmentConfig(nodes=25, devices=50, horizon=horizon,
        arrival_per_device=stress.arrival, scenario='stable',
        cpu_range_override=stress.cpu_range,
        memory_range_override=stress.memory_range,
        deadline_factor=stress.deadline_factor, max_queue=stress.max_queue)


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(rows[0])
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    tmp.replace(path)


def read_csv(path: Path) -> list[dict]:
    if not path.exists(): return []
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def checkpoint_path(out: Path, ref: Path, method: str, seed: int) -> Path:
    new = out / 'models' / f'{method}_seed{seed}_ep110.pt'
    old = ref / f'model_{method}_seed{seed}_ep110.pt'
    return new if new.exists() else old


def train_one(out: Path, ref: Path, method: str, seed: int, episodes: int = TRAIN_EPISODES):
    if method not in METHODS: raise ValueError(method)
    model_path = out / 'models' / f'{method}_seed{seed}_ep{episodes}.pt'
    if model_path.exists():
        print('SKIP',method,seed,flush=True);return
    # For seed 100-104, reuse checkpoints from the exact published protocol.
    if episodes == 110 and (ref / f'model_{method}_seed{seed}_ep110.pt').exists():
        print('REFERENCE',method,seed,flush=True);return
    cfg = EnvironmentConfig(nodes=25, devices=50, horizon=90)
    learner = Learner(cfg, seed=seed, method=method)
    history = []
    for i in range(episodes):
        env = IoTEdgeEnvironment(cfg, seed=seed*100000+i)
        epsilon = max(.05, .85*(1-i/max(1.,episodes*.8)))
        ep,metrics = generate_episode(env,learner,epsilon)
        learner.replay.append(ep)
        losses=[learner.train_step() for _ in range(3)]
        history.append({'method':method,'seed':seed,'episode':i+1,
            'epsilon':epsilon,'reward':float(ep.rewards.sum()),
            'dcr':metrics['dcr'],'last_loss':next((x for x in reversed(losses) if x is not None),float('nan'))})
    model_path.parent.mkdir(parents=True, exist_ok=True)
    learner.save(str(model_path))
    write_csv(out / 'training' / f'{method}_seed{seed}.csv',history)
    print('TRAINED',method,seed,flush=True)


def evaluate(out: Path, ref: Path, methods: tuple[str,...], seeds: tuple[int,...],
             stress_names: tuple[str,...]|None=None, eval_seeds=EVAL_SEEDS):
    raw=out/'raw_evaluation.csv'
    rows=read_csv(raw)
    done={(r['method'],r['train_seed'],r['stress'],r['eval_seed']) for r in rows}
    for stress in STRESSES:
        if stress_names is not None and stress.name not in stress_names: continue
        cfg=config(stress)
        for method in methods:
            if method not in METHODS + ('greedy','round_robin'): raise ValueError(method)
            if method in ('greedy','round_robin'):
                learners=[(-1,None)]
            else:
                learners=[]
                for seed in seeds:
                    cp=checkpoint_path(out,ref,method,seed)
                    if not cp.exists():
                        print('MISSING',method,seed,flush=True)
                        continue
                    learner=Learner(cfg,seed=seed,method=method)
                    learner.load(str(cp))
                    learners.append((seed,learner))
            for seed,learner in learners:
                for eval_seed in eval_seeds:
                    key=(method,str(seed),stress.name,str(eval_seed))
                    if key in done: continue
                    m=evaluate_policy(method,cfg,eval_seed,learner)
                    rows.append({'method':method,'train_seed':seed,'stress':stress.name,
                        'eval_seed':eval_seed,'arrival':stress.arrival,
                        'dcr':m['dcr'],'trr':m['trr'],'mrt':m['mrt'],
                        'jain':m['jain'],'energy_proxy':m['energy_proxy'],
                        'generated':m['generated'],'unfinished':m['unfinished']})
                    done.add(key)
                write_csv(raw,rows)
                print('EVALUATED',stress.name,method,seed,'records',len(rows),flush=True)
    return rows


def ci_t(values):
    v=np.asarray(values,dtype=float)
    if len(v)<2:return (float('nan'),float('nan'))
    m=float(np.mean(v));h=float(stats.t.ppf(.975,len(v)-1)*np.std(v,ddof=1)/np.sqrt(len(v)))
    return m-h,m+h


def analyze(out: Path):
    rows=read_csv(out/'raw_evaluation.csv')
    # Model-level mean over held-out streams; no pseudoreplication of 8 streams.
    groups={}
    for r in rows:
        key=(r['method'],r['stress'],int(r['train_seed']))
        groups.setdefault(key,[]).append(r)
    unit=[]
    for (method,stress,seed),rs in sorted(groups.items()):
        record={'method':method,'stress':stress,'train_seed':seed,'n_streams':len(rs)}
        for metric in ('dcr','trr','mrt','jain','energy_proxy'):
            record[metric]=float(np.nanmean([float(x[metric]) for x in rs]))
        unit.append(record)
    write_csv(out/'model_level.csv',unit)
    paired=[]
    for stress in (s.name for s in STRESSES):
        for alternative in ABLATIONS:
            a={r['train_seed']:r['dcr'] for r in unit if r['method']=='structured_qmix' and r['stress']==stress and r['n_streams']==len(EVAL_SEEDS)}
            b={r['train_seed']:r['dcr'] for r in unit if r['method']==alternative and r['stress']==stress and r['n_streams']==len(EVAL_SEEDS)}
            common=sorted(set(a)&set(b))
            if len(common)<2:continue
            diffs=np.array([a[s]-b[s] for s in common])
            # Paired t-test; Shapiro only diagnostic, no guarantee at small n.
            p=float(stats.ttest_rel([a[s] for s in common],[b[s] for s in common]).pvalue)
            # Exact sign-flip permutation test for n<=16; deterministic Monte Carlo otherwise.
            perm=stats.permutation_test((np.array([a[s] for s in common]),
                np.array([b[s] for s in common])),
                statistic=lambda x,y: np.mean(x-y),
                permutation_type='samples',alternative='two-sided',
                n_resamples=100000,random_state=2026)
            p_permutation=float(perm.pvalue)
            low,high=ci_t(diffs)
            paired.append({'stress':stress,'contrast':f'structured_qmix minus {alternative}',
                'n_pairs':len(common),'mean_difference_pp':float(diffs.mean()),
                'sd_difference_pp':float(diffs.std(ddof=1)),
                'ci95_lower':low,'ci95_upper':high,'paired_t_p':p,
                'signflip_p':p_permutation})
    # Holm family-wise correction over 4 ablations per stress.
    for stress in (s.name for s in STRESSES):
        matches=[r for r in paired if r['stress']==stress]
        if not matches:continue
        idx=sorted(range(len(matches)),key=lambda i:matches[i]['signflip_p'])
        running=0.
        for rank,i in enumerate(idx):
            running=max(running,min(1.,(len(matches)-rank)*matches[i]['signflip_p']))
            matches[i]['holm_p']=running
    write_csv(out/'paired_statistics.csv',paired)
    summary=[]
    for stress in (s.name for s in STRESSES):
        for method in METHODS+('greedy','round_robin'):
            subset=[r for r in unit if r['stress']==stress and r['method']==method and r['n_streams']==len(EVAL_SEEDS)]
            if not subset:continue
            v=np.array([r['dcr'] for r in subset]); lo,hi=ci_t(v)
            summary.append({'stress':stress,'method':method,'n_units':len(v),
                'dcr_mean':float(v.mean()),'dcr_sd':float(v.std(ddof=1)) if len(v)>1 else float('nan'),
                'ci95_low':lo,'ci95_high':hi})
    write_csv(out/'summary.csv',summary)
    # Differences relative to the same Round Robin evaluation streams.
    # A model's mean over streams is one independent training unit.
    benchmark=[]
    for stress in (s.name for s in STRESSES):
        baseline=[r for r in rows if r['method']=='round_robin' and r['stress']==stress]
        if len(baseline)!=len(EVAL_SEEDS):continue
        rr={int(r['eval_seed']):float(r['dcr']) for r in baseline}
        for method in METHODS:
            pairs=[]
            for seed in TRAIN_SEEDS:
                sample=[r for r in rows if r['method']==method and r['stress']==stress and int(r['train_seed'])==seed]
                m={int(r['eval_seed']):float(r['dcr']) for r in sample}
                if set(m)==set(rr):
                    pairs.append(float(np.mean([m[e]-rr[e] for e in sorted(rr)])))
            if len(pairs)<2:continue
            low,high=ci_t(pairs)
            benchmark.append({'stress':stress,'method':method,'baseline':'round_robin',
                'n_independent_models':len(pairs),'mean_difference_pp':float(np.mean(pairs)),
                'sd_difference_pp':float(np.std(pairs,ddof=1)),
                'ci95_lower':low,'ci95_upper':high})
    write_csv(out/'benchmark_comparisons.csv',benchmark)
    meta={'protocol':'v2 fixed stress suite and component ablations',
        'planned_train_seeds':list(TRAIN_SEEDS),
        'completed_train_seeds':{method:sorted(set(int(r['train_seed']) for r in unit if r['method']==method and r['n_streams']==len(EVAL_SEEDS))) for method in METHODS},
        'eval_seeds':list(EVAL_SEEDS),
        'stresses':[asdict(s) for s in STRESSES],
        'metrics':['dcr','trr','mrt','jain','energy_proxy'],
        'methods':list(METHODS),
        'statistical_unit':'independently trained model, averaged over 8 fixed held-out streams',
        'paired_t_ci':'95% t-interval across paired training seeds, conditional on 8 test streams',
        'multiple_testing':'Holm across 4 sign-flip tests within each stress',
        'limitations':['Synthetic simulator; not a calibrated real deployment',
            'Fixed held-out streams; confidence intervals do not account for population-level stream uncertainty',
            'Hyperparameters not tuned separately per stress regime',
            'Energy proxy is not measured electrical energy',
            'Feasibility mask contains public information about node availability']}
    (out/'protocol.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    return summary,paired


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['train','eval','stats'])
    p.add_argument('--output',default=str(DEFAULT_OUTPUT))
    p.add_argument('--reference',default=str(DEFAULT_REFERENCE))
    p.add_argument('--method',default='structured_no_gru')
    p.add_argument('--methods',default=','.join(METHODS+('greedy','round_robin')))
    p.add_argument('--start-seed',type=int,default=100)
    p.add_argument('--count',type=int,default=20)
    p.add_argument('--stresses',default='')
    args=p.parse_args()
    out=Path(args.output);ref=Path(args.reference)
    if args.command=='train':
        for seed in range(args.start_seed,args.start_seed+args.count):train_one(out,ref,args.method,seed)
    elif args.command=='eval':
        evaluate(out,ref,tuple(args.methods.split(',')),tuple(range(args.start_seed,args.start_seed+args.count)),
            tuple(args.stresses.split(',')) if args.stresses else None)
    else:
        summary,paired=analyze(out)
        print('summary groups',len(summary),'paired contrasts',len(paired))

if __name__=='__main__':main()
