"""Diagnostic: distinguish assignment conflicts from deadline and queue losses."""
from pathlib import Path
from .environment import IoTEdgeEnvironment,heuristic_actions
from .learning import Learner
from .review_v2 import STRESSES, config, checkpoint_path, write_csv, EVAL_SEEDS


def run(out='results_review_v2',ref='results_improved2026'):
    out=Path(out);ref=Path(ref);rows=[]
    for stress in STRESSES:
        if stress.name not in ('baseline_024','contention_024'):continue
        cfg=config(stress)
        for method in ('structured_qmix','round_robin'):
            for seed in (tuple(s for s in range(100,110) if checkpoint_path(out,ref,method,s).exists()) if method=='structured_qmix' else (-1,)):
                learner=None
                if seed>=0:
                    learner=Learner(cfg,seed=seed,method=method)
                    learner.load(str(checkpoint_path(out,ref,method,seed)))
                for eval_seed in EVAL_SEEDS:
                    env=IoTEdgeEnvironment(cfg,seed=eval_seed)
                    obs=env.observations()
                    if learner:learner.reset_hidden()
                    while True:
                        if learner:
                            action=learner.choose(obs,learner.action_mask(env),epsilon=0.)
                        else:action=heuristic_actions(env,method,env.t)
                        obs,_,done,_=env.step(action)
                        if done:break
                    rows.append({'stress':stress.name,'method':method,'train_seed':seed,'eval_seed':eval_seed,
                        'generated':env.generated,'dcr':env.metrics()['dcr'],
                        'assignment_conflict_rejections':env.reasons.get('infeasible_assignment',0),
                        'deadline_expirations':env.reasons.get('deadline_expired',0),
                        'chosen_rejections':env.reasons.get('chosen_reject',0),
                        'ingress_overflows':env.reasons.get('ingress_overflow',0)})
    write_csv(out/'conflict_diagnostics.csv',rows)
    print('conflict diagnostics:',len(rows))

if __name__=='__main__':run()
