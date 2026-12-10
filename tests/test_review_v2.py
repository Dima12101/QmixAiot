import numpy as np
from qmix_aiot.environment import EnvironmentConfig, IoTEdgeEnvironment
from qmix_aiot.learning import Learner, generate_episode
from qmix_aiot.review_v2 import STRESSES, config, ci_t

def test_stress_configs_preserve_baseline_and_vary_only_declared_factors():
    baseline=config(STRESSES[0]);original=EnvironmentConfig(nodes=25,devices=50,horizon=120,arrival_per_device=.24)
    assert baseline==original
    assert config(STRESSES[2]).cpu_range_override==(10.,75.)
    assert config(STRESSES[3]).deadline_factor==.70
    assert config(STRESSES[4]).max_queue==2

def test_stricter_deadline_same_arrivals_but_different_deadlines():
    a=IoTEdgeEnvironment(config(STRESSES[0]),seed=6000)
    b=IoTEdgeEnvironment(config(STRESSES[3]),seed=6000)
    assert a.generated==b.generated
    assert np.array_equal(a.cpu,b.cpu)
    assert len(a.tasks)==len(b.tasks)
    assert all(a.tasks[i].deadline>=b.tasks[i].deadline for i in a.tasks)

def test_new_structured_ablations_train_and_preserve_valid_actions():
    cfg=EnvironmentConfig(nodes=4,devices=8,horizon=8)
    for method in ('structured_no_gru','structured_no_fairness','structured_no_energy'):
        l=Learner(cfg,seed=42,method=method)
        assert l.work_conserving
        env=IoTEdgeEnvironment(cfg,seed=7)
        mask=l.action_mask(env)
        assert np.array_equal(mask[:,0],~mask[:,1:].any(axis=1))
        for seed in range(3):
            ep,_=generate_episode(IoTEdgeEnvironment(cfg,seed=seed),l,.2)
            l.replay.append(ep)
        assert np.isfinite(l.train_step())

def test_ci_constant_differences():
    assert ci_t([1.,1.,1.])==(1.,1.)


def test_resource_stress_preserves_task_arrival_streams():
    a=IoTEdgeEnvironment(config(STRESSES[0]),seed=6000)
    b=IoTEdgeEnvironment(config(STRESSES[2]),seed=6000)
    assert a.generated==b.generated
    assert a.tasks.keys()==b.tasks.keys()
    for i in a.tasks:
        x,y=a.tasks[i],b.tasks[i]
        assert (x.work,x.memory,x.deadline,x.origin)==(y.work,y.memory,y.deadline,y.origin)
    assert np.array_equal(a.link_latency,b.link_latency)
