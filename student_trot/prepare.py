"""Compile the course robot, with the official physics, on an empty flat plane."""
from pathlib import Path
import json
import mujoco as mj
from k1_course.env_cfg import make_course_env_cfg
from k1_course.course_cfg import CourseCfg
from k1_course.referee import RefereeCfg
from mjlab.scene import Scene

def flat():
    cfg=make_course_env_cfg()
    cfg.scene.entities.pop("ball")
    cfg.scene.terrain.terrain_type="plane"
    cfg.scene.terrain.terrain_generator=None
    cfg.scene.sensors=()
    cfg.events={}
    cfg.commands={}
    cfg.curriculum={}
    cfg.rewards={}
    cfg.observations={}
    cfg.terminations={}
    return cfg

if __name__=='__main__':
    cfg=flat()
    m=Scene(cfg.scene,device="cpu").compile()
    cfg.sim.mujoco.apply(m)
    Path("results").mkdir(exist_ok=True)
    assert (m.nq,m.nu)==(30,23)
    print("K1 mass (kg)",m.body_mass.sum(),"control dt",m.opt.timestep*cfg.decimation)
    mj.mj_saveModel(m,'results/flat.mjb')
    Path('results/config.json').write_text(json.dumps(dict(decimation=cfg.decimation,fall_height=CourseCfg().fall_height,tilt=RefereeCfg().fall_tilt_deg,scale=cfg.actions['joint_pos'].scale),indent=2))
