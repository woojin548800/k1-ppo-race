from pathlib import Path
import json, re
import numpy as np
import mujoco as mj
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
cfg=json.loads((OUT/'config.json').read_text())
m=mj.MjModel.from_binary_path(str(OUT/'flat.mjb'))
dt=m.opt.timestep*cfg['decimation']
height=cfg['fall_height']
coslim=np.cos(np.deg2rad(cfg['tilt']))
stand=m.key_qpos[-1].copy()
names=[m.joint(i).name.split('/')[-1] for i in range(1,24)]
scale=np.array([next(v for k,v in cfg['scale'].items() if re.fullmatch(k,n)) for n in names])
limits=m.jnt_range[1:].T
