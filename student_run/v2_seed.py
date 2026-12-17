"""Seed only the random generators, then execute the repository runner unchanged."""
import random,runpy,os,numpy as np,torch
s=int(os.environ['V2_SEED'])
random.seed(s)
np.random.seed(s)
torch.manual_seed(s)
runpy.run_path('scripts/run_course.py',run_name='__main__')
