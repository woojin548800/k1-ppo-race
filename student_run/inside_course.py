"""Policy hook for the diagonal driver. Start once at the same waypoint as the driver."""
import os,sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from race_plus import make_policy as race
from inside_skill import NA,state,residual,Y
from runner import actor
import torch as T
import numpy as np

def make_policy(env,device,race_factory=race):
    base=race_factory(env,device)
    u=env.unwrapped
    r,b=u.scene['robot'].data,u.scene['ball'].data
    start=T.full((u.num_envs,),-1,device=device,dtype=T.long)
    angle=T.full((u.num_envs,),float(os.getenv('INSIDE_DEG','90')),device=device)
    model=os.getenv('INSIDE_MODEL')
    pi=None
    if model:
        example=T.zeros(u.num_envs,30,device=device)
        pi=actor(state(example,example,example,example[:,:2],angle,angle),device,NA).eval()
        pi.load_state_dict(T.load(root/'results'/model,map_location=device,weights_only=True)['actor_state_dict'])
        print('inside',model,angle[0].item(),flush=True)
    @T.no_grad()
    def policy(obs):
        action=base(obs)
        s=obs['actor']
        q=T.cat([r.root_link_pos_w-u.scene.env_origins,r.root_link_quat_w,r.joint_pos],1)
        mask=(start<0)&(q[:,0]<1.63)&(q[:,0]>1.35)&(q[:,1]>9.35)&(q[:,1]<9.81)
        start.masked_fill_(mask,base.k-1)
        age=(base.k-1-start)*.02
        ball=b.root_link_pos_w-u.scene.env_origins
        use=(start>=0)&(age<=2.45)&(ball[:,1]<Y+.025)&(ball[:,1]>q[:,1])&(q[:,1]>9.15)
        if use.any() or mask.any():
            v=T.cat([r.root_link_lin_vel_w,r.root_link_ang_vel_b,r.joint_vel],1)
            if pi is not None:
                a=pi(state(q,v,ball,s[:,9:11],age,angle))
                action=T.where(use[:,None],residual(action,a,q,ball,age,angle),action)
        return action
    return policy
