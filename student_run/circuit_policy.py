"""Official-course adapter. Use the official ONNX walking model only around the ball."""
from pathlib import Path
import os,sys
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root),str(root.parent/'student_trot')]
from circuit import *
from model import scale
from k1_course import OnnxPolicy

def make_policy(env,device,upgrade=None):
    u=env.unwrapped
    n=u.num_envs
    r=u.scene['robot'].data
    ball=u.scene['ball'].data
    net=Circuit(n,int(os.getenv('TURN','640')),int(os.getenv('BANK','80')))
    net.zigcap=float(os.getenv('ZIG','.67'))
    net.turncap=float(os.getenv('CORNER','1.03'))
    net.bankcap=float(os.getenv('BANKCAP','2.25'))
    net.turnat=float(os.getenv('TURNAT','7.66'))
    net.banklift=float(os.getenv('LIFT','.45'))
    if upgrade:upgrade.configure(net)
    walk=OnnxPolicy(root.parent/'policies/k1_stairs_reference.onnx',device)
    active=np.ones(n,bool)
    soccer=np.zeros(n,bool)
    blend=np.zeros(n)
    pause=np.zeros(n)
    waiting=np.zeros(n)
    lastxy=np.zeros((n,2))
    def policy(obs):
        s=T.cat([r.root_link_pos_w-u.scene.env_origins,r.root_link_quat_w,r.joint_pos,
            r.root_link_lin_vel_w,r.root_link_ang_vel_b,r.joint_vel,
            ball.root_link_pos_w-u.scene.env_origins,ball.root_link_quat_w,obs['actor'][:,6:9]],1).cpu().numpy()
        q=s[:,:30]
        v=s[:,30:59]
        x,y,z=q[:,:3].T
        bx,by=s[:,59:61].T
        if policy.k:
            active[:] &= (np.linalg.norm(q[:,:2]-lastxy,axis=1)<.45)
        lastxy[:]=q[:,:2]
        enter=(x<2.74)&(y>9.2)&~net.returning&active
        soccer[enter]=True
        scored=(abs(bx-c.goal_centre_x)<c.goal_width/2)&(by>c.top_y1+c.ball_radius)
        pause[scored&soccer]=np.maximum(1,pause[scored&soccer])
        pause[pause>0]+=1
        # Brake in the goal area before asking for a near-reversal.
        brake=soccer&((pause>0)|((by>c.top_y1-.15)&(y>10.56)))
        # Allow a rolling ball two seconds to cross the line. Do not wait forever at the post.
        waiting[:]=np.where(brake,waiting+1,0)
        # A missed shot must not leave the precision controller active down the home straight.
        outside=(y<9.15)|(x<.6)|(x>3.05)
        leave=((pause>=23)|((outside|(waiting>=100))&(pause==0)))&soccer&active
        if upgrade:
            leave,brake=upgrade.align(q,v,pause,soccer,leave,brake)
        net.returning[leave]=True
        net.reset(leave)
        net.prev[leave]=obs['actor'][:,-23:].cpu().numpy()[leave]*scale
        soccer[leave]=False
        blend[:]=np.clip(blend+np.where(soccer,1/8,-1/6),0.,1.)
        blend[blend<1e-7]=0.
        live=active.copy()
        run=(net.step(q,v)-stand[7:])/scale
        if (blend>0).any():
            obs_fine={'actor':obs['actor'].clone()}
            obs_fine['actor'][T.as_tensor(brake,device=device),6:9]=0.
            if upgrade:upgrade.commands(obs_fine)
            fine=walk(obs_fine).cpu().numpy()
            run+=blend[:,None]*(fine-run)
        run[~live]=0
        active[:] &= (y>c.bonus_finish_y)&(z>.45)&(1-2*(q[:,4:6]**2).sum(1)>.342)
        policy.k+=1
        return T.as_tensor(run,device=device,dtype=T.float32)
    policy.k=0
    return policy
