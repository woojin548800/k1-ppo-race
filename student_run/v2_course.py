import sys,os,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from end_course import Finish,base,inside,T,np,restore
class Candidate(Finish):
    def configure(self,net):
        super().configure(net)
        self.guard=float(os.getenv('V2_GUARD','.68'))
        self.protect=int(os.getenv('V2_SUPPORT','0'))
        self.steps=int(os.getenv('V2_STEP','0'))
        self.align_safe=int(os.getenv('V2_ALIGN','0'))
        self.standby=np.zeros(net.n,bool)
        self.support=copy.deepcopy(net.actors['sprint'])
        restore(self.support,'v2_support',self.protect,float(os.getenv('V2_WEIGHT','1')))
        restore(self.jump,os.getenv('V2_JUMP_FOLDER','v2_air'),int(os.getenv('V2_AIR','0')))
        self.stair=copy.deepcopy(net.actors['terrain'])
        restore(self.stair,'v2_step',self.steps,float(os.getenv('V2_STAIR_MIX','.5')))
    def align(self,q,v,pause,soccer,leave,brake):
        leave,brake=super().align(q,v,pause,soccer,leave,brake)
        if self.align_safe:
            # Only slow the pivot after a goal. Do not affect ball approach.
            unstable=(q[:,2]<.66)|(v[:,2]<-.55)|(np.linalg.norm(v[:,:2],axis=1)>.55)
            self.spin&=~(unstable&(pause<55))
            leave&=~((pause>0)&(pause<145)&(unstable|(np.abs(v[:,5])>.52)))
        return leave,brake
    def commands(self,obs):
        super().commands(obs)
        if self.align_safe and self.spin.any():
            w=obs['actor'][:,8]
            w[self.spin]=w[self.spin].clamp(-1.20,1.20)
    def limit(self,cap,x,y,ret,stairs,turn):
        self.stairs=stairs
        cap=super().limit(cap,x,y,ret,stairs,turn)
        if self.align_safe:cap=np.where(ret&turn&(y>10.05),np.minimum(cap,.59),cap)
        return cap
    def control(self,net,q,v,prev,h,cmd,age,final,y,u):
        super().control(net,q,v,prev,h,cmd,age,final,y,u)
        p=net.p
        if self.steps and self.stairs.any():
            ix=np.rint((y+1)/.02).astype(int).clip(0,len(net.surface.x)-1)
            preview=net.surface.preview('stairs',y,q[:,1].numpy(),net.surface.G[2,30,ix])
            a=self.stair(p.features(q,v,prev,h,cmd,age,p.f(preview)))
            u[self.stairs]=p.targets(a,h,cmd,prev,age)[0][self.stairs]
        if self.protect:
            score=(q[:,2]+.08*v[:,2]).numpy()
            self.standby=final&(y>base.c.lap_end_y)&(self.standby|(score<self.guard))
            if self.standby.any():
                a=self.support(p.features(q,v,prev,h,cmd,age,q.new_zeros((len(y),12))))
                u[self.standby]=p.targets(a,h,cmd,prev,age)[0][self.standby]

def runner(env,device):
    agent=Candidate()
    policy=base.make_policy(env,device,agent)
    return policy

def make_policy(env,device):
    """Recreate the gait and kick state after a viewer reset, without touching the referee."""
    u=env.unwrapped
    if u.num_envs != 1:
        raise ValueError("The demonstration uses one environment.")
    policy=inside(env,device,runner)
    previous=-1
    def step(obs):
        nonlocal previous,policy
        tick=int(u.episode_length_buf[0].item())
        if tick<previous:
            policy=inside(env,device,runner)
        previous=tick
        return policy(obs)
    return step
