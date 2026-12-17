"""Opt-in controller for both 90-degree bends and the low hurdles. Other skills unchanged."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from athlete_course import AthletePlus,base,inside,T,np
from adaptive_train import condition,adjust
from joint_run import actor
from tensordict import TensorDict

def load_skill(name,step):
    if not step:return None
    ck=T.load(base.OUT/name/f'model_{step}.pt',map_location='cpu',weights_only=True)
    data=TensorDict({'obs':T.zeros(1,100)},batch_size=[1])
    pi=actor(data,'cpu',20)
    pi.load_state_dict(ck['actor_state_dict'])
    return pi.eval()

class Adaptive(AthletePlus):
    def configure(self,net):
        super().configure(net)
        self.bend=load_skill('adaptive_turn',int(os.getenv('BEND_STEP','320')))
        self.bar=load_skill('adaptive_low',int(os.getenv('BAR_STEP','240')))
        self.delta=np.zeros(net.n)
        self.joints=float(os.getenv('RECOVERY_MIX','1'))
        self.gain=float(os.getenv('SPEED_GAIN','1'))
        self.zones=os.getenv('BEND_ZONES','12')
        print('adaptive',os.getenv('BEND_STEP'),os.getenv('BAR_STEP'),self.zones,self.joints,self.gain,flush=True)
    def limit(self,cap,x,y,ret,stairs,turn):
        cap=super().limit(cap,x,y,ret,stairs,turn)
        self.second=(y>=7.22)&(x>=8.42)
        self.bends=turn&~ret&(((x>=7.5)&(y<=.90)&('1' in self.zones))|(self.second&('2' in self.zones)))
        self.remain=np.where(self.second,8.6-y,base.c.L-x)
        return cap+np.where(self.bends|self.low,self.delta,0)
    def control(self,net,q,v,prev,h,cmd,age,final,y,u):
        super().control(net,q,v,prev,h,cmd,age,final,y,u)
        self.delta.fill(0)
        p=net.p
        def apply(pi,mask,preview,second,remain):
            data=p.features(q,v,prev,h,cmd,age,p.f(preview))
            a=pi(condition(data,p.f(second),p.f(remain)))
            self.delta[mask]=self.gain*adjust(a).numpy()[mask]
            if self.joints:
                z=p.targets(a[:,:19],h,cmd,prev,age)[0]
                u[mask]=T.lerp(u[mask],z[mask],self.joints)
        if self.bend is not None and self.bends.any():
            preview=np.zeros((len(y),12))
            preview[:,0]=.23*net.rate*(1-2*(net.phase>=.5))
            apply(self.bend,self.bends,preview,self.second,self.remain)
        if self.bar is not None and self.low.any():
            preview=net.surface.preview('low_hurdles',base.c.L-y,q[:,1].numpy(),np.zeros(len(y)))
            dist=y[:,None]-np.array(base.c.low_hurdles)
            apply(self.bar,self.low,preview,np.zeros_like(y),np.where(dist<-.15,3.,dist).min(1))

def runner(env,device):
    return base.make_policy(env,device,Adaptive())
def make_policy(env,device):
    return inside(env,device,runner)
