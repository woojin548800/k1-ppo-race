"""Keep the 80-update first hurdle, switch only the sprint and bonus actors."""
from pathlib import Path
import sys,os,copy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from first_course import Combined,base,inside,T

def restore(pi,name,step,mix=1.):
    if step:
        ck=T.load(base.OUT/name/f'model_{step}.pt',map_location='cpu',weights_only=True)
        weights=ck['actor_state_dict']
        if not 0<=mix<=1:raise ValueError('mix outside [0,1]')
        if mix!=1.:
            old=pi.state_dict()
            weights={k:T.lerp(old[k],v,mix) if v.is_floating_point() else v for k,v in weights.items()}
        pi.load_state_dict(weights)
        pi.eval()

class Finish(Combined):
    def configure(self,net):
        super().configure(net)
        straight=int(os.getenv('END_RUN','0'))
        landing=int(os.getenv('END_JUMP','0'))
        mix=float(os.getenv('END_MIX','1'))
        self.end_trigger=float(os.getenv('END_TRIGGER','0'))
        self.engaged=np.zeros(net.n,bool)
        self.recover=None
        if self.end_trigger>0 and straight:
            self.recover=copy.deepcopy(net.actors['sprint'])
            restore(self.recover,'end_straight',straight,mix)
        else:
            restore(net.actors['sprint'],'end_straight',straight,mix)
        restore(self.jump,'end_landing',landing)
        print('end skills',straight,landing,self.end_trigger,mix,flush=True)
    def control(self,net,q,v,prev,h,cmd,age,final,y,u):
        super().control(net,q,v,prev,h,cmd,age,final,y,u)
        if self.recover is None:return
        mask=final&(y>base.c.lap_end_y)
        # Stay on the recovery actor until lap completion if balance has deteriorated.
        lean=2*(q[:,4:6]**2).sum(1)
        score=T.maximum(v[:,1].abs(),T.maximum(8*lean,6*(.735-q[:,2]-.06*v[:,2])))
        self.engaged=mask&(self.engaged|(score.numpy()>=self.end_trigger))
        if not self.engaged.any():return
        p=net.p
        a=self.recover(p.features(q,v,prev,h,cmd,age,q.new_zeros((len(y),12))))
        u[self.engaged]=p.targets(a,h,cmd,prev,age)[0][self.engaged]

def runner(env,device):return base.make_policy(env,device,Finish())
def make_policy(env,device):return inside(env,device,runner)
