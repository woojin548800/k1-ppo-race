"""Use a recovery actor in a bend only, never reset or reposition the robot."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from adaptive_course import Adaptive,load_skill,base,inside,condition,adjust,np,T
from rise_train import danger

class Rescue(Adaptive):
    def configure(self,net):
        super().configure(net)
        step=int(os.getenv('RISE_STEP','120'))
        self.rescue=load_skill('rise',step)
        self.trigger=float(os.getenv('RISE_TRIGGER','.10'))
        self.active=np.zeros(net.n,bool)
        print('corner recovery',step,self.trigger,flush=True)
    def control(self,net,q,v,prev,h,cmd,age,final,y,u):
        super().control(net,q,v,prev,h,cmd,age,final,y,u)
        if self.rescue is None:return
        # Keep the expert until the end of the bend to avoid switching on successive steps.
        self.active=self.bends&(self.active|(danger(q,v).numpy()>=self.trigger))
        if not self.active.any():return
        p=net.p
        cue=np.zeros((len(y),12))
        cue[:,0]=.23*net.rate*(1-2*(net.phase>=.5))
        obs=p.features(q,v,prev,h,cmd,age,p.f(cue))
        a=self.rescue(condition(obs,p.f(self.second),p.f(self.remain)))
        self.delta[self.active]=adjust(a).numpy()[self.active]
        u[self.active]=p.targets(a[:,:19],h,cmd,prev,age)[0][self.active]

def runner(env,device):return base.make_policy(env,device,Rescue())
def make_policy(env,device):return inside(env,device,runner)
