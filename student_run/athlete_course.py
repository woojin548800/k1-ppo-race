"""Optional low-hurdle policy. Keep the main runner's other skills and driver."""
import sys,os,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inside_course import make_policy as inside
from race_plus import Plus,base,T,np

class AthletePlus(Plus):
    def configure(self,net):
        super().configure(net)
        self.cap=float(os.getenv('LOW_CAP','2.62'))
        step=int(os.getenv('ATHLETE_STEP','320'))
        self.actor=None
        if step:
            self.actor=copy.deepcopy(net.actors['terrain'])
            ck=T.load(base.OUT/os.getenv('LOW_MODEL','athlete1')/f'model_{step}.pt',map_location='cpu',weights_only=True)
            self.actor.load_state_dict(ck['actor_state_dict'])
        print('Low hurdles',step,self.cap,flush=True)
    def limit(self,cap,x,y,ret,stairs,turn):
        cap=super().limit(cap,x,y,ret,stairs,turn)
        self.low=ret&(y<8.62)&(y>2.40)
        return np.where(self.low,self.cap,cap)
    def control(self,net,q,v,prev,h,cmd,age,final,y,u):
        super().control(net,q,v,prev,h,cmd,age,final,y,u)
        if self.actor is None or not self.low.any():return
        preview=net.surface.preview('low_hurdles',base.c.L-y,q[:,1].numpy(),np.zeros(len(y)))
        p=net.p
        a=self.actor(p.features(q,v,prev,h,cmd,age,p.f(preview)))
        u[self.low]=p.targets(a,h,cmd,prev,age)[0][self.low]

def runner(env,device):
    return base.make_policy(env,device,AthletePlus())
def make_policy(env,device):
    return inside(env,device,runner)
