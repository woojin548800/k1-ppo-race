"""Corner rescue, then a learned first-bar correction and optional later-bar timing."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rise_course import Rescue,base,inside,T,np
from first_train import load_first,inputs,correction
from footplan import phase_shift

class Combined(Rescue):
    def configure(self,net):
        super().configure(net)
        step=int(os.getenv('FIRST_STEP','240'))
        self.expert=load_first(step) if step else None
        self.scale_first=float(os.getenv('FIRST_SCALE','1'))
        self.later=float(os.getenv('LATER_GAIN','.065'))
        self.protect=int(os.getenv('FIRST_GUARD','18'))
        self.freeze=np.zeros(net.n,int)
        self.pause=np.zeros(net.n,int)
        print('first phase',step,self.scale_first,self.later,self.protect,flush=True)
    def control(self,net,q,v,prev,h,cmd,age,final,y,u):
        super().control(net,q,v,prev,h,cmd,age,final,y,u)
        bars=base.c.low_hurdles
        d=y-bars[0]
        first=self.low&(d>.2)&(d<1.60)
        if self.protect:
            # Nominal approach accelerates from about 1.7 to 2.85 m/s over 1.6 m.
            off_line=v[:,1].abs().numpy()>.38
            off_speed=np.abs(v[:,0].numpy()-(2.85-.72*d))>.60
            hazard=first&(off_line|off_speed|(q[:,2].numpy()<.61))
            self.freeze=np.where(~self.low,0,np.where(hazard,self.protect,self.freeze-1)).clip(min=0)
            first&=self.freeze==0
        if self.expert is not None and first.any():
            dist=net.p.f(d)
            action=self.expert(inputs(q,v,h,cmd,dist))
            net.phase+=first*self.scale_first*correction(action,dist).numpy()
        if self.later:
            blocked=(v[:,1].abs()>.45)|(v[:,0]<2.25)|(q[:,2]<.61)
            self.pause=np.where(~self.low,0,np.where(blocked.numpy(),6,self.pause-1)).clip(min=0)
            ready=self.low&(d<0)&(self.pause==0)&(self.freeze==0)
            if ready.any():
                dist=y[:,None]-np.asarray(bars[1:])
                remain=np.where(dist>0,dist,5.).min(1)
                net.phase+=ready*phase_shift(net.phase,remain,self.later,.055,.94)

def runner(env,device):return base.make_policy(env,device,Combined())
def make_policy(env,device):return inside(env,device,runner)
