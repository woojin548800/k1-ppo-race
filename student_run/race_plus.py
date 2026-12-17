"""Optional route changes on top of the tested course adapter."""
import numpy as np, os, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import circuit_policy as base
import torch as T
from jump_features import cue,targets
import copy

class Plus:
    def configure(self,net):
        net.upgrade=self
        net.turnat=float(os.getenv('TURNAT','7.66'))
        self.switch=float(os.getenv('SWITCH','.83'))
        self.after=int(os.getenv('ALIGN','1'))
        self.approach=float(os.getenv('APPROACH','.67'))
        self.corner=float(os.getenv('CORNER1','1.03'))
        def load(template,folder,num):
            pi=copy.deepcopy(net.actors[template])
            ck=T.load(base.OUT/folder/f'model_{num}.pt',map_location='cpu',weights_only=True)
            pi.load_state_dict(ck['actor_state_dict'])
            return pi.eval()
        entry=int(os.getenv('ENTRY','80'))
        jump=int(os.getenv('JUMP','320'))
        if entry:net.actors['terrain']=load('terrain','entry',entry)
        self.jump=load('sprint','clear35' if jump>320 else 'jump35',jump) if jump else None
        print(f'Entry {entry}   jump {jump}   alignment {self.after}',flush=True)
    def limit(self,cap,x,y,ret,stairs,turn):
        # Reduce forward momentum on the last slalom exit before the ONNX handover.
        cap=np.where(turn&~ret&(x<3.25)&(y>9.2),np.minimum(cap,self.approach),cap)
        return np.where(turn&~ret&(y<1.4),self.corner,cap)
    def align(self,q,v,pause,soccer,leave,brake):
        w,x,y,z=q[:,3:7].T
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        self.spin=(pause>=16)&soccer&(self.after>0)
        self.error=(np.deg2rad(209)-yaw+np.pi)%(2*np.pi)-np.pi
        keep=self.spin&(pause<145)&((abs(self.error)>.21)|(abs(v[:,5])>.72))
        return leave&~keep,brake
    def commands(self,obs):
        if self.spin.any():
            cmd=obs['actor'][:,8]
            cmd[self.spin]=T.as_tensor((2.8*self.error[self.spin]).clip(-1.47,1.47),dtype=cmd.dtype,device=cmd.device)
    def control(self,net,q,v,prev,h,cmd,age,final,y,u):
        # Only start the bonus controller once the timed lap is over.
        mask=final&(y<=base.c.lap_end_y)
        if self.jump is None or not mask.any():return
        x=T.as_tensor(base.c.high_hurdle_y-y,dtype=q.dtype)
        p=net.p
        a=self.jump(p.features(q,v,prev,h,cmd,age,cue(x)))
        u[mask]=targets(p,a,h,cmd,prev,age,x)[mask]
def make_policy(env,device):
    return base.make_policy(env,device,Plus())
