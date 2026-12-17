"""Arm and torso control for the gait actors."""
from runner import RunPolicy,actor,OUT,dt
import torch as T
import math
DRIVE=(.36,.62,.90,.01,.43,0)
NA=19
PREVIEW=12
class JointPolicy(RunPolicy):
    def arm_phase(self,phase,age):
        return phase
    def lift_reward(self,cmd,gap):
        return 0.

    def setup(self):
        self.arms=T.tensor([13,16,18,21],device=self.device)
        self.arm_gain=self.f([.095,.07,.095,.07])
    def features(self,q,v,prev,phase,cmd,age,profile):
        data=self.inputs(q,v,prev,phase,cmd)
        side=1.-2*(phase>=.5).float()
        extra=T.cat(((q[:,1]*side*5).clamp(-3,3)[:,None],(age.float()/50).clamp_max(1)[:,None],(profile*6).clamp(-3,3)),1)
        data['obs']=T.cat([data['obs'],extra],1)
        return data
    def targets(self,a,phase,cmd,prev,age):
        u=self.decode(a[:,:15],phase,cmd,prev)
        lead,mean,amp,bend,curl,_=DRIVE
        h=T.sin(math.tau*(self.arm_phase(phase,age)+lead))
        ref=T.stack([mean-amp*h,bend-curl*h,mean+amp*h,bend+curl*h],1)
        res=a[:,15:19].clamp(-1.6,1.6)
        res=T.where((phase>=.5)[:,None],res.roll(2,1),res)*self.arm_gain
        alpha=(age.float()/50).clamp_max(1)[:,None]
        u[:,self.arms]=T.lerp(u.index_select(1,self.arms),ref+res,alpha)
        return u.clamp(self.low,self.high),res
