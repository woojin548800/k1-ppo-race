import math
import torch as T
from joint_run import JointPolicy
class Lift:
    drive=False
    sync=False
    sprint=False
    def arm_phase(self,phase,age):
        if not self.sync:return phase
        # Bring the opposite palm up during forward knee drive, ahead of foot strike.
        return phase+(.295 if self.sprint else .17)*((age.float()-28)/60).clamp(0,1)

    def intensity(self,age):
        return self.level[:len(age)]*((age.float()-30)/50).clamp(0,1)
    def features(self,q,v,prev,phase,cmd,age,profile):
        data=super().features(q,v,prev,phase,cmd,age,profile)
        data['obs']=T.cat([data['obs'],self.intensity(age)[:,None]],1)
        return data
    def targets(self,a,phase,cmd,prev,age):
        u,res=super().targets(a,phase,cmd,prev,age)
        level=self.intensity(age)[:,None]
        # Start folding during toe-off, then drive the thigh before the desired peak.
        def wave(lead):
            w=T.sin(math.tau*(phase+lead))
            return T.stack([w,-w],1).relu().square()
        u[:,0:12:6]-=.94*level*wave(.035)
        u[:,3:12:6]+=.68*level*wave(.095)
        if self.drive:
            # In late swing actively brake the thigh. Keep PPO in charge of stance.
            leg=T.stack([phase,(phase+.5)%1],1)
            def gate(center,half,edge):
                distance=((leg-center+.5)%1-.5).abs()
                return ((half-distance)/edge).clamp(0,1)
            hip=u[:,0:12:6]
            knee=u[:,3:12:6]
            hip.lerp_(T.full_like(hip,-2.38),(.91*level*gate(.158,.172,.077)).clamp_max(1.))
            hip.lerp_(T.full_like(hip,1.05),(.8*level*gate(.452,.118,.07)).clamp_max(1.))
            knee.lerp_(T.full_like(knee,2.26),(.94*level*gate(.14,.19,.09)).clamp_max(1.))
            knee.lerp_(T.full_like(knee,0.),(.88*level*gate(.437,.112,.067)).clamp_max(1.))
        return u.clamp(self.low,self.high),res

class KneePolicy(Lift,JointPolicy):
    def __init__(self,level,drive=False,device='cpu',sync=False,sprint=False):
        super().__init__(device)
        self.level=self.f(level)
        self.drive=drive
        self.sync=sync
        self.sprint=sprint
