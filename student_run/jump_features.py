"""Common network inputs during takeoff, flight and recovery. x is relative to bar centre."""
import torch as T

def cue(x):
    centers=x.new_tensor([-.83,-.62,-.41,-.20,0.,.22,.45,.7,1.])
    return T.cat([T.exp(-24*(x[:,None]-centers).square()), x[:,None].clamp(-1,1),
                  (x>0).float()[:,None],(x>.53).float()[:,None]],1)

def targets(p,a,h,cmd,prev,age,x):
    u,res=p.targets(a,h,cmd,prev,age)
    # Raise both knees as the pelvis reaches the bar. The actor controls thrust and landing.
    fold=((x+.46)/.28).clamp(0,1)*((.48-x)/.33).clamp(0,1)
    u[:,0:12:6]-=.43*fold[:,None]
    u[:,3:12:6]+=.58*fold[:,None]
    return u.clamp(p.low,p.high)
