"""Architecture and joint decoder used to deploy the trained running actors."""
from pathlib import Path
import math
import torch as T
from tensordict import TensorDict
from rsl_rl.models import MLPModel
from model import stand,limits,scale,dt
OUT=Path(__file__).resolve().parent/'results'
# Mirror policy inputs and outputs every half cycle. Joint signs follow K1 axes.
mirror=[6,7,8,9,10,11,0,1,2,3,4,5,12,18,19,20,21,22,13,14,15,16,17]
sign=[1,-1,-1,1,1,-1]*2+[-1]+[1,-1,-1,1,-1]*2
active=list(range(13))+[13,18]
def actor(data,device,outputs=len(active)):
    return MLPModel(data,{'actor':['obs']},'actor',outputs,hidden_dims=(256,192,128),
        activation='elu',obs_normalization=False,distribution_cfg=dict(class_name='GaussianDistribution',
        init_std=.62,std_type='log')).to(device)
class RunPolicy:
    def __init__(self,device,version=2):
        self.version=version
        self.device=device
        self.f=lambda x:T.as_tensor(x,dtype=T.float32,device=device)
        self.ids=T.tensor(mirror,device=device)
        self.sign=self.f(sign)
        self.active=T.tensor(active,device=device)
        self.q0=self.f(stand)
        self.scale=self.f(scale)
        self.gain=self.f([.41,.22,.15,.45,.33,.22]*2+[.3,.5,.5])
        self.low,self.high=self.f(limits)
    def metrics(self,q):
        a,b,c,d=q[:,3:7].unbind(1)
        return 2*(b*d-a*c),2*(c*d+a*b),1-2*(b*b+c*c),T.atan2(2*(a*d+b*c),1-2*(c*c+d*d))
    def symmetry(self,x,flip):
        return T.where(flip[:,None],x.index_select(1,self.ids)*self.sign,x)
    def inputs(self,q,v,prev,phase,cmd):
        gx,gy,gz,yaw=self.metrics(q)
        flip=phase>=.5
        side=1.-2*flip.float()
        angle=phase*math.tau
        base=T.stack((gx,gy*side,gz,(q[:,2]-.75)*5,yaw*side,v[:,0]*.6,v[:,1]*side,v[:,2],
         v[:,3]*side*.35,v[:,4]*.35,v[:,5]*side*.35,cmd*.6,angle.sin()*side,angle.cos()*side),1)
        x=T.cat((base,self.symmetry(q[:,7:]-self.q0[7:],flip),self.symmetry(v[:,6:]*.12,flip),
                 self.symmetry(prev,flip)),1).clamp(-6,6)
        return TensorDict({'obs':x},batch_size=[len(q)])
    def decode(self,a,phase,cmd,prev):
        delta=T.zeros_like(prev)
        delta[:,self.active]=a.clamp(-3,3)*self.gain
        delta=self.symmetry(delta,phase>=.5)
        # A small swing-leg clearance cue. Learned actions can override it.
        lift=T.sin(phase*math.tau)
        swing=T.stack((lift.relu(),(-lift).relu()),1)*(.10+.12*cmd[:,None])
        delta[:,0:12:6]-=.55*swing
        delta[:,3:12:6]+=swing
        delta[:,4:12:6]-=.45*swing
        if self.version>=2:
            sweep=T.cos(phase*math.tau)*cmd.clamp(0,2.3)*.165
            delta[:,0]+=sweep
            delta[:,6]-=sweep
            delta[:,4]-=.5*sweep
            delta[:,10]+=.5*sweep
            delta[:,13]-=sweep
            delta[:,18]+=sweep
        delta[:,13]+=lift*.27
        delta[:,18]-=lift*.27
        return T.clamp(self.q0[7:]+.65*delta+.35*prev,self.low,self.high)
