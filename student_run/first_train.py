import torch as T
import numpy as np
from joint_run import OUT
from runner import TensorDict,actor

# Distance is positive on approach and negative after crossing.
def inputs(q,v,h,cmd,d):
    a=4*np.pi*(h+.94*d)
    b=4*np.pi*h
    f=T.stack((a.sin(),a.cos(),b.sin(),b.cos(),d,(v[:,0]-2.6),
               v[:,1].abs(),v[:,2],(q[:,2]-.72)*5,cmd-2.6,
               v[:,3:5].norm(dim=1)*.25,2*(q[:,4:6]**2).sum(1)),1)
    return TensorDict({'obs':f.clamp(-4,4)},batch_size=[len(q)])

def correction(a,d):
    return .009*T.tanh(a[:,0])*((d>.20)&(d<1.60))

def load_first(step):
    obs=TensorDict({'obs':T.zeros(1,12)},batch_size=[1])
    pi=actor(obs,'cpu',1)
    ck=T.load(OUT/f'first_phase/model_{step}.pt',map_location='cpu',weights_only=True)
    pi.load_state_dict(ck['actor_state_dict'])
    return pi.eval()
