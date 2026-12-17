import math
from kick_skill import X,Y,GOAL
def clamp(x,l):return max(-l,min(l,x))
def command_np(x,y,yaw,by,t):
    if by>=Y+.025 or t>2.45:return .38,-.22,clamp(2.7*math.remainder(2.22-yaw,math.tau),1.)
    vx=clamp(2.45*(X+.195-x),.30)
    vy=.49 if t>.55 else .13+.36*t/.55
    a,b=math.cos(yaw),math.sin(yaw)
    return max(.06,a*vx+b*vy),clamp(-b*vx+a*vy,.48),clamp(3.*math.remainder(2.30-yaw,math.tau),1.46)

import torch as T
from tensordict import TensorDict
from model import scale
NA=10

def heading(q):
    w,x,y,z=q[:,3:7].unbind(1)
    return T.atan2(2*(w*z+x*y),1-2*(y*y+z*z))%(2*math.pi)

def commands(q,by,t):
    yaw=heading(q)
    vx=(2.45*(X+.195-q[:,0])).clamp(-.30,.30)
    vy=(.13+.36*t/.55).clamp_max(.49)
    a,b=yaw.cos(),yaw.sin()
    before=T.stack(((a*vx+b*vy).clamp_min(.06),(-b*vx+a*vy).clamp(-.48,.48), (3*(2.30-yaw)).clamp(-1.46,1.46)),1)
    after=T.stack((T.full_like(t,.38),T.full_like(t,-.22),(2.7*(2.22-yaw)).clamp(-1,1)),1)
    return T.where(((by>=Y+.025)|(t>2.45))[:,None],after,before)

def state(q,v,ball,phase,t,angle):
    w,x,y,z=q[:,3:7].unbind(1)
    loc=T.stack(((ball[:,0]-q[:,0]+.19)*9,(ball[:,1]-q[:,1]) * 4,
        (q[:,2]-.76)*10,2*(x*z-w*y)*5,2*(y*z+w*x)*5,
        (heading(q)-2.30)*2,t,(angle-60)/30,v[:,0]*2,v[:,1]*2,v[:,2]),1)
    data=T.cat((loc,phase,v[:,3:6]*.4,q[:,7:19]*2,v[:,6:18]*.2),1)
    return TensorDict({'obs':data.clamp(-5,5)},batch_size=[len(q)])

def residual(fine,raw,q,ball,t,angle):
    out=fine.clone()
    gap=ball[:,1]-q[:,1]
    gate=((.53-gap)/.23).clamp(0,1)*((t-.18)/.32).clamp(0,1)
    a=raw.tanh()*gate[:,None]
    # Use the existing walk for support. Guide the left swing hip towards the requested yaw.
    out[:,0:12:6]+=.77*a[:,0:10:5]
    out[:,1:12:6]+=.53*a[:,1:10:5]
    out[:,3:12:6]+=.69*a[:,3:10:5]
    out[:,4:12:6]+=.45*a[:,4:10:5]
    yaw=(math.pi/2+angle*math.pi/180-heading(q)).clamp(-.72,1.02)
    out[:,2]=T.lerp(fine[:,2],yaw/scale[2],gate)+.72*a[:,2]
    out[:,8]+=.32*a[:,7]
    return out
