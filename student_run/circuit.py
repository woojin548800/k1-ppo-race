"""Switch only among running actors outside ball handling. All controls are joint targets."""
import numpy as np
import torch as T
from steer import turn_features,rotate
from joint_run import actor,NA,dt,OUT
from knee import KneePolicy
from lanes import Surface,c,STEP,LOOK
from model import stand

P=np.pi
L=c.L
def wrap(a):
    return (a+P)%(2*P)-P

def route():
    # Centre the body in each opening. Keep a finite turning radius at both corners.
    r=.85
    x0=L-r
    arc=np.linspace(0,P/2,100)
    t=np.linspace(0,1,350)
    fins=c.fins()
    u=np.linspace(fins[0].x,fins[-1].x,360)
    mid=c.ball_pos[1]
    amp=.70
    height=mid-amp
    r2=1.15
    arc2=np.linspace(0,P/2,120)
    return np.vstack([np.c_[x0*t,t*0],np.c_[x0+r*np.sin(arc),r-r*np.cos(arc)],
        np.c_[t*0+L,r+t*(height-r2-r)],
        np.c_[L-r2+r2*np.cos(arc2),height-r2+r2*np.sin(arc2)],
        np.c_[L-r2+t*(u[0]-L+r2),height+0*t],
        np.c_[u,mid-amp*np.cos(P*(u-u[0])/(u[0]-u[1])*(3/(len(u)-1)))],
        np.c_[u[-1]-.97*t,mid+amp-1.2*t*t*(3-2*t)]])

class Path:
    def __init__(self,xy):
        s=np.r_[0,np.linalg.norm(np.diff(xy,axis=0),axis=1).cumsum()]
        self.points=np.array([np.interp(np.arange(0,s[-1],.025),s,x) for x in xy.T]).T
    def target(self,xy,d):
        nearest=np.sum((self.points[None]-xy[:,None])**2,axis=-1).argmin(1)
        end=self.points[np.minimum(len(self.points)-1,nearest+(d/.025).astype(int))]
        return np.arctan2(*(end-xy).T[::-1])

class Circuit:
    def __init__(self,n,steer=640,bank=360):
        self.n=n
        self.upgrade=None
        self.actors={}
        self.p=KneePolicy(np.zeros(n),True,sync=True,sprint=True)
        p=self.p
        p.setup()
        data=p.features(*(p.f(np.zeros(x)) for x in [(1,30),(1,29),(1,23),1,1,1,(1,12)]))
        for key,path in [('bank',f'banks/model_{bank}'),('turn',f'steer/model_{steer}'),
                         ('terrain','foothold/model_520'),('sprint','extend/model_280')]:
            pi=actor(data,'cpu',NA)
            pi.load_state_dict(T.load(OUT/(path+'.pt'),map_location='cpu',weights_only=True)['actor_state_dict'])
            self.actors[key]=pi.eval()
        self.road=Path(route())
        self.surface=Surface()
        self.age=np.zeros(n)
        self.phase=np.full(n,.375)
        self.avg=np.zeros(n)
        self.cmd=np.full(n,.19)
        self.last=np.zeros(n)
        self.head=np.zeros(n)
        self.rate=np.zeros(n)
        self.prev=np.zeros((n,23))
        self.bankcap=2.28
        self.banklift=.45
        self.line=0.
        self.turncap=1.04
        self.zigcap=.69
        self.lead=.41
        self.turnat=7.86
        self.returning=np.zeros(n,bool)
    def reset(self,mask):
        for ar in (self.age,self.avg,self.prev,self.head,self.rate):ar[mask]=0
        self.phase[mask]=.375
        self.cmd[mask]=.19
    @T.inference_mode()
    def step(self,q,v):
        xy=q[:,:2]
        x,y=xy.T
        a,b,cc,d=q[:,3:7].T
        yaw=np.arctan2(2*(a*d+b*cc),1-2*(cc*cc+d*d))
        ret=self.returning
        bank=(x<self.turnat)&(y<1)&~ret
        stairs=(y>(self.upgrade.switch if self.upgrade else .83))&(y<7.22)&(x>8.45)&~ret
        hurdles=ret&(y<9.11)&(y>2.40)
        final=ret&(y<=2.40)
        terrain=stairs|hurdles
        turn=~(bank|terrain|final)
        zig=(y>8.6)&(x<8.42)
        target=self.road.target(xy,np.where(zig,self.lead,.59))
        # After scoring, return via a waypoint above the southbound lane.
        back=np.arctan2(9.92-y,-x)
        back=np.where((x<.39)|(y<10.02),np.arctan2(-.51,-x),back)
        target=np.where(ret,back,target)
        target=np.where(bank,0,np.where(stairs,P/2,np.where(hurdles|final,-P/2,target)))
        gap=wrap(target-yaw)
        target=yaw+gap.clip(-.9,.9)
        delta=wrap(target-self.last)
        self.last=target
        self.rate=np.where(self.age==0,0,.80*self.rate+.20*(delta/dt).clip(-2.4,2.4))
        self.head=target
        # Enter the bend with lower momentum.
        cap=np.where(bank,self.bankcap,np.where(terrain,2.42,np.where(final,2.65,
                np.where(ret,.69,np.where(zig,self.zigcap,self.turncap)))))
        if self.upgrade:cap=self.upgrade.limit(cap,x,y,ret,stairs,turn)
        cap=np.where(turn&(abs(gap)>.78),.35,cap)
        self.avg=.82*self.avg+.18*(v[:,0]*np.cos(target)+v[:,1]*np.sin(target))
        cap-=1.25*(self.avg-cap-.06).clip(0,.35)*(~turn)
        self.cmd+=(cap-self.cmd).clip(-.047,.038)
        self.cmd=np.minimum(self.cmd,(self.age+5)*.038)
        local_x=np.where(bank,x,np.where(stairs,y,L-y))
        local_y=np.where(bank,y,np.where(stairs,L-x,x))
        kind=np.select([bank,stairs,hurdles],[1,2,3],0)
        S=self.surface
        iy=np.rint((local_y+c.half_w)*30/c.half_w).astype(int).clip(0,60)
        ix=np.rint((local_x+1)/STEP).astype(int).clip(0,len(S.x)-1)
        ground=S.G[kind,iy,ix]
        ahead=np.rint((local_x[:,None]+1+LOOK)/STEP).astype(int).clip(0,len(S.x)-1)
        preview=S.H[kind[:,None],iy[:,None],ahead]-ground[:,None]
        p=self.p
        level=np.select([bank,terrain,final],[self.banklift,.65,.9],(.31*(self.cmd-.8)).clip(.025,.5))
        p.level=p.f(level)
        q,v,prev,h,cmd,age,hd=map(p.f,(q,v,self.prev,self.phase,self.cmd,self.age,self.head))
        local,vel=rotate(q,v,hd,p.f(np.where(turn,0,local_y-self.line*bank*np.clip((7.75-x)/1.6,0,1))))
        local[:,2]-=p.f(ground)
        preview[turn,0]=.23*self.rate[turn]*(1-2*(self.phase[turn]>=.5))
        data=p.features(local,vel,prev,h,cmd,age,p.f(preview))
        act=T.empty((self.n,NA))
        for key,mask in [('bank',bank),('turn',turn),('terrain',terrain),('sprint',final)]:
            if mask.any():act[mask]=self.actors[key](data)[mask]
        u,_=p.targets(act,h,cmd,prev,age)
        if self.upgrade:self.upgrade.control(self,local,vel,prev,h,cmd,age,final,y,u)
        self.prev=u.numpy()-stand[7:]
        self.phase=(self.phase+dt*(1.55+.39*self.cmd))%1
        self.age+=1
        self.mode=np.select([bank,turn,stairs,hurdles,final],[1,2,3,4,5],0)
        return u.numpy()
