"""Sample a height profile from the unmodified course map."""
import numpy as np
from k1_course.course_cfg import CourseCfg,RoughProfile
c=CourseCfg()
SECTIONS=['rough','stairs','low_hurdles']
BASE=2.0
STEP=.02
LOOK=np.arange(12)*.09+.05

class Surface:
    def __init__(self):
        self.rough=RoughProfile(c)
        self.x=np.arange(-1.,11.,STEP)
        self.y=np.linspace(-c.half_w,c.half_w,61)
        X,Y=np.meshgrid(self.x,self.y)
        H=np.zeros((4,*X.shape),dtype=np.float32)
        G=np.zeros_like(H)
        G[1]=c.bank_height(X,Y)
        r=self.rough
        ix=np.round((X-r.x0)/(r.x1-r.x0)*(r.nx-1)).astype(int)
        iy=np.round((Y+c.half_w)/(2*c.half_w)*(r.ny-1)).astype(int)
        H[1]=np.where((X<r.x0)|(X>r.x1),0,r.H[iy,ix.clip(0,r.nx-1)])
        for x0,x1,z in c.stair_treads():
            H[2,(X>=x0)&(X<x1)]=z
        G[2]=H[2]
        for h in c.low_hurdles:
            H[3,np.abs(X-(c.L-h))<=c.hurdle_thickness/2]=c.low_hurdle_height
        self.H,self.G=H,G
    def preview(self,section,x,y,ground):
        if section=='flat':return np.zeros((len(x),len(LOOK)))
        ix=np.rint((x[:,None]+LOOK+1)/STEP).astype(int).clip(0,len(self.x)-1)
        iy=np.rint((y+c.half_w)*30/c.half_w).astype(int).clip(0,60)
        return self.H[1+SECTIONS.index(section),iy[:,None],ix]-ground[:,None]
