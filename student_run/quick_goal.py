"""Shorten the approach only. Keep aim, ball push and learned joint controllers unchanged."""
from pathlib import Path
import os,sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from aim import Aim

class QuickGoal(Aim):
    def __init__(self,c,i):
        super().__init__(c,i)
        self.approach=float(os.getenv('CLOSE_SPEED','.48'))
        self.rotate=float(os.getenv('CLOSE_TURN','1.42'))
    def command(self,s):
        vx,vy,w=super().command(s)
        if self.k==0 and 0.0<s.x<2.74 and s.y>9.2:
            # Approach faster after the last fin. Slow again before the pivot.
            room=max(0.,s.x-self.c.ball_x-.22)
            if vx>.18:
                ratio=min(self.approach,.25+.75*room)/vx
                if abs(w)>.01:ratio=min(ratio,self.rotate/abs(w))
                vx,w=vx*ratio,w*ratio
                self.previous=vx
        elif self.k in (1,2):
            error=math.remainder(math.pi/2-s.yaw,2*math.pi)
            w=max(-self.rotate,min(self.rotate,3.0*error))
        return vx,vy,w

def make_driver(course,env_id):
    return QuickGoal(course,env_id)
