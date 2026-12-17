"""Small adjustable displacement of the foot placement line relative to the stationary ball."""
from pathlib import Path
import sys,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reliable import Reliable

class Aim(Reliable):
    def __init__(self,c,i):
        self.offset=float(os.getenv('AIM','.003'))
        super().__init__(c,i)
    def command(self,s):
        vx,vy,w=super().command(s)
        # Slow the final approach to reduce the lateral error when the toe reaches the ball.
        if self.k==3 and s.ball_y<self.c.ball_pos[1]+.025:
            vx=min(vx,float(os.getenv("PUSH_IN",".6")))
        return vx,vy,w
def make_driver(course,env_id):
    return Aim(course,env_id)
