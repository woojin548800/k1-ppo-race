"""Keep the high speed route, finish the ball line-up at lower speed."""
import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fast import FastDriver
from k1_course.follower import PoseTask,PushTask

class Precision(FastDriver):
    def __init__(self,c,i):
        super().__init__(c,i)
        bx,by=c.ball_pos[:2]
        # Allow a larger distance to settle on the final heading.
        self.tasks[2]=PoseTask(bx,by-.45,math.pi/2,tol=.025,yaw_tol=.045,v_max=.22,x_from_ball=True)
        self.tasks[3]=PushTask((c.goal_centre_x,c.top_y1+.3),c.top_y1-.7,.48)
    def command(self,s):
        vx,vy,w=super().command(s)
        if self.k==3:
            # Keep the initial push line while making lateral corrections up to first contact.
            if s.ball_y-s.y>.27 and abs(s.ball_x-s.x)<.24:
                vy=max(-.16,min(.16,2.4*(s.x-s.ball_x)))
            w=max(-1.,min(1.,w*1.35))
        return vx,vy,w

def make_driver(course,env_id):
    return Precision(course,env_id)
