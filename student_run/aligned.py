"""Compensate the lateral bias during the final approach to the ball."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from precision import Precision
from k1_course.follower import PoseTask,PushTask

class Aligned(Precision):
    offset=.032
    def __init__(self,c,i):
        super().__init__(c,i)
        bx,by=c.ball_pos[:2]
        self.tasks[2]=PoseTask(bx+self.offset,by-.45,math.pi/2,tol=.024,yaw_tol=.045,v_max=.22)
        self.tasks[3]=PushTask((c.goal_centre_x,c.top_y1+.3),c.top_y1-.7,.6)
    def command(self,s):
        vx,vy,w=super().command(s)
        if self.k==3 and s.ball_y-s.y>.14 and abs(s.ball_x-s.x)<.24:
            vy=max(-.18,min(.18,2.6*(s.x-s.ball_x-self.offset)))
        return vx,vy,w
def make_driver(course,env_id):
    return Aligned(course,env_id)
