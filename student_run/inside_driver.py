"""Short diagonal entry, ending before the full turn of the straight kick."""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from quick_goal import QuickGoal
from inside_skill import command_np

class Diagonal(QuickGoal):
    active=False
    def reset(self):
        super().reset()
        self.active=False
    def command(self,s):
        if not self.active and self.k==0 and 1.35<s.x<1.63 and 9.35<s.y<9.81:
            self.active=True
            self.t0=s.t
        if self.active:
            if s.y>=self.c.top_y1-.70 or s.t-self.t0>3.45 or s.lap_status!='running':
                self.active=False
                self.k=4
            else:
                return command_np(s.x,s.y,s.yaw,s.ball_y,s.t-self.t0)
        return super().command(s)

def make_driver(course,env_id):return Diagonal(course,env_id)
