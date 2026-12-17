"""Keep the baseline approach and gait timing through all low hurdles."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from center import Center
from k1_course.follower import CourseFollower

class Reliable(Center):
    def __init__(self,c,i):
        super().__init__(c,i)
        self.tasks[-1]=CourseFollower(c).tasks[-1]
        path=self.tasks[-1]
        y=path.path[:,1]
        path.speeds[(y<min(c.low_hurdles)-.95)&(y>c.lap_end_y)]=1.1
    def command(self,s):
        if self.k==len(self.tasks)-1 and s.y>=min(self.c.low_hurdles)-.95:
            vx,vy,w=CourseFollower.command(self,s)
            self.previous=vx
            return vx,vy,w
        return super().command(s)
def make_driver(course,env_id):
    return Reliable(course,env_id)
