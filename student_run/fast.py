"""Speed scheduling for the unchanged reference actor. No course changes."""
import math
from pathlib import Path
import numpy as np
from k1_course.follower import CourseFollower, PathTask

class FastDriver(CourseFollower):
    def __init__(self,c,env_id):
        super().__init__(c)
        self.c=c
        self.peak=0.
        self.previous=0.
        self.env_id=env_id
        for task in self.tasks:
            if not isinstance(task,PathTask):
                continue
            for i,((x,y),v) in enumerate(zip(task.path,task.speeds)):
                # Preserve precision around the ball, after the lap and in turns.
                if abs(y)<=c.half_w and c.rough_x0-.5<=x<=c.rough_x1+.3:
                    task.speeds[i]=.82
                elif abs(x-c.L)<=c.half_w and c.stairs_y0-.6<=y<=c.stairs_y1+.3:
                    task.speeds[i]=.48
                elif abs(x)<=c.half_w and y>c.lap_end_y and v<=.31:
                    task.speeds[i]=.46
                elif v==.4:
                    task.speeds[i]=.62
                elif v>=.5 and y>c.lap_end_y:
                    task.speeds[i]=1.5
            # Brake before sharp bends. PathTask also looks 0.6 m ahead.
            tangent=np.unwrap(np.arctan2(*np.gradient(task.path,axis=0)[:,::-1].T))
            curvature=np.abs(np.gradient(tangent,task.ds))
            task.speeds[:]=np.minimum(task.speeds,np.maximum(.38,.96/np.maximum(.01,curvature)))

    def reset(self):
        super().reset()
        self.previous=0.

    def on_respawn(self):
        super().on_respawn()
        self.previous=0.

    def command(self,s):
        vx,vy,w=super().command(s)
        if self.k<len(self.tasks) and isinstance(self.tasks[self.k],PathTask):
            t=self.tasks[self.k]
            x,y=t.path[t.idx]
            lateral=-math.sin(s.yaw)*(x-s.x)+math.cos(s.yaw)*(y-s.y)
            if abs(w)<.7 and vx>.35:
                vy=float(np.clip(.8*lateral,-.19,.19))
            vx=min(vx,self.previous+1.6*s.dt)
        self.previous=vx
        self.peak=max(self.peak,vx)
        return vx,vy,w

def make_driver(course,env_id):
    return FastDriver(course,env_id)
