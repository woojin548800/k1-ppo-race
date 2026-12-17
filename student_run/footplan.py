"""Use half-cycle symmetry to move touchdown away from the hurdle edge."""
import numpy as np
import torch as T

def phase_shift(phase,distance,gain,aim,rate):
    # A half-cycle exchanges left and right. Wrap to the shorter correction.
    error=(aim-phase-rate*distance+.25)%.5-.25
    if T.is_tensor(phase):
        return (gain*error).clamp(-.008,.008)*((distance>.24)&(distance<1.48))
    return np.clip(gain*error,-.008,.008)*((distance>.24)&(distance<1.48))

def slow_zone(x,y,bend,cap,onset,speed):
    active=bend&(x>8.40)&(y>=onset)&(y<=.9)
    return np.where(active,np.minimum(speed,cap),cap)
