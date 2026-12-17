import torch as T
def condition(obs,second,remain):
    obs['obs']=T.cat([obs['obs'],second.float()[:,None],remain[:,None].clamp(-1,3)],1)
    return obs

def adjust(a):
    return .38*T.tanh(a[:,19])
