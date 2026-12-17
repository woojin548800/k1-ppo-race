import torch as T
def rotate(q,v,heading,lateral):
    # Express free-joint orientation and world velocity relative to route tangent.
    x=q.clone()
    y=v.clone()
    a,b,c,d=q[:,3:7].unbind(1)
    w=(heading/2).cos()
    z=(heading/2).sin()
    x[:,3:7]=T.stack([w*a+z*d,w*b+z*c,w*c-z*b,w*d-z*a],1)
    x[:,1]=lateral
    cs,sn=heading.cos(),heading.sin()
    y[:,0]=v[:,0]*cs+v[:,1]*sn
    y[:,1]=-v[:,0]*sn+v[:,1]*cs
    return x,y

def turn_features(p,q,v,prev,phase,cmd,age,heading,rate):
    x,y=rotate(q,v,heading,0.)
    cue=q.new_zeros(len(q),12)
    cue[:,0]=.23*rate*(1-2*(phase>=.5).float())
    return p.features(x,y,prev,phase,cmd,age,cue)
