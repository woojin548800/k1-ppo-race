def danger(q,v):
    # sin²(tilt/2) from the torso quaternion. The height term anticipates a sinking pelvis.
    lean=(q[:,4:6]**2).sum(1)
    low=(.69-q[:,2]+.075*(-v[:,2]).clamp(0,1)).relu()
    return (5*low+5*(lean-.024).relu()).clamp(0,1)
