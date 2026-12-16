"""Optional release spacing for the hybrid policy. Uses Panda kinematics and predicted joints only."""
import numpy as np


def pose_and_jacobian(q):
    # Modified DH chain ending at the flange. World X is the long axis of the boxes.
    a = (0., 0., 0., .0825, -.0825, 0., .088)
    d = (.333, 0., .316, 0., .384, 0., .107)
    sa = (0., -1., 1., 1., -1., 1., 1.)
    tf = np.eye(4)
    origins, axes = [], []
    for i, (c, s) in enumerate(zip(np.cos(q), np.sin(q))):
        u, v = float(i == 0), sa[i]
        tf = tf @ np.array([[c,-s,0,a[i]], [s*u,c*u,-v,-d[i]*v],
                           [s*v,c*v,u,d[i]*u], [0,0,0,1]])
        origins.append(tf[:3,3])
        axes.append(tf[:3,2])
    return tf, np.vstack((np.cross(axes, tf[:3,3]-origins).T, np.array(axes).T))


def shift(q, dx):
    result = np.asarray(q, dtype=float).copy()
    for _ in range(3):
        _, jac = pose_and_jacobian(result)
        result += np.linalg.lstsq(jac, [dx/3,0,0,0,0,0], rcond=1e-4)[0]
    return result


def release_offset(destinations, tick):
    # Keep the first placement unchanged. Spread subsequent releases along the long axis.
    index, phase = divmod(tick, 540)
    if index >= len(destinations):
        return 0.
    rank = destinations[:index].count(destinations[index])
    distance = (0., -.048, .052)[rank]
    t = np.clip(min((phase-350)/65, (539-phase)/45), 0., 1.)
    return float(distance*t*t*(3-2*t))
