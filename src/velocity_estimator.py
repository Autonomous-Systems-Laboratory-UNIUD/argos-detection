import numpy as np


def seed_velocity(history):
    """
    Estimate initial velocity (px/s) using least-squares regression
    over buffered detections.

    Each history entry contains:
        (timestamp, x, y)
    """
    if len(history) < 2:
        return 0.0, 0.0

    t = np.array([h[0] for h in history], dtype=np.float64)
    t = t - t[0]

    if t[-1] < 1e-3:
        return 0.0, 0.0

    x = np.array([h[1] for h in history], dtype=np.float64)
    y = np.array([h[2] for h in history], dtype=np.float64)

    A = np.vstack([t, np.ones_like(t)]).T

    vx = float(np.linalg.lstsq(A, x, rcond=None)[0][0])
    vy = float(np.linalg.lstsq(A, y, rcond=None)[0][0])

    return vx, vy
