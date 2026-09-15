"""Ground-truth target generator.

Propagates a target with exactly the constant-velocity model the EKF assumes
(Eq. 6.2 without the process noise), so the filter's error can be attributed to
the measurement chain rather than to a model mismatch.
"""

from __future__ import annotations

import numpy as np


class ObjectSimulator:
    """A point target moving at constant velocity on a horizontal plane.

    Parameters
    ----------
    initial_state:
        ``[x, y, vx, vy]``; positions in metres, velocities in m/s.
    height:
        Height of the target (a cylinder) in metres.  ``get_position_3d``
        returns its mid-height point, which is what the simulated detector's
        box centre corresponds to.
    dt:
        Integration step, seconds.
    """

    def __init__(self, initial_state: np.ndarray, height: float, dt: float):
        self.state = np.asarray(initial_state, dtype=float).reshape(4)
        self.height = float(height)
        self.dt = float(dt)

    def update(self) -> np.ndarray:
        """Advance one step and return the new state."""
        dt = self.dt
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        self.state = F @ self.state
        return self.state

    def get_position_3d(self) -> np.ndarray:
        """Mid-height point of the target, ``[x, y, height / 2]``."""
        return np.array([self.state[0], self.state[1], self.height / 2.0])
