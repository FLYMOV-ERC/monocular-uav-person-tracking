import numpy as np

class ObjectSimulator:
    def __init__(self, initial_state: np.array, height: float, dt: float):
        self.state = initial_state
        self.height = height
        self.dt = dt

    def update(self):
        F = np.array([[1.0, 0.0, self.dt, 0.0],
                      [0.0, 1.0, 0.0, self.dt],
                      [0.0, 0.0, 1.0, 0.0],
                      [0.0, 0.0, 0.0, 1.0]])
        self.state = F @ self.state
        return self.state
    
    def get_position_3d(self):
        return np.array([self.state[0], self.state[1], self.height / 2.0])