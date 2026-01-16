# dataloader/flexible_voxel.py
import numpy as np
import torch

# how large or small each voxel should be during each training iteration
class FlexibleVoxelizer:
    """
    Jitter voxel sizes per sample/per iteration.
    vx, vy, vz are the *base* voxel sizes used by Cylinder3D.
    gamma controls the jitter magnitude: li' = li * (1 + U[-gamma, gamma]).
    prob controls how often to apply FV (e.g., 1.0 during training).
    """
    def __init__(self, vx: float, vy: float, vz: float, gamma: float = 0.03, prob: float = 1.0, per_axis: bool = True):
        self.vx, self.vy, self.vz = vx, vy, vz
        self.gamma = float(gamma)
        self.prob = float(prob)
        # per_axis: if True, each axis is jittered separately; if False, all three axes share the same random factor.
        self.per_axis = bool(per_axis)
    #The flag is_train controls whether to apply randomness — usually you only want it during training, not validation or testing.
    def jitter(self, is_train: bool = True):
        if (not is_train) or self.gamma <= 0 or np.random.rand() > self.prob:
            return self.vx, self.vy, self.vz, (0.0, 0.0, 0.0)

        if self.per_axis:
            dx = np.random.uniform(-self.gamma, self.gamma)
            dy = np.random.uniform(-self.gamma, self.gamma)
            dz = np.random.uniform(-self.gamma, self.gamma)
        else:
            d = np.random.uniform(-self.gamma, self.gamma)
            dx = dy = dz = d

        return self.vx * (1.0 + dx), self.vy * (1.0 + dy), self.vz * (1.0 + dz), (dx, dy, dz)
