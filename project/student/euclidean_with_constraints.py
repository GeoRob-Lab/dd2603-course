"""
Your policy. Fill in the TODOs, then train it by setting in student/project.yaml:

    policy:
      type: student/euclidean.py:EuclideanPolicy
      # any other setting here (e.g. hidden: [256, 256]) is passed to __init__ below

and running `python scripts/train.py`. The run, evaluation and report scripts then use it like any other
policy. student/example_policy.py is a complete (simple) one to compare with, and the guide's
    "Your policy's interface" section lists every input and output feature.
"""
import sys

import numpy as np
import torch
from torch import nn

from rbylearn.learning.policies import feature_slices
from rbylearn.utils.geometry import matrix_to_quat, quat_to_matrix, so3_exp, so3_log

# =============================================================================
# MODIFIED: pose-command step clip (same as example_policy; run_policy only clips velocity)
# in run_policy clips velocity: |v|<=0.3 m/s, |w|<=60 deg/s, * speed 0.7, over dt=0.05 s → 1.05 cm and 2.1 deg
# 
# The problem is that if the network outputs a target pose and predicts a point far from the current hand (for 
# example, due to insufficient training or encountering an unseen image), the robotic arm will report safety 
# violations and refuse to move. Therefore, the purpose of the added code is to add safety limits equivalent to
# those for velocity-based actions to pose-based actions, so that the hand can move no farther than this in 
# each control cycle: set Maximum displacement/rotation per cycle.
# =============================================================================

_POLICY_DT = 0.05
_SPEED = 0.7
_MAX_EE_STEP = 0.3 * _SPEED * _POLICY_DT              # 1.05 cm
_MAX_EE_ROT = np.deg2rad(60.0) * _SPEED * _POLICY_DT  # 2.1 deg

# Get the current position and orientation of the hand
def _current_left_T(): 
    """4x4 left-hand pose from PolicyController.control_law (local name obs / current)."""
    frame = sys._getframe(1)
    for _ in range(30):
        if frame is None:
            break
        for key in ("obs", "current"):
            obj = frame.f_locals.get(key)
            if obj is None or not hasattr(obj, "ee_poses"):
                continue
            T = np.asarray(obj.ee_poses.get("left")) if isinstance(getattr(obj, "ee_poses", None), dict) else None
            if T is not None and T.shape == (4, 4):
                return T
        frame = frame.f_back
    return None

# constraints
def _cap_pose_command(xyz, quat, T_now, max_step, max_rot):
    """Move from the current hand toward (xyz, quat) by at most max_step (m) and max_rot (rad)."""
    p_now, R_now = T_now[:3, 3], T_now[:3, :3]
    delta = xyz - p_now # displacement vector (target relative to the current) 
    dist = np.linalg.norm(delta)
    if dist > max_step:
        xyz = p_now + delta * (max_step / dist)
        
    R_to = quat_to_matrix(quat)
    w = so3_log(R_now.T @ R_to) # rotation vector
    angle = np.linalg.norm(w) # rotation angle
    if angle > max_rot:
        R_to = R_now @ so3_exp(w * (max_rot / angle))
        quat = matrix_to_quat(R_to)
    else:
        quat = matrix_to_quat(R_to)
    n = np.linalg.norm(quat)
    quat = quat / n if n > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0])
    return xyz, quat

class EuclideanPolicy(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden=(64, 64), embedding_noise = 0.1, features=None):
        """
        Description
        -----------
        Build your networks here.

        Parameters
        ----------
        input_dim : int
            The size of the input vector x (the input_features of student/project.yaml, side by side).
        output_dim : int
            The size of the output vector y (chunk_size actions, each the output_features side by side).
        features : dict, optional
            Where each feature sits in x and y, e.g.
            {"inputs": {"left.ee.pose": [7], "container.embedding": [6]},  # [1027] with embedding_dim: null
             "outputs": {"left.commands.arm.ee.pose": [7], "left.commands.gripper": [1]}, "chunk_size": 1}.
            feature_slices(features)["left.ee.pose"] is that feature's slice of x, so
            x[..., s][..., 3:7] is the hand's unit quaternion.
        """
        super().__init__()
        self.output_dim = output_dim
        self.chunk_size = features["chunk_size"] if features else 1
        self.integration_steps = 20
        self.slices = feature_slices(features) if features else {}
        self.embedding_noise = embedding_noise
        if output_dim % self.chunk_size != 0:
            raise ValueError(f"output_dim {output_dim} is not divisible by chunk_size {self.chunk_size}")
        self.action_dim = output_dim // self.chunk_size
        # Pose commands are 7D (xyz + quaternion); velocity commands are 6D. Gripper is optional extra 1D.
        names = list(features["outputs"]) if features and "outputs" in features else []
        self._pose_in_action = any(n.endswith("commands.arm.ee.pose") for n in names)

        size = [input_dim + output_dim + 1, *hidden]
        layers = []

        for i, j in zip(size[:-1], size[1:]):
            layers.extend([nn.Linear(i, j), nn.ReLU()])

        layers.append(nn.Linear(size[-1], output_dim))
        self.net = nn.Sequential(*layers)


    def forward(self, observation, noisy_action, flow_time):
        inputs = torch.cat([observation, noisy_action, flow_time], dim=-1)
        return self.net(inputs)

        

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Description
        -----------
        The loss of a training batch, which training minimizes.

        Parameters
        ----------
        x : torch.Tensor
            The inputs, of shape (B, input_dim).
        y : torch.Tensor
            The demonstrated outputs, of shape (B, output_dim).

        Returns
        -------
        torch.Tensor
            The loss, a scalar.
        """
        noise = torch.randn_like(y)
        flow_time = torch.rand(y.shape[0], 1, dtype=y.dtype, device=y.device)
        x_t = (1 - flow_time) * noise + flow_time * y
        dx_dt = y - noise

        predicted_vector = self(x, x_t, flow_time)
        return nn.functional.mse_loss(predicted_vector, dx_dt)

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Description
        -----------
        The output for one input, on the robot (every dt seconds).

        Parameters
        ----------
        x : np.ndarray
            One input vector, of shape (input_dim,).

        Returns
        -------
        np.ndarray
            The output vector, of shape (output_dim,).
        """
        parameter = next(self.parameters())
        observation = torch.as_tensor(x, dtype=parameter.dtype, device=parameter.device).unsqueeze(0)
        action = torch.randn(1, self.output_dim, dtype=parameter.dtype, device=parameter.device)

        dt = 1.0 / self.integration_steps
        for step in range(self.integration_steps):
            flow_time = torch.full((1, 1), step*dt, dtype=parameter.dtype, device=parameter.device)

            flow_vector = self(observation, action, flow_time)
            action = action + flow_vector * dt

        chunk = action.reshape(self.chunk_size, self.action_dim)
        if self._pose_in_action:
            quaternion = chunk[:, 3:7]  # [w, x, y, z]
            norm = quaternion.norm(dim=-1, keepdim=True)
            identity = torch.zeros_like(quaternion)
            identity[:, 0] = 1.0
            chunk[:, 3:7] = torch.where(norm > 1e-8, quaternion / norm, identity)

        y = chunk.reshape(-1).cpu().numpy()
        # ----- MODIFIED: clip pose commands to one velocity-sized step -----
        if not self._pose_in_action:
            return y
        
        T_now = _current_left_T()
        if T_now is None:
            return y
        out = y.reshape(self.chunk_size, self.action_dim)
        for i in range(self.chunk_size):
            out[i, :3], out[i, 3:7] = _cap_pose_command(
                out[i, :3], out[i, 3:7], T_now, _MAX_EE_STEP, _MAX_EE_ROT)
            # Take the current postion as the starting point for the next step.
            T_now = np.eye(4)
            T_now[:3, 3] = out[i, :3]
            T_now[:3, :3] = quat_to_matrix(out[i, 3:7])
        return out.reshape(-1)  
