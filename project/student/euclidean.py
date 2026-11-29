"""
Your policy. Fill in the TODOs, then train it by setting in student/project.yaml:

    policy:
      type: student/euclidean.py:EuclideanPolicy
      # any other setting here (e.g. hidden: [256, 256]) is passed to __init__ below

and running `python scripts/train.py`. The run, evaluation and report scripts then use it like any other
policy. student/example_policy.py is a complete (simple) one to compare with, and the guide's
"Your policy's interface" section lists every input and output feature.
"""
import numpy as np
import torch
from torch import nn

from rbylearn.learning.policies import feature_slices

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

        # Each action is [x, y, z, qw, qx, qy, qz, gripper].
        if output_dim != self.chunk_size * 8:
            raise ValueError("EuclideanPolicy expects one 7D pose plus gripper per action")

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

        chunk = action.reshape(self.chunk_size, 8)
        quaternion = chunk[:, 3:7] # [w, x, y, z]

        norm = quaternion.norm(dim=-1, keepdim=True)
        identity = torch.zeros_like(quaternion)
        identity[:, 0] = 1.0
        chunk[:, 3:7] = torch.where(norm > 1e-8, quaternion / norm, identity)
        
        return chunk.reshape(-1).cpu().numpy()
