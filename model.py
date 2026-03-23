import torch
import torch.nn as nn

from constants import NUM_CHANNELS, NUM_ACTIONS


class DQN(nn.Module):
    """CNN-based DQN for 2048."""

    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(NUM_CHANNELS, 128, kernel_size=2, padding=0),  # (128, 3, 3)
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=2, padding=0),           # (128, 2, 2)
            nn.ReLU(),
        )

        self.fc = nn.Sequential(
            nn.Linear(128 * 2 * 2, 256),
            nn.ReLU(),
            nn.Linear(256, NUM_ACTIONS),
        )

    def forward(self, x):
        """
        Args:
            x: (batch, NUM_CHANNELS, 4, 4)
        Returns:
            Q-values: (batch, NUM_ACTIONS)
        """
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)
