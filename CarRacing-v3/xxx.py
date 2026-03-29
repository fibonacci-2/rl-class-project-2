import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta
import cv2


# ──────────────────────────────────────────────────────────────
#  Environment wrappers
# ──────────────────────────────────────────────────────────────

class PreprocessWrapper(gym.ObservationWrapper):
    """Grayscale + crop bottom HUD + resize to 84x84."""
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(84, 84), dtype=np.float32
        )

    def observation(self, obs):
        obs = obs[:84, :, :]
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return gray.astype(np.float32) / 255.0


class FrameStackWrapper(gym.Wrapper):
    """Stack last n frames → (n, 84, 84)."""
    def __init__(self, env, n=4):
        super().__init__(env)
        self.n = n
        self.frames = np.zeros((n, 84, 84), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(n, 84, 84), dtype=np.float32
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for i in range(self.n):
            self.frames[i] = obs
        return self.frames.copy(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames = np.roll(self.frames, shift=-1, axis=0)
        self.frames[-1] = obs
        return self.frames.copy(), reward, terminated, truncated, info


def make_env(render_mode=None):
    """Create and wrap CarRacing environment."""
    env = gym.make(
        "CarRacing-v3",
        continuous=True,
        render_mode=render_mode,
        domain_randomize=True,
    )
    env = PreprocessWrapper(env)
    env = FrameStackWrapper(env, n=4)
    return env


# ──────────────────────────────────────────────────────────────
#  CNN feature extractor
# ──────────────────────────────────────────────────────────────

class CNNFeatureExtractor(nn.Module):
    def __init__(self, in_channels=4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, 84, 84)
            self._flat_size = self.conv(dummy).view(1, -1).shape[1]
        self.fc = nn.Sequential(nn.Linear(self._flat_size, 256), nn.ReLU())

    def forward(self, x):
        x = self.conv(x)
        return self.fc(x.view(x.size(0), -1))


# ──────────────────────────────────────────────────────────────
#  Actor-Critic with Beta policy
# ──────────────────────────────────────────────────────────────

class ActorCritic(nn.Module):
    def __init__(self, in_channels=4):
        super().__init__()
        self.features = CNNFeatureExtractor(in_channels)
        self.alpha_head = nn.Linear(256, 3)
        self.beta_head = nn.Linear(256, 3)
        self.value_head = nn.Linear(256, 1)

    def forward(self, x):
        feat = self.features(x)
        alpha = F.softplus(self.alpha_head(feat)) + 1.0
        beta = F.softplus(self.beta_head(feat)) + 1.0
        value = self.value_head(feat)
        return alpha, beta, value

    def get_dist(self, x):
        alpha, beta, value = self.forward(x)
        return Beta(alpha, beta), value

    def act_deterministic(self, x):
        alpha, beta, _ = self.forward(x)
        return alpha / (alpha + beta)

    def act_stochastic(self, x):
        dist, value = self.get_dist(x)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, value.squeeze(-1)

    def evaluate_actions(self, x, actions):
        dist, value = self.get_dist(x)
        actions = actions.clamp(1e-6, 1.0 - 1e-6)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, value.squeeze(-1)


# ──────────────────────────────────────────────────────────────
#  Agent class (evaluation interface)
# ──────────────────────────────────────────────────────────────

class xxxAgent(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.model = ActorCritic(in_channels=4)
        self._frame_buf = None

    def _preprocess_raw(self, obs):
        """Handle raw 96x96x3 observations with frame history."""
        gray = cv2.cvtColor(obs[:84, :, :], cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        frame = gray.astype(np.float32) / 255.0
        if self._frame_buf is None:
            self._frame_buf = np.stack([frame] * 4, axis=0)
        else:
            self._frame_buf = np.roll(self._frame_buf, shift=-1, axis=0)
            self._frame_buf[-1] = frame
        return self._frame_buf.copy()

    @torch.no_grad()
    def act(self, x, **kwargs):
        """Return continuous action [steer, gas, brake]."""
        if isinstance(x, np.ndarray) and x.ndim == 3 and x.shape[2] == 3:
            x = self._preprocess_raw(x)
        t = torch.from_numpy(np.asarray(x, dtype=np.float32)).unsqueeze(0)
        self.model.eval()
        a01 = self.model.act_deterministic(t).squeeze(0).cpu().numpy()
        steer = a01[0] * 2.0 - 1.0
        gas = a01[1]
        brake = a01[2]
        return np.array([steer, gas, brake], dtype=np.float32)

    def load_parameter(self, file, **kwargs):
        state = torch.load(file, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    def reset_frame_buffer(self):
        self._frame_buf = None
