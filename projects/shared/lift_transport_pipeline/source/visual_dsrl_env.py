import json
import hashlib
import os
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnvWrapper

import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.obs_utils as ObsUtils
from env.gym_utils.wrapper.robomimic_image import RobomimicImageWrapper


class VisualActionChunkEnv(gym.Env):
    """Preserve visual observations while exposing a flat physical action chunk."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        env,
        cond_steps,
        act_steps,
        action_dim,
        max_episode_steps,
        reward_offset,
        rgb_shape,
        state_dim,
    ):
        super().__init__()
        self.env = env
        self.cond_steps = int(cond_steps)
        self.act_steps = int(act_steps)
        self.action_dim = int(action_dim)
        self.max_episode_steps = int(max_episode_steps)
        self.reward_offset = float(reward_offset)
        self.count = 0
        self.history = deque(maxlen=self.cond_steps)

        action_low = np.tile(np.asarray(env.action_space.low), self.act_steps)
        action_high = np.tile(np.asarray(env.action_space.high), self.act_steps)
        self.action_space = spaces.Box(
            low=action_low.astype(np.float32),
            high=action_high.astype(np.float32),
            dtype=np.float32,
        )
        self.observation_space = spaces.Dict(
            {
                "rgb": spaces.Box(
                    low=0.0,
                    high=255.0,
                    shape=(self.cond_steps,) + tuple(rgb_shape),
                    dtype=np.float32,
                ),
                "state": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(self.cond_steps, int(state_dim)),
                    dtype=np.float32,
                ),
            }
        )

    def _stack_observation(self):
        items = list(self.history)
        if not items:
            raise RuntimeError("Observation history is empty")
        while len(items) < self.cond_steps:
            items.insert(0, items[0])
        return {
            "rgb": np.stack([item["rgb"] for item in items], axis=0).astype(
                np.float32, copy=False
            ),
            "state": np.stack([item["state"] for item in items], axis=0).astype(
                np.float32, copy=False
            ),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = dict(options or {})
        if seed is not None:
            options["seed"] = seed
        observation = self.env.reset(options=options)
        self.history.clear()
        self.history.append(observation)
        self.count = 0
        state = np.asarray(self.env.env.env.sim.get_state().flatten(), dtype=np.float64)
        self.initial_state_sha256 = hashlib.sha256(state.tobytes()).hexdigest()
        return self._stack_observation(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(
            self.act_steps, self.action_dim
        )
        reward_total = 0.0
        terminated = False
        truncated = False
        info = {}
        success = False
        for atomic_action in action:
            observation, reward, done, info = self.env.step(atomic_action)
            self.history.append(observation)
            self.count += 1
            reward_total += float(reward) - self.reward_offset
            success = success or float(reward) > 0.0
            terminated = bool(done)
            truncated = self.count >= self.max_episode_steps
            if terminated or truncated:
                break
        info = dict(info)
        info["is_success"] = success
        info["episode_atomic_steps"] = self.count
        info["initial_state_sha256"] = self.initial_state_sha256
        return self._stack_observation(), reward_total, terminated, truncated, info

    def render(self):
        return self.env.render(mode="rgb_array")

    def close(self):
        self.env.close()


def make_visual_robomimic_env(cfg):
    os.environ.setdefault("MUJOCO_GL", "egl")
    low_dim_keys = list(cfg.env.low_dim_keys)
    image_keys = list(cfg.env.image_keys)
    ObsUtils.initialize_obs_modality_mapping_from_dict(
        {"low_dim": low_dim_keys, "rgb": image_keys}
    )
    with open(cfg.robomimic_env_cfg_path, "r", encoding="utf-8") as handle:
        env_meta = json.load(handle)
    env_meta["reward_shaping"] = False
    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta,
        render=False,
        render_offscreen=False,
        use_image_obs=True,
    )
    env.env.hard_reset = False
    image_env = RobomimicImageWrapper(
        env=env,
        shape_meta={
            "obs": {
                "rgb": {"shape": list(cfg.shape_meta.obs.rgb.shape)},
                "state": {"shape": list(cfg.shape_meta.obs.state.shape)},
            },
            "action": {"shape": list(cfg.shape_meta.action.shape)},
        },
        normalization_path=cfg.normalization_path,
        low_dim_keys=low_dim_keys,
        image_keys=image_keys,
    )
    return VisualActionChunkEnv(
        env=image_env,
        cond_steps=cfg.cond_steps,
        act_steps=cfg.act_steps,
        action_dim=cfg.action_dim,
        max_episode_steps=cfg.env.max_episode_steps,
        reward_offset=cfg.env.reward_offset,
        rgb_shape=cfg.shape_meta.obs.rgb.shape,
        state_dim=cfg.obs_dim,
    )


class EncodedVisualVecEnvWrapper(VecEnvWrapper):
    """Encode RGB centrally so replay buffers contain only frozen features."""

    def __init__(
        self,
        venv,
        visual_policy,
        encoded_dim,
        act_steps,
        action_dim,
        action_magnitude,
        action_input_mode="noise",
    ):
        observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(int(encoded_dim),),
            dtype=np.float32,
        )
        super().__init__(venv, observation_space=observation_space)
        self.visual_policy = visual_policy
        self.encoded_dim = int(encoded_dim)
        self.act_steps = int(act_steps)
        self.action_dim = int(action_dim)
        if action_input_mode not in {"noise", "physical"}:
            raise ValueError(
                f"action_input_mode must be 'noise' or 'physical', got {action_input_mode!r}"
            )
        self.action_input_mode = action_input_mode
        self.action_decode_count = 0
        self.last_forwarded_physical_actions = None
        self._encoded_obs = None
        self.action_space = spaces.Box(
            low=-float(action_magnitude),
            high=float(action_magnitude),
            shape=(self.act_steps * self.action_dim,),
            dtype=np.float32,
        )

    def _encode(self, observation):
        encoded = self.visual_policy.encode_observation(observation)
        if encoded.ndim != 2 or encoded.shape[1] != self.encoded_dim:
            raise RuntimeError(
                f"Encoded observation shape {encoded.shape}, expected [B,{self.encoded_dim}]"
            )
        if not np.isfinite(encoded).all():
            raise FloatingPointError("Non-finite encoded visual observation")
        return encoded

    def reset(self):
        self._encoded_obs = self._encode(self.venv.reset())
        return self._encoded_obs

    def step_async(self, actions):
        incoming = np.asarray(actions, dtype=np.float32).reshape(
            -1, self.act_steps * self.action_dim
        )
        if self.action_input_mode == "noise":
            noise = incoming.reshape(-1, self.act_steps, self.action_dim)
            physical_actions = self.visual_policy(
                self._encoded_obs, noise, return_numpy=True
            ).reshape(-1, self.act_steps * self.action_dim)
            self.action_decode_count += 1
        else:
            physical_actions = incoming
        if not np.isfinite(physical_actions).all():
            raise FloatingPointError("Non-finite physical action")
        self.last_forwarded_physical_actions = physical_actions.copy()
        self.venv.step_async(physical_actions)

    def step_physical(self, actions):
        """Execute already-decoded physical chunks for replay prefill."""
        self.venv.step_async(actions)
        return self.step_wait()

    def step_wait(self):
        observation, rewards, dones, infos = self.venv.step_wait()
        encoded = self._encode(observation)
        self._encoded_obs = encoded
        for info in infos:
            terminal = info.get("terminal_observation")
            if isinstance(terminal, dict):
                terminal_batch = {
                    key: np.expand_dims(value, axis=0) for key, value in terminal.items()
                }
                info["terminal_observation"] = self._encode(terminal_batch)[0]
        return encoded, rewards, dones, infos
