from collections import deque

import cv2
import gym
import gym_super_mario_bros
import numpy as np
from gym import spaces
from gym_super_mario_bros.actions import RIGHT_ONLY
from nes_py.wrappers import JoypadSpace

from config import (
    DEATH_PENALTY,
    ENV_NAME,
    FRAME_SIZE,
    FRAME_SKIP,
    FRAME_STACK,
    LEVEL_COMPLETE_REWARD,
    REWARD_NORMALIZATION_SCALE,
    STEP_PENALTY,
    X_DELTA_LOG_WINDOW,
    X_POSITION_REWARD_SCALE,
)


def compute_global_progress_reward(best_x_ever_seen, current_x, reward_scale):
    global_x_delta = max(0, current_x - best_x_ever_seen)
    return global_x_delta, reward_scale * float(global_x_delta)


class MarioPreprocessWrapper(gym.Wrapper):
    """
    Wrapper compatible con la API antigua de gym.

    Convierte cada frame a gris, lo redimensiona a 84x84 y apila los
    ultimos 4 frames. El estado final queda con forma (4, 84, 84), lista
    para entrar a una CNN de PyTorch.
    """

    def __init__(self, env, frame_size=FRAME_SIZE, frame_stack=FRAME_STACK,
                 frame_skip=FRAME_SKIP, render=False):
        super().__init__(env)
        self.frame_size = frame_size
        self.frame_stack = frame_stack
        self.frame_skip = frame_skip
        self.render_enabled = render
        self.frames = deque(maxlen=frame_stack)
        self.prev_x_pos = None
        self.max_x_pos = 0
        self.best_x_ever_seen = 0
        self.global_max_updates_this_episode = 0
        self.episode_steps = 0
        self.x_delta_log_window = deque(maxlen=X_DELTA_LOG_WINDOW)

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(frame_stack, frame_size, frame_size),
            dtype=np.float32,
        )

    def reset(self):
        state = self.env.reset()
        processed = self._preprocess_frame(state)

        self.frames.clear()
        for _ in range(self.frame_stack):
            self.frames.append(processed)

        # Reinicia el estado usado por reward shaping en cada episodio.
        self.prev_x_pos = None
        self.max_x_pos = 0
        self.global_max_updates_this_episode = 0
        self.episode_steps = 0
        self.x_delta_log_window.clear()

        return self._get_stacked_state()

    def step(self, action):
        total_reward = 0.0
        done = False
        info = {}
        state = None

        # Repite la accion algunos frames para bajar costo computacional.
        for _ in range(self.frame_skip):
            state, reward, done, info = self.env.step(action)
            total_reward += reward

            if self.render_enabled:
                self.env.render()

            if done:
                break

        self.episode_steps += 1
        shaped_reward = self._shape_reward(total_reward, done, info)
        processed = self._preprocess_frame(state)
        self.frames.append(processed)

        # Conserva informacion util para analisis y logging.
        info["raw_reward"] = total_reward
        info["shaped_reward"] = shaped_reward
        info["episode_steps"] = self.episode_steps
        info["died"] = bool(done and not info.get("flag_get", False))
        info["survival_time"] = self.episode_steps
        info["death_position"] = int(info.get("x_pos", 0)) if info["died"] else 0

        return self._get_stacked_state(), shaped_reward, done, info

    def _shape_reward(self, raw_reward, done, info):
        current_x = int(info.get("x_pos", 0))
        completed = bool(info.get("flag_get", False))
        died = bool(done and not completed)

        if self.prev_x_pos is None:
            x_delta = 0
        else:
            x_delta = current_x - self.prev_x_pos

        self.prev_x_pos = current_x
        self.max_x_pos = max(self.max_x_pos, current_x)
        global_x_delta, _global_progress_reward = compute_global_progress_reward(
            self.best_x_ever_seen,
            current_x,
            X_POSITION_REWARD_SCALE,
        )
        local_delta = max(0, x_delta)
        progress_reward = (
            0.05 * float(local_delta)
            + X_POSITION_REWARD_SCALE * float(global_x_delta)
        )
        if global_x_delta > 0:
            self.global_max_updates_this_episode += 1
        self.best_x_ever_seen = max(self.best_x_ever_seen, current_x)
        self.x_delta_log_window.append(x_delta)
        info["x_delta"] = x_delta
        info["local_delta"] = local_delta
        info["global_x_delta"] = global_x_delta

        completion_reward = LEVEL_COMPLETE_REWARD if completed else 0.0
        death_penalty = DEATH_PENALTY if died else 0.0

        shaped_reward = (
            progress_reward
            + completion_reward
            + death_penalty
            + STEP_PENALTY
        )
        shaped_reward /= REWARD_NORMALIZATION_SCALE

        info["milestone_reward"] = 0.0
        info["key_zone_reward"] = 0.0
        info["survival_reward"] = 0.0
        info["completion_reward"] = completion_reward
        info["death_penalty"] = death_penalty
        info["progress_reward"] = progress_reward
        info["stagnation_steps"] = 0
        info["recent_avg_x_delta"] = 0.0
        info["x_position"] = current_x
        info["max_x_pos"] = self.max_x_pos
        info["best_x_ever_seen"] = self.best_x_ever_seen
        info["global_max_updates_episode"] = self.global_max_updates_this_episode
        if self.x_delta_log_window:
            avg_x_delta_recent_steps = float(
                sum(self.x_delta_log_window) / len(self.x_delta_log_window)
            )
        else:
            avg_x_delta_recent_steps = 0.0

        info["avg_x_delta_recent_steps"] = avg_x_delta_recent_steps
        # Backward-compatible alias for older analysis CSVs/scripts.
        info["avg_x_delta_last_50_steps"] = avg_x_delta_recent_steps

        return shaped_reward

    def _preprocess_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(
            gray,
            (self.frame_size, self.frame_size),
            interpolation=cv2.INTER_AREA,
        )
        return resized.astype(np.float32) / 255.0

    def _get_stacked_state(self):
        return np.stack(self.frames, axis=0).astype(np.float32)


def make_mario_env(render=False):
    """
    Crea el entorno de Mario con acciones discretas simples.

    render=False sirve para entrenar en modo headless.
    render=True muestra la ventana del emulador.
    """
    env = gym_super_mario_bros.make(ENV_NAME)
    env = JoypadSpace(env, RIGHT_ONLY)
    env = MarioPreprocessWrapper(env, render=render)
    return env
