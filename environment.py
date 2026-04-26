from collections import deque

import cv2
import gym
import gym_super_mario_bros
import numpy as np
from gym import spaces
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

from config import (
    DEATH_PENALTY,
    EARLY_DEATH_PENALTY_SCALE,
    EARLY_DEATH_STEPS,
    ENV_NAME,
    FRAME_SIZE,
    FRAME_SKIP,
    FRAME_STACK,
    LEVEL_COMPLETE_REWARD,
    LONG_STAGNATION_PENALTY,
    MILESTONE_INTERVAL,
    MILESTONE_REWARD,
    SHORT_EPISODE_PENALTY,
    SHORT_EPISODE_STEPS,
    STAGNATION_LIMIT,
    STAGNATION_PENALTY,
    SURVIVAL_REWARD,
    X_POSITION_REWARD_SCALE,
)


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
        self.next_milestone = MILESTONE_INTERVAL
        self.episode_steps = 0
        self.stagnation_steps = 0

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
        self.next_milestone = MILESTONE_INTERVAL
        self.episode_steps = 0
        self.stagnation_steps = 0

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

        return self._get_stacked_state(), shaped_reward, done, info

    def _shape_reward(self, raw_reward, done, info):
        current_x = int(info.get("x_pos", 0))
        completed = bool(info.get("flag_get", False))

        if self.prev_x_pos is None:
            x_delta = 0
        else:
            x_delta = current_x - self.prev_x_pos

        self.prev_x_pos = current_x
        self.max_x_pos = max(self.max_x_pos, current_x)
        info["x_delta"] = x_delta

        milestone_reward = 0.0
        while self.max_x_pos >= self.next_milestone:
            milestone_reward += MILESTONE_REWARD
            self.next_milestone += MILESTONE_INTERVAL

        # Senal principal: premiar avance real en x_position con escala moderada.
        shaped_reward = X_POSITION_REWARD_SCALE * float(x_delta)
        shaped_reward += milestone_reward
        shaped_reward += SURVIVAL_REWARD

        # Penaliza acciones que no producen avance para evitar politicas estaticas.
        if x_delta <= 0:
            self.stagnation_steps += 1
            shaped_reward += STAGNATION_PENALTY
        else:
            self.stagnation_steps = 0

        # Penalizacion adicional si el agente queda mucho tiempo sin avanzar.
        if self.stagnation_steps >= STAGNATION_LIMIT:
            shaped_reward += LONG_STAGNATION_PENALTY

        completion_reward = 0.0
        early_death_penalty = 0.0
        short_episode_penalty = 0.0

        if done and completed:
            completion_reward = LEVEL_COMPLETE_REWARD
            shaped_reward += completion_reward

        # Morir temprano debe dominar sobre el reward de un avance corto.
        if done and not completed:
            survival_ratio = min(1.0, self.episode_steps / float(EARLY_DEATH_STEPS))
            early_death_penalty = EARLY_DEATH_PENALTY_SCALE * (1.0 - survival_ratio)
            shaped_reward += DEATH_PENALTY
            shaped_reward += early_death_penalty

            if self.episode_steps < SHORT_EPISODE_STEPS:
                short_episode_penalty = SHORT_EPISODE_PENALTY
                shaped_reward += short_episode_penalty

        info["milestone_reward"] = milestone_reward
        info["completion_reward"] = completion_reward
        info["early_death_penalty"] = early_death_penalty
        info["short_episode_penalty"] = short_episode_penalty
        info["max_x_pos"] = self.max_x_pos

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
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = MarioPreprocessWrapper(env, render=render)
    return env
