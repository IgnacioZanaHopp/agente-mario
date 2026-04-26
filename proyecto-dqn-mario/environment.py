from collections import deque

import cv2
import gym
import gym_super_mario_bros
import numpy as np
from gym import spaces
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

from config import ENV_NAME, FRAME_SIZE, FRAME_SKIP, FRAME_STACK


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

        processed = self._preprocess_frame(state)
        self.frames.append(processed)

        return self._get_stacked_state(), total_reward, done, info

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
