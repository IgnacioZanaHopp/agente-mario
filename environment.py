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
    EARLY_DEATH_X_THRESHOLD,
    EARLY_DEATH_PENALTY_SCALE,
    EARLY_DEATH_STEPS,
    EARLY_PROGRESS_DEATH_PENALTY,
    ENV_NAME,
    FRAME_SIZE,
    FRAME_SKIP,
    FRAME_STACK,
    LATE_DEATH_X_THRESHOLD,
    LATE_PROGRESS_DEATH_RELIEF,
    LEVEL_COMPLETE_REWARD,
    LONG_STAGNATION_PENALTY,
    MILESTONE_INTERVAL,
    MILESTONE_REWARD,
    REPEATED_DEATH_PENALTY,
    REPEATED_DEATH_PENALTY_CAP,
    REPEATED_DEATH_ZONE_SIZE,
    SHORT_EPISODE_PENALTY,
    SHORT_EPISODE_STEPS,
    STAGNATION_LIMIT,
    STAGNATION_PENALTY,
    SUICIDAL_DEATH_PENALTY,
    SUICIDAL_DEATH_X_THRESHOLD,
    SURVIVAL_PROGRESS_WINDOW,
    SURVIVAL_REWARD,
    X_DELTA_LOG_WINDOW,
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
        self.recent_x_deltas = deque(maxlen=SURVIVAL_PROGRESS_WINDOW)
        self.x_delta_log_window = deque(maxlen=X_DELTA_LOG_WINDOW)
        self.death_zone_counts = {}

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
        self.recent_x_deltas.clear()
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

        if self.prev_x_pos is None:
            x_delta = 0
        else:
            x_delta = current_x - self.prev_x_pos

        self.prev_x_pos = current_x
        self.max_x_pos = max(self.max_x_pos, current_x)
        self.recent_x_deltas.append(x_delta)
        self.x_delta_log_window.append(x_delta)
        info["x_delta"] = x_delta

        milestone_reward = 0.0
        while self.max_x_pos >= self.next_milestone:
            milestone_reward += MILESTONE_REWARD
            self.next_milestone += MILESTONE_INTERVAL

        # Senal principal: premiar avance real, pero con peso bajo para que no
        # compense muertes evitables.
        positive_x_delta = max(0, x_delta)
        shaped_reward = X_POSITION_REWARD_SCALE * float(positive_x_delta)
        shaped_reward += milestone_reward

        # Supervivencia real: solo se premia cuando el agente sigue avanzando.
        recent_progress = sum(delta for delta in self.recent_x_deltas if delta > 0)
        survival_reward = 0.0
        if x_delta > 0 and recent_progress > 0:
            survival_reward = SURVIVAL_REWARD
            shaped_reward += survival_reward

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
        death_progress_adjustment = 0.0
        early_death_penalty = 0.0
        suicidal_death_penalty = 0.0
        repeated_death_penalty = 0.0
        short_episode_penalty = 0.0

        if done and completed:
            completion_reward = LEVEL_COMPLETE_REWARD
            shaped_reward += completion_reward

        # Morir temprano debe dominar sobre el reward de un avance corto.
        if done and not completed:
            shaped_reward += DEATH_PENALTY

            if self.max_x_pos < EARLY_DEATH_X_THRESHOLD:
                progress_gap = (
                    EARLY_DEATH_X_THRESHOLD - self.max_x_pos
                ) / float(EARLY_DEATH_X_THRESHOLD)
                death_progress_adjustment = (
                    EARLY_PROGRESS_DEATH_PENALTY * progress_gap
                )
            elif self.max_x_pos > LATE_DEATH_X_THRESHOLD:
                late_progress = min(
                    1.0,
                    (self.max_x_pos - LATE_DEATH_X_THRESHOLD) / 1000.0,
                )
                death_progress_adjustment = LATE_PROGRESS_DEATH_RELIEF * late_progress

            survival_ratio = min(1.0, self.episode_steps / float(EARLY_DEATH_STEPS))
            early_death_penalty = EARLY_DEATH_PENALTY_SCALE * (1.0 - survival_ratio)
            shaped_reward += death_progress_adjustment
            shaped_reward += early_death_penalty

            if self.max_x_pos < SUICIDAL_DEATH_X_THRESHOLD:
                suicidal_death_penalty = SUICIDAL_DEATH_PENALTY
                shaped_reward += suicidal_death_penalty

            death_zone = (
                self.max_x_pos // REPEATED_DEATH_ZONE_SIZE
            ) * REPEATED_DEATH_ZONE_SIZE
            death_count = self.death_zone_counts.get(death_zone, 0) + 1
            self.death_zone_counts[death_zone] = death_count
            repeated_death_penalty = max(
                REPEATED_DEATH_PENALTY_CAP,
                REPEATED_DEATH_PENALTY * float(death_count - 1),
            )
            shaped_reward += repeated_death_penalty
            info["death_zone"] = death_zone
            info["death_zone_count"] = death_count

            if self.episode_steps < SHORT_EPISODE_STEPS:
                short_episode_penalty = SHORT_EPISODE_PENALTY
                shaped_reward += short_episode_penalty

        info["milestone_reward"] = milestone_reward
        info["survival_reward"] = survival_reward
        info["completion_reward"] = completion_reward
        info["death_progress_adjustment"] = death_progress_adjustment
        info["early_death_penalty"] = early_death_penalty
        info["suicidal_death_penalty"] = suicidal_death_penalty
        info["repeated_death_penalty"] = repeated_death_penalty
        info["short_episode_penalty"] = short_episode_penalty
        info["max_x_pos"] = self.max_x_pos
        if self.x_delta_log_window:
            info["avg_x_delta_last_50_steps"] = float(
                sum(self.x_delta_log_window) / len(self.x_delta_log_window)
            )
        else:
            info["avg_x_delta_last_50_steps"] = 0.0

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
