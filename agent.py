from collections import deque
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config import (
    BATCH_SIZE,
    DEVICE,
    EPSILON_DECAY_EPISODES,
    EPSILON_END,
    EPSILON_START,
    GAMMA,
    LEARNING_RATE,
    REPLAY_BUFFER_SIZE,
    SUCCESS_REPLAY_MAX_RATIO,
    TARGET_UPDATE_FREQ,
)


class ReplayBuffer:
    def __init__(
        self,
        capacity=REPLAY_BUFFER_SIZE,
        max_success_ratio=SUCCESS_REPLAY_MAX_RATIO,
    ):
        self.capacity = capacity
        self.max_success_ratio = max_success_ratio
        self.buffer = deque()
        self.success_episode_by_entry = deque()
        self.transition_counts_by_key = {}
        self.success_transition_counts_by_key = {}
        self.success_episode_transition_counts = {}

    def push(self, state, action, reward, next_state, done):
        transition = (state, action, reward, next_state, done)
        self.add(transition)

    def add(self, transition, success_episode=None):
        if len(self.buffer) == self.capacity:
            old_transition = self.buffer.popleft()
            old_success_episode = self.success_episode_by_entry.popleft()
            self._forget_transition(old_transition, old_success_episode)

        if success_episode is not None and not self._can_add_success_transition():
            success_episode = None

        self.buffer.append(transition)
        self.success_episode_by_entry.append(success_episode)
        key = self._transition_key(transition)
        self.transition_counts_by_key[key] = (
            self.transition_counts_by_key.get(key, 0) + 1
        )
        if success_episode is not None:
            self._mark_success_key(success_episode, key)

    def add_episode(self, transitions, repeat=3, success_episode=None):
        repeat = max(1, min(int(repeat), 5))
        for _ in range(repeat):
            for transition in transitions:
                if (
                    success_episode is not None
                    and not self._can_add_success_transition()
                ):
                    return
                self.add(transition, success_episode=success_episode)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buffer)

    def mark_success_episode(self, episode, transitions):
        marked_count = 0
        remaining_success_slots = self._remaining_success_slots()
        if remaining_success_slots <= 0:
            return marked_count

        success_keys = {self._transition_key(transition) for transition in transitions}

        for index, transition in enumerate(self.buffer):
            if marked_count >= remaining_success_slots:
                break

            key = self._transition_key(transition)
            if (
                key not in success_keys
                or self.success_episode_by_entry[index] is not None
            ):
                continue

            self.success_episode_by_entry[index] = episode
            self._mark_success_key(episode, key)
            marked_count += 1

        return marked_count

    def success_stats(self):
        buffer_size = len(self.buffer)
        success_transitions = self._success_transition_count()
        success_ratio = success_transitions / buffer_size if buffer_size else 0.0
        return {
            "total_transitions": buffer_size,
            "success_transitions": success_transitions,
            "success_ratio": success_ratio,
            "success_episodes_in_buffer": len(
                self.success_episode_transition_counts
            ),
            "success_transitions_in_buffer": success_transitions,
            "success_ratio_in_buffer": success_ratio,
        }

    def _success_transition_count(self):
        return sum(
            1 for episode in self.success_episode_by_entry if episode is not None
        )

    def _remaining_success_slots(self):
        max_success_transitions = int(self.max_success_ratio * len(self.buffer))
        return max(0, max_success_transitions - self._success_transition_count())

    def _can_add_success_transition(self):
        total_transitions = len(self.buffer)
        success_transitions = self._success_transition_count()

        if total_transitions <= 0:
            return False

        current_ratio = success_transitions / total_transitions
        if current_ratio >= self.max_success_ratio:
            return False

        projected_ratio = (success_transitions + 1) / (total_transitions + 1)
        return projected_ratio <= self.max_success_ratio

    def _forget_transition(self, transition, success_episode=None):
        key = self._transition_key(transition)
        remaining_transitions = self.transition_counts_by_key.get(key, 0) - 1
        if remaining_transitions > 0:
            self.transition_counts_by_key[key] = remaining_transitions
        else:
            self.transition_counts_by_key.pop(key, None)

        if success_episode is None:
            return

        remaining_success = self.success_transition_counts_by_key.get(key, 0) - 1
        if remaining_success > 0:
            self.success_transition_counts_by_key[key] = remaining_success
        else:
            self.success_transition_counts_by_key.pop(key, None)

        remaining_episode_success = (
            self.success_episode_transition_counts.get(success_episode, 0) - 1
        )
        if remaining_episode_success > 0:
            self.success_episode_transition_counts[success_episode] = (
                remaining_episode_success
            )
        else:
            self.success_episode_transition_counts.pop(success_episode, None)

    def _mark_success_key(self, episode, key):
        self.success_transition_counts_by_key[key] = (
            self.success_transition_counts_by_key.get(key, 0) + 1
        )
        self.success_episode_transition_counts[episode] = (
            self.success_episode_transition_counts.get(episode, 0) + 1
        )

    def _transition_key(self, transition):
        state, action, reward, next_state, done = transition
        return (id(state), action, float(reward), id(next_state), bool(done))


class DQNNetwork(nn.Module):
    def __init__(self, input_channels, num_actions):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class DQNAgent:
    def __init__(
        self,
        state_shape,
        num_actions,
        device=DEVICE,
        learning_rate=LEARNING_RATE,
        gamma=GAMMA,
        batch_size=BATCH_SIZE,
    ):
        self.device = torch.device(device)
        self.num_actions = num_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon = EPSILON_START
        self.epsilon_min = EPSILON_END
        self.epsilon_decay_episodes = EPSILON_DECAY_EPISODES
        self.train_steps = 0

        input_channels = state_shape[0]
        self.policy_net = DQNNetwork(input_channels, num_actions).to(self.device)
        self.target_net = DQNNetwork(input_channels, num_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.replay_buffer = ReplayBuffer()
        self.loss_fn = nn.SmoothL1Loss()
        self.loss_history = deque(maxlen=100)
        self.last_train_diagnostics = {
            "loss": 0.0,
            "loss_ma_100": 0.0,
            "mean_q": 0.0,
            "mean_abs_q": 0.0,
        }

    def select_action(self, state, training=True):
        if training and random.random() < self.epsilon:
            return random.randrange(self.num_actions)

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
            return int(torch.argmax(q_values, dim=1).item())

    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        mean_q = float(current_q.detach().mean().item())
        mean_abs_q = float(current_q.detach().abs().mean().item())

        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + (1.0 - dones) * self.gamma * next_q

        loss = self.loss_fn(current_q, target_q)
        loss_value = float(loss.item())

        if mean_abs_q > 100.0:
            print(f"Aviso: valores Q demasiado altos | mean_abs_q={mean_abs_q:.2f}")
        if not math.isfinite(loss_value) or loss_value > 10.0:
            print(f"Aviso: pérdida fuera de rango | loss={loss_value}")
        if not math.isfinite(loss_value):
            return self.last_train_diagnostics

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.loss_history.append(loss_value)
        loss_ma_100 = sum(self.loss_history) / len(self.loss_history)
        self.last_train_diagnostics = {
            "loss": loss_value,
            "loss_ma_100": loss_ma_100,
            "mean_q": mean_q,
            "mean_abs_q": mean_abs_q,
        }

        self.train_steps += 1
        if self.train_steps % TARGET_UPDATE_FREQ == 0:
            self.update_target_network()

        return self.last_train_diagnostics

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def decay_epsilon(self, episode):
        decay_span = max(1, self.epsilon_decay_episodes - 1)
        progress = min(1.0, float(episode - 1) / float(decay_span))
        self.epsilon = max(
            self.epsilon_min,
            EPSILON_START - progress * (EPSILON_START - self.epsilon_min),
        )

    def save(self, path):
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "train_steps": self.train_steps,
                "num_actions": self.num_actions,
            },
            path,
        )

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        policy_state = checkpoint.get("policy_net", checkpoint)
        self.policy_net.load_state_dict(policy_state)
        self.target_net.load_state_dict(checkpoint.get("target_net", policy_state))
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint.get("epsilon", self.epsilon_min)
        self.train_steps = checkpoint.get("train_steps", 0)
