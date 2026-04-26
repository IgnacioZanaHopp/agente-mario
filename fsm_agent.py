import random

from environment import make_mario_env


class FSMAgent:
    """
    Agente simple basado en reglas.

    Usa las acciones de SIMPLE_MOVEMENT envueltas por JoypadSpace.
    En esa lista, normalmente:
    0 = NOOP, 1 = derecha, 2 = derecha + A, 3 = derecha + B,
    4 = derecha + A + B, 5 = A, 6 = izquierda.
    """

    def __init__(self, jump_probability=0.08):
        self.jump_probability = jump_probability

    def select_action(self, state):
        # Camina hacia la derecha y salta ocasionalmente para superar obstaculos.
        if random.random() < self.jump_probability:
            return 4
        return 3


def run_fsm_agent(episodes=3, render=True):
    env = make_mario_env(render=render)
    agent = FSMAgent()

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(state)
            state, reward, done, info = env.step(action)
            total_reward += reward

        print(f"Episodio {episode + 1}: recompensa={total_reward:.2f}")

    env.close()


if __name__ == "__main__":
    run_fsm_agent()
