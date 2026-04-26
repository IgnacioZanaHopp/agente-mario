import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

env = gym_super_mario_bros.make("SuperMarioBros-1-1-v0")
env = JoypadSpace(env, SIMPLE_MOVEMENT)

state = env.reset()

for step in range(500):
    action = env.action_space.sample()
    state, reward, done, info = env.step(action)
    env.render()

    if done:
        state = env.reset()

env.close()