import gymnasium as gym
import numpy as np
import random

class ResetStateWrapper(gym.Wrapper):
    def __init__(self, env, MAX_EPISODE):
        super().__init__(env)
        
        self.env = env
        self.steps = 0
        self.MAX_EPISODE = MAX_EPISODE

        self.lives = 0
        self.score = 0
        self.position = 0
        self.stuck_count = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        
        self.steps = 0
        
        self.lives = 0
        self.score = 0
        self.position = 0
        self.stuck_count = 0

        return obs, info

    def step(self, action):
        # prevent go to another stage
        if self.position > 32000:
            action = np.zeros(12)
            action[0] = random.randint(0, 1)
        
        obs, reward, done, trunc, info = self.env.step(action)

        # reward = 0
        reward = 0 # new score reward

        # {'health': 10, 'lives': 29, 'points': 0, 'stage': 0}

        # current
        lives = info['lives']
        score = info['score']
        position = info['position']

        # existential
        # reward -= 0.001

        # initial
        if self.steps == 0:
            self.lives = info['lives']
            self.score = info['score']
            self.position = info['position']

        #if self.position < 20000 and self.position >= 8000: # first part
        #if self.position < 13000 and self.position >= 12768: # second part
        #if self.position < 17000 and self.position >= 16266: # third part
        if self.position < 20000 and self.position >= 18550: # final part
            done = True
            reward += 1.0

        if self.score != score:
            # reward += 1
            # reward += 0.3
            reward += 0.1

        if lives < self.lives:
            reward -= 1.0
            done = True

        if lives == 0:
            done = True

        if position > self.position :
            reward += 0.001
            self.stuck_count = 0
        else:
            self.stuck_count += 1

        if self.stuck_count > 2000:
            done = True
            reward -= 1.0
        
        self.steps += 1

        if self.MAX_EPISODE > 0 and self.steps > self.MAX_EPISODE:
            # reward -= 0.5
            done = True

        # Normalize
        if reward > 1.0:
            reward = 1.0
        if reward < -1.0:
            reward = -1.0

        # update next iteration
        self.lives = lives
        self.score = score
        self.position = position

        return obs, reward, done, trunc, info