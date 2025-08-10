import gymnasium as gym
import numpy as np
import random

class ResetStateWrapper(gym.Wrapper):
    def __init__(self, env, MAX_EPISODE):
        super().__init__(env)
        
        self.env = env
        self.steps = 0
        self.MAX_EPISODE = MAX_EPISODE
        self.stuck_count = 0

        self.initial_values = {
            'act': 0, 
            # 'game_mode': 12, 
            # 'level_end_bonus': 0, 
            'score': 0, 
            'lives': 3, 
            'rings': 0, 
            'screen_x_end': 10656, 
            'screen_x': 0, 
            'screen_y': 0, 
            'x': 0, 
            'y': 0, 
            'zone': 0
        }

        self.last_values = self.initial_values

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        
        self.steps = 0
        self.stuck_count = 0
        
        self.last_values = self.initial_values

        return obs, info

    def step(self, action):
        obs, reward, done, trunc, info = self.env.step(action)

        # reward = 0
        reward = 0 # new score reward

        # current
        act = info['act']
        score = info['score']
        lives = info['lives']
        screen_x_end = info['screen_x_end']
        screen_x = info['screen_x']
        zone = info['zone']
        rings = info['rings']

        # existential
        # reward -= 0.001

        # # set initial values
        if self.steps == 0:
            self.last_values = info
    
        # Penalty for excessive jumping
        if action in [4, 5, 6]:
            reward -= 0.3
        
        # Existential
        reward -= 0.05

        # reward for velocity (make loops, etc.)
        if self.last_values['screen_x'] > 0:
            velocity = screen_x - self.last_values['screen_x']

            if velocity >= 4:
                reward += 0.1
            elif velocity == 0: # stopped
                reward -= 0.05

        # reward for advancing the stage as far as possible
        max_screen = self.last_values['screen_x_end']
        if screen_x > self.last_values['screen_x']:
            reward += (screen_x / max_screen) * 0.5
        elif screen_x <= self.last_values['screen_x']:
            reward -= 0.02
            
        # negative reward for Sonic collide with obstacle
        if rings < self.last_values['rings']:
            reward -= 0.5
            
        # ################## end episode ############
        # ######### first stage of curriculum is 4000 #####
        if screen_x >= self.last_values['screen_x_end'] or screen_x >= max_screen:
            reward += 1.0
            done = True


        if lives < self.last_values['lives']:
            reward -= 1.0
            done = True

        # ################## end negative rewards ############
        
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
        self.last_values['act'] = act
        self.last_values['score'] = score
        self.last_values['lives'] = lives
        self.last_values['screen_x_end'] = screen_x_end
        self.last_values['screen_x'] = screen_x
        self.last_values['zone'] = zone
        self.last_values['rings'] = rings

        return obs, reward, done, trunc, info