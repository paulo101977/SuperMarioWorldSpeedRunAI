import gymnasium as gym
import numpy as np
import random
import cv2

class ResetStateWrapper(gym.Wrapper):
    def __init__(self, env, MAX_EPISODE):
        super().__init__(env)
        
        self.env = env
        self.steps = 0
        self.MAX_EPISODE = MAX_EPISODE

        self.x = 0
        self.lives= 0
        self.is_big = 0
        self.max_speed = 12
        self.g_time = 300

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        self.steps = 0

        self.x = 0
        self.lives= 0
        self.is_big = 0
        self.g_time = 300
        self.max_time = 30 # record is 40 seconds

        return obs, info

    def detect_bullet_bill(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    
        gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_NEAREST)
        
        _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY_INV)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
        # print(len(contours))
        
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            
            if (40 < area < 500 and 0.1 <= w/h < 6.0):
                
                roi = gray[y:y+h, x:x+w]
                mean_intensity = np.mean(roi)
                
                if mean_intensity < 60:
                    return True
                    
        return False

    def step(self, action):
        obs, reward, done, trunc, info = self.env.step(action)

        reward = 0 # new reward

        # existential reward
        # reward -= 0.005

        x = info.get("x", 0)
        lives = info.get("lives", 0)
        is_big = info.get("is_big", 0)
        c_time = info.get("time", 0)
        c_time = int(c_time/10)

        if self.steps == 0:
            self.x = x
            self.lives= lives
            self.is_big = is_big

        self.steps += 1

        # We don't want Mario to get the mushroom or checkpoint
        if self.is_big != is_big:
            if is_big > 0:
                reward -= 1

        # reward based on speed
        if x > self.x:
            speed = x - self.x
            reward += 0.02 * (speed / self.max_speed) # this value tends to 1 multiplied by the maximum reward
        else:
            reward -= 0.02

        # if self.detect_bullet_bill(obs) and 0 < x < 600 and action in [1, 6, 7]:
        #     reward -= 0.1

        if lives < self.lives:
            reward -= 1.0
            done = True

        # finish / Applies time factor to reward (this value tends to 1)
        if x > 4800:
            time_factor =  self.max_time / (self.g_time - c_time)
            reward += 1.0 * time_factor
            done = True
    
        if self.MAX_EPISODE > 0 and self.steps > self.MAX_EPISODE:
            done = True

        if reward > 1:
            reward = 1
        if reward < -1:
            reward = -1

        self.x = x
        self.lives= lives
        self.is_big = is_big
        
        return obs, reward, done, trunc, info