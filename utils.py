import gymnasium as gym
import cv2
import numpy as np
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
import os
import re
import random

class HPInfoWrapper(gym.Wrapper):
    def __init__(self, env, start_x, end_x, start_y, end_y, max_hp_pixels, start_color, end_color, debug = False):
        super().__init__(env)
        self.max_hp_pixels = max_hp_pixels
        self.start_x = start_x
        self.end_x = end_x
        self.start_y = start_y
        self.end_y = end_y
        self.start_color = start_color
        self.end_color = end_color
        self.debug = debug

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Extract the HP bar
        hp_roi = obs[self.start_x:self.end_x, self.start_y:self.end_y].copy()

        # RGB to HSV
        hsv = cv2.cvtColor(hp_roi, cv2.COLOR_RGB2HSV)

        # mask to color
        lower = np.array([self.start_color, 100, 100])
        upper = np.array([self.end_color, 255, 255])
        mask = cv2.inRange(hsv, lower, upper)

        if self.debug:
            hp_roi_db = cv2.resize(hp_roi, ((self.end_y - self.start_y) * 3, (self.end_x - self.start_x) * 3), interpolation=cv2.INTER_AREA)
            cv2.imshow("HP Bar", hp_roi_db)
            # cv2.imshow("Mask Bar", mask)
            cv2.waitKey(1)


        # Count the pixels and calculate the HP percentual
        hp_pixels = cv2.countNonZero(mask)
        hp_percent = hp_pixels / self.max_hp_pixels

        # Inject on dictionary info
        info["hp_percent"] = hp_percent
        info["hp_pixels"] = hp_pixels

        return obs, reward, terminated, truncated, info

class SkipFrame(gym.Wrapper):
    def __init__(self, env, skip):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        done = False
        for i in range(self._skip):
            observation, reward, terminated, trunk, info = self.env.step(action)
            total_reward += reward
            if terminated:
                break
        return observation, total_reward, terminated, trunk, info

def get_latest_model(path):
    models = list(path.glob("best_model_*"))
    if not models:
        return None
    model_numbers = [int(re.search(r"best_model_(\d+)", str(m)).group(1)) for m in models]
    latest_model = max(model_numbers)
    return path / f"best_model_{latest_model}"

class ResizeObservation(gym.ObservationWrapper):
    def __init__(self, env, shape=(84, 84)):
        super().__init__(env)
        self.shape = shape

        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(self.shape[1], self.shape[0], 3), dtype=np.uint8
        )

    def observation(self, obs):
        return cv2.resize(obs, self.shape, interpolation=cv2.INTER_AREA)


class TrainAndLoggingCallback(BaseCallback):
    def __init__(self, check_freq, save_path, save_freq, model, use_curriculum = False, verbose=1):
        super(TrainAndLoggingCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.save_freq = save_freq
        self.save_path = save_path
        self.use_curriculum = use_curriculum
        self.model = model

        self.best_reward = float('-inf')
        self.worst_reward = float('+inf')
        self.episode_rewards = []
        self.current_episode_reward = 0

    def _init_callback(self):
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self):
        reward = self.locals["rewards"][0]
        self.current_episode_reward = reward

        done = self.locals["dones"][0]

        self.episode_rewards.append(self.current_episode_reward)

        if done:
            average_reward = sum(self.episode_rewards) / len(self.episode_rewards)
            best_reward = max(self.episode_rewards)
            self.worst_reward = min(self.episode_rewards)
            sum_rewards = sum(self.episode_rewards)

            self.best_reward = max(self.best_reward, best_reward)

            self.logger.record("average_reward", average_reward)
            self.logger.record("best_reward", self.best_reward)
            self.logger.record("worst_reward", self.worst_reward)
            self.logger.record("sum_rewards", sum_rewards)

            steps_count = len(self.episode_rewards)

            if self.use_curriculum:
                self.logger.record("current_phase", self.training_env.get_attr("current_phase")[0])

            print(f"Done Rewards Step Cnt: {steps_count}, Average Rwd: {average_reward}, Best Rwd: {self.best_reward}, Worst Rwd: {self.worst_reward}, sum:{sum_rewards}")
            
            self.current_episode_reward = 0
            self.episode_rewards = []
            self.best_reward = float('-inf')
            self.worst_reward = float('+inf')
        
        if self.n_calls % self.check_freq == 0 and len(self.episode_rewards) > 0:
            latest_model = get_latest_model(self.save_path)
            next_save_step = (int(re.search(r"best_model_(\d+)", str(latest_model)).group(1)) + self.check_freq) if latest_model else self.n_calls
            model_path = self.save_path / f"best_model_{next_save_step}"
            self.model.save(model_path)
            print(f"Model saved in: {model_path}")

        
        return True

class CurriculumWrapper(gym.Wrapper):
    def __init__(self, env, required_wins=20, required_avg_reward=1.0):
        super().__init__(env)
        self.required_wins = required_wins
        self.required_avg_reward = required_avg_reward
        self.current_phase = 1
        self.total_wins = 0 
        self.rewards_list = []

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)

        return obs

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)

        self.rewards_list.append(reward)

        could_to_next_stage = info["matches_won"] / self.current_phase >= 2

        if info["matches_won"] % 2 == 0 and info["matches_won"] > 0 and could_to_next_stage:
            self.total_wins += 1


        avg_reward = np.mean(self.rewards_list[-self.required_wins:]) if len(self.rewards_list) >= self.required_wins else np.mean(self.rewards_list)

        if could_to_next_stage and \
            ((info["matches_won"] % 2 == 0  and info["matches_won"] > 0) \
                 or (info["enemy_matches_won"] % 2 == 0 and info["enemy_matches_won"] > 0)) :
            print(info)
            print(f"🔥 stage {self.current_phase}! ({self.total_wins} fights win, avg rewards: {avg_reward:.2f})")
            done = True
        
        if self.total_wins >= self.required_wins and avg_reward >= self.required_avg_reward:
            self.current_phase += 1
            print(f"🔥 Going to next stage {self.current_phase}! ({self.total_wins} fights win, avg rewards: {avg_reward:.2f})")
            self.total_wins = 0
            self.rewards_list = []

        return obs, reward, done, truncated, info