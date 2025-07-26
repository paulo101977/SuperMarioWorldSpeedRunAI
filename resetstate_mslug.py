import gymnasium as gym

class ResetStateWrapper(gym.Wrapper):
    def __init__(self, env, MAX_EPISODE):
        super().__init__(env)
        
        self.env = env
        self.steps = 0
        self.MAX_EPISODE = MAX_EPISODE

        self.lives = 0
        self.score = 0
        self.stage = 0
        self.time = 0
        self.position = 0
        self.stucked_count = 0
        self.lost_lives = 0
        self.tank_health = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        
        self.steps = 0
        
        self.lives = 0
        self.score = 0
        self.stage = 0
        self.time = 0
        self.position = 0
        self.stucked_count = 0
        self.lost_lives = 0
        self.tank_health = 0

        return obs, info

    def step(self, action):
        obs, reward, done, trunc, info = self.env.step(action)

        # reward = 0
        reward = 0 # new score reward

        # {'health': 10, 'lives': 29, 'points': 0, 'stage': 0}

        # current
        lives = info['lives']
        score = info['score']
        stage = info['stage']
        time = info['time']
        position = info['position']
        tank_health = info['tank_health']

        # existential
        # reward -= 0.001

        # initial
        if self.steps == 0:
            self.lives = info['lives']
            self.score = info['score']
            self.stage = info['stage']
            self.time = info['time']
            self.position = info['position']
            self.tank_health = info['tank_health']

        if self.score != score:
            # reward += 1
            # reward += 0.3
            reward += 0.1

        if lives < self.lives:
            reward -= 1.0

        if tank_health < self.tank_health:
            reward -= 0.3

        if time == 0:
            reward -= 1.0
            done = True

        if lives == 0:
            done = True

        if stage > 1:
            reward += 1
            done = True

        if self.position != position:
            # reward += 0.001
            # reward += 0.0001
            # reward += 0.0005
            reward += 0.001
            self.stucked_count = 0
        else:
            self.stucked_count += 1

        # if self.stucked_count > 2000:
        if self.stucked_count > 4000:
            reward -= 0.01

        self.steps += 1

        if self.MAX_EPISODE > 0 and self.steps > self.MAX_EPISODE:
            # reward -= 0.5
            done = True


        if reward > 1.0:
            reward = 1.0
        if reward < -1.0:
            reward = -1.0

        # update next iteration
        self.lives = lives
        self.score = score
        self.stage = stage
        self.time = time
        self.position = position
        self.tank_health = tank_health

        return obs, reward, done, trunc, info