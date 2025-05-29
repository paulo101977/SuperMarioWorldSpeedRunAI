import gymnasium as gym
import numpy as np

class MultiAgentDiscretizer(gym.ActionWrapper):
    def __init__(self, env, p1_combos, p2_combos):
        super().__init__(env)

        assert isinstance(env.action_space, gym.spaces.MultiBinary)
        self.total_buttons = env.action_space.n  #
        assert self.total_buttons % 2 == 0, "Error on number of buttons"

        self.buttons_per_player = self.total_buttons // 2  # 12
        self.all_buttons = env.unwrapped.buttons 
        self.p1_buttons = self.all_buttons[:self.buttons_per_player]
        self.p2_buttons = self.all_buttons[:self.buttons_per_player]


        self.p1_actions = self._build_actions(p1_combos, self.p1_buttons, offset=0)
        self.p2_actions = self._build_actions(p2_combos, self.p2_buttons, offset=self.buttons_per_player)

        self.action_space = gym.spaces.MultiDiscrete([len(self.p1_actions), len(self.p2_actions)])

    def _build_actions(self, combos, buttons, offset):
        actions = []
        for combo in combos:
            arr = np.array([0] * self.total_buttons, dtype=np.int8)
            for button in combo:
                if button not in buttons:
                    raise ValueError(f"Botão '{button}' não está nos botões disponíveis: {buttons}")
                idx = buttons.index(button)
                arr[idx + offset] = 1
            actions.append(arr)
        return actions

    def action(self, actions):
        a1, a2 = actions
        return np.logical_or(self.p1_actions[a1], self.p2_actions[a2]).astype(np.int8)
        
class Discretizer(gym.ActionWrapper):
    """
    Wrap a gym environment and make it use discrete actions.

    Args:
        combos: ordered list of lists of valid button combinations
    """

    def __init__(self, env, combos):
        super().__init__(env)
        assert isinstance(env.action_space, gym.spaces.MultiBinary)
        buttons = env.unwrapped.buttons
        self._decode_discrete_action = []
        for combo in combos:
            arr = np.array([False] * env.action_space.n)
            for button in combo:
                arr[buttons.index(button)] = True
            self._decode_discrete_action.append(arr)

        self.action_space = gym.spaces.Discrete(len(self._decode_discrete_action))

    # def action(self, act):
    #     return self._decode_discrete_action[act].copy()
    def action(self, act):
        return self._decode_discrete_action[act]

class MainDiscretizer(Discretizer):
    """
    Use Sonic-specific discrete actions
    based on https://github.com/openai/retro-baselines/blob/master/agents/sonic_util.py
    """

    def __init__(self, env, combos):
        super().__init__(
            env=env,
            combos=combos
        )