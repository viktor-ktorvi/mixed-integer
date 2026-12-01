import copy
import warnings

import grid2op
import pandas as pd
from grid2op.Agent import RandomAgent

from src.utils.grid2op import get_empty_action_dict


def main() -> None:
    warnings.simplefilter(action="ignore", category=pd.errors.SettingWithCopyWarning)
    env_name = "l2rpn_case14_sandbox"
    # env_name = "l2rpn_icaps_2021_small"
    # env_name = "l2rpn_idf_2023"
    env = grid2op.make(env_name)
    env.seed(0)


    # action_dict = get_empty_action_dict()
    # action = env.action_space(action_dict)
    # obs, reward, done, info = env.step(action)

    random_agent = RandomAgent(env.action_space)

    random_agent.seed(1)
    obs = env.reset()
    reward = env.reward_range[0]
    done = False
    counter = 0
    while not done:
        random_action = random_agent.act(obs, reward, done)
        obs, reward, done, info = env.step(random_action)

        ppc = copy.deepcopy(env.backend._grid._ppc)
        counter += 1


if __name__ == "__main__":
    main()