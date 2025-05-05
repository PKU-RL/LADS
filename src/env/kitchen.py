"""Environments using kitchen and Franka robot."""
from typing import Optional

import numpy as np
from d4rl.kitchen.adept_envs.franka.kitchen_multitask_v0 import \
    KitchenTaskRelaxV1
from d4rl.kitchen.adept_envs.utils.configurable import configurable
from d4rl.offline_env import OfflineEnv

OBS_ELEMENT_INDICES = {
    'bottom burner': np.array([11, 12]),
    'top burner': np.array([15, 16]),
    'light switch': np.array([17, 18]),
    'slide cabinet': np.array([19]),
    'hinge cabinet': np.array([20, 21]),
    'microwave': np.array([22]),
    'kettle': np.array([23, 24, 25, 26, 27, 28, 29]),
    }

OBS_ELEMENT_GOALS = {
    'bottom burner': np.array([-0.88, -0.01]),
    'top burner': np.array([-0.92, -0.01]),
    'light switch': np.array([-0.69, -0.05]),
    'slide cabinet': np.array([0.37]),
    'hinge cabinet': np.array([0., 1.45]),
    'microwave': np.array([-0.75]),
    'kettle': np.array([-0.23, 0.75, 1.62, 0.99, 0., 0., -0.06]),
    }

BONUS_THRESH = 0.3


class KitchenBase(KitchenTaskRelaxV1, OfflineEnv):
    # A string of element names. The robot's task is then to modify each of
    # these elements appropriately.
    REMOVE_TASKS_WHEN_COMPLETE = True
    TERMINATE_ON_TASK_COMPLETE = True

    def __init__(self, img_obs=False, dataset_url=None, ref_max_score=None, ref_min_score=None, **kwargs):
        self.img_obs = img_obs
        self.camera = None
        self.tasks_to_complete = None
        super(KitchenBase, self).__init__(**kwargs)
        OfflineEnv.__init__(
            self,
            dataset_url=dataset_url,
            ref_max_score=ref_max_score,
            ref_min_score=ref_min_score)
    
    def _get_task_goal(self):
        new_goal = np.zeros_like(self.goal)
        if self.tasks_to_complete is not None:
            for element in self.tasks_to_complete:
                element_idx = OBS_ELEMENT_INDICES[element]
                element_goal = OBS_ELEMENT_GOALS[element]
                new_goal[element_idx] = element_goal

        return new_goal
    
    def reset(self, task_elements: Optional[set] = None):
        self.tasks_to_complete = task_elements
        self.num_tasks = len(self.tasks_to_complete) if self.tasks_to_complete is not None else 0
        return super(KitchenBase, self).reset()

    def reset_model(self):
        return super(KitchenBase, self).reset_model()

    def _get_reward_n_score(self, obs_dict):
        reward_dict, score = super(KitchenBase, self)._get_reward_n_score(obs_dict)
        reward = 0.
        next_q_obs = obs_dict['qp']
        next_obj_obs = obs_dict['obj_qp']
        next_goal = obs_dict['goal']
        idx_offset = len(next_q_obs)
        completions = []
        if self.tasks_to_complete is not None:
            for element in self.tasks_to_complete:
                element_idx = OBS_ELEMENT_INDICES[element]
                distance = np.linalg.norm(
                    next_obj_obs[..., element_idx - idx_offset] -
                    next_goal[element_idx])
                complete = distance < BONUS_THRESH
                if complete:
                    completions.append(element)
            if self.REMOVE_TASKS_WHEN_COMPLETE:
                [self.tasks_to_complete.remove(element) for element in completions]
        bonus = float(len(completions))
        reward_dict['bonus'] = bonus
        reward_dict['r_total'] = 0 if self.tasks_to_complete is None else self.num_tasks - len(self.tasks_to_complete)
        score = bonus
        return reward_dict, score

    def step(self, a, b=None):
        # assert self.tasks_to_complete is not None, 'Fill task_to_complete before call step()!'
        obs, reward, done, env_info = super(KitchenBase, self).step(a, b=b)
        if self.TERMINATE_ON_TASK_COMPLETE:
            done = self.tasks_to_complete is not None and len(self.tasks_to_complete) == self.num_tasks - 4
        return obs, reward, done, env_info

    def render(self, mode='human'):
        if mode == "rgb_array" and not self.img_obs:
            # Disable rendering to speed up environment evaluation.
            return []
        
        return super(KitchenBase, self).render(mode=mode)