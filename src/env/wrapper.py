import copy
import random
from typing import Any, Dict, Optional, Tuple, Union

import d4rl
import gym
import numpy as np
import torch
from dm_control.mujoco import engine
from gym.envs.registration import register
from torchvision import models, transforms

from src.env.kitchen import KitchenBase
from src.env.utils import (KITCHEN_ID2ELEMENT, String,
                           kitchen_get_task_elements, lorl_gt_reward)

register(
    id='Kitchen-v0',
    entry_point='src.env.kitchen:KitchenBase',
    max_episode_steps=280,
)


class Wrapper(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        use_state: bool,
        state_mean: Union[float, np.ndarray] = 0.,
        state_std: Union[float, np.ndarray] = 1.,
        **kwargs: Any,
    ):
        super().__init__(env)

        self.env = env
        self.use_state = use_state
        self.state_mean, self.state_std = state_mean, state_std

        self._init()

    def _init(self):
        raise NotImplementedError
    
    def seed(self, seed: Optional[int] = None):
        raise NotImplementedError
    
    def reset(
        self,
        instr: Optional[str] = None,
        orig_instr: Optional[str] = None,
        render: bool = False,
        **kwargs: Any,
    ) -> Tuple[Dict, Dict]:
        raise NotImplementedError
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, int, Dict]:
        raise NotImplementedError
    

class LorlWrapper(Wrapper):
    def __init__(
        self,
        env: gym.Env,
        use_state: bool,
        state_mean: Union[float, np.ndarray] = 0.,
        state_std: Union[float, np.ndarray] = 1.,
        **kwargs: Any,
    ):
        super().__init__(env, use_state, state_mean, state_std, **kwargs)
    
    def _init(self):
        self.action_dim = self.env.action_space.shape[0]
        self.state_dim = 15 if self.use_state else (3, 64, 64)

        if isinstance(self.state_dim, tuple):
            self.observation_space = gym.spaces.Dict(
                {
                    "state": gym.spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=self.state_dim,
                        dtype=np.float32,
                    ),
                    "lang": String(),
                }
            )
        else:
            self.observation_space = gym.spaces.Dict(
                {
                    "state": gym.spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(self.state_dim,),
                        dtype=np.float32,
                    ),
                    "lang": String(),
                }
            )

        self.initial_state = None
        self.instr, self.orig_instr = None, None
    
    def seed(self, seed: Optional[int] = None):
        random.seed(seed)
        np.random.seed(seed)

    def reset(
        self,
        instr: Optional[str] = None,
        orig_instr: Optional[str] = None,
        render: bool = False,
        **kwargs: Any,
    ) -> Tuple[Dict, Dict]:
        if "seed" in kwargs:
            self.seed(kwargs["seed"])
        
        if render:
            render_path, iter_num, i = kwargs['render_path'], kwargs['iter_num'], kwargs["i"]

        env = self.env
        orig_instr = orig_instr if orig_instr is not None else "open drawer"
        instr = instr if instr is not None else "open drawer"
        self.orig_instr, self.instr = orig_instr, instr
        im, _ = env.reset()

        # Initialize state for different tasks
        if orig_instr == "open drawer":
            env.sim.data.qpos[14] = 0 + np.random.uniform(-0.05, 0)
        elif orig_instr == "close drawer":
            env.sim.data.qpos[14] = -0.1 + np.random.uniform(-0.05, 0.05)
        elif orig_instr == "turn faucet right":
            env.sim.data.qpos[13] = 0 + np.random.uniform(-np.pi/5, np.pi/5)
        elif orig_instr == "turn faucet left":
            env.sim.data.qpos[13] = 0 + np.random.uniform(-np.pi/5, np.pi/5)
        elif orig_instr == "move black mug right":
            env.sim.data.qpos[11] = -0.2 + np.random.uniform(-0.05, 0.05)
            env.sim.data.qpos[12] = 0.65 + np.random.uniform(-0.05, 0.05)
        elif orig_instr == "move white mug down":
            env.sim.data.qpos[9] = -0.2 + np.random.uniform(-0.05, 0.05)
            env.sim.data.qpos[10] = 0.65 + np.random.uniform(-0.05, 0.05)
        # Dont know if the following are correct
        elif orig_instr == 'open drawer and move black mug right':
            env.sim.data.qpos[14] = 0 + np.random.uniform(-0.05, 0)
            env.sim.data.qpos[11] = -0.2 + np.random.uniform(-0.05, 0.05)
            env.sim.data.qpos[12] = 0.65 + np.random.uniform(-0.05, 0.05)
        elif orig_instr == 'pull the handle and move black mug down':
            env.sim.data.qpos[14] = 0 + np.random.uniform(-0.05, 0)
            env.sim.data.qpos[11] = -0.2 + np.random.uniform(-0.05, 0.05)
            env.sim.data.qpos[12] = 0.65 + np.random.uniform(-0.05, 0.05)
        elif orig_instr == 'move white mug right':
            env.sim.data.qpos[9] = -0.2 + np.random.uniform(-0.05, 0.05)
            env.sim.data.qpos[10] = 0.65 + np.random.uniform(-0.05, 0.05)
        elif orig_instr == 'move black mug down':
            env.sim.data.qpos[11] = -0.2 + np.random.uniform(-0.05, 0.05)
            env.sim.data.qpos[12] = 0.65 + np.random.uniform(-0.05, 0.05)
        elif orig_instr == 'close drawer and turn faucet right':
            env.sim.data.qpos[14] = -0.1 + np.random.uniform(-0.05, 0.05)
            env.sim.data.qpos[13] = 0 + np.random.uniform(-np.pi/5, np.pi/5)
        elif orig_instr == 'close drawer and turn faucet left':
            env.sim.data.qpos[14] = -0.1 + np.random.uniform(-0.05, 0.05)
            env.sim.data.qpos[13] = 0 + np.random.uniform(-np.pi/5, np.pi/5)
        elif orig_instr == 'turn faucet left and move white mug down':
            env.sim.data.qpos[13] = 0 + np.random.uniform(-np.pi/5, np.pi/5)
            env.sim.data.qpos[9] = -0.2 + np.random.uniform(-0.05, 0.05)
            env.sim.data.qpos[10] = 0.65 + np.random.uniform(-0.05, 0.05)
        elif orig_instr == 'turn faucet right and close drawer':
            env.sim.data.qpos[13] = 0 + np.random.uniform(-np.pi/5, np.pi/5)
            env.sim.data.qpos[14] = -0.1 + np.random.uniform(-0.05, 0.05)
        elif orig_instr == 'move white mug down and turn faucet left':
            env.sim.data.qpos[13] = 0 + np.random.uniform(-np.pi/5, np.pi/5)
            env.sim.data.qpos[9] = -0.2 + np.random.uniform(-0.05, 0.05)
            env.sim.data.qpos[10] = 0.65 + np.random.uniform(-0.05, 0.05)
        elif orig_instr == 'close the drawer, turn the faucet left and move black mug right':
            env.sim.data.qpos[14] = -0.1 + np.random.uniform(-0.05, 0.05)
            env.sim.data.qpos[13] = 0 + np.random.uniform(-np.pi/5, np.pi/5)
            env.sim.data.qpos[11] = -0.2 + np.random.uniform(-0.05, 0.05)
            env.sim.data.qpos[12] = 0.65 + np.random.uniform(-0.05, 0.05)
        elif instr == "open drawer and turn faucet counterclockwise":
            env.sim.data.qpos[14] = 0 + np.random.uniform(-0.05, 0)
            env.sim.data.qpos[13] = 0 + np.random.uniform(-np.pi/5, np.pi/5)
        elif instr == "slide the drawer closed and then shift white mug down":
            env.sim.data.qpos[14] = -0.1 + np.random.uniform(-0.05, 0.05)
            env.sim.data.qpos[9] = -0.2 + np.random.uniform(-0.05, 0.05)
            env.sim.data.qpos[10] = 0.65 + np.random.uniform(-0.05, 0.05)

        if "mug" in orig_instr:
            env._reset_hand(pos=[-0.1, 0.55, 0.1])
        else:
            env._reset_hand(pos=[0, 0.45, 0.1])
        
        for _ in range(50):
            env.sim.step()

        reset_state = copy.deepcopy(env.sim.data.qpos[:])
        env.sim.data.qpos[:] = reset_state
        env.sim.data.qacc[:] = 0
        env.sim.data.qvel[:] = 0
        env.sim.step()
        self.initial_state = copy.deepcopy(env.sim.data.qpos[:])

        if render:
            # Initialize goal image for initial state
            if orig_instr == "open drawer":
                env.sim.data.qpos[14] = -0.15
            elif orig_instr == "close drawer":
                env.sim.data.qpos[14] = 0.0
            elif orig_instr == "turn faucet right":
                env.sim.data.qpos[13] -= np.pi/5
            elif orig_instr == "turn faucet left":
                env.sim.data.qpos[13] += np.pi/5
            elif orig_instr == "move black mug right":
                env.sim.data.qpos[11] -= 0.1
            elif orig_instr == "move white mug down":
                env.sim.data.qpos[10] += 0.1

            env.sim.step()
            gim = env._get_obs()[:, :, :3]

            # Reset inital state
            env.sim.data.qpos[:] = reset_state
            env.sim.data.qacc[:] = 0
            env.sim.data.qvel[:] = 0
            env.sim.step()

            im = env._get_obs()[:, :, :3]

        observation = self.get_state(im)
        cur_state, lang = observation['state'], observation['lang']
        # cur_state = cur_state.astype(np.float32)
        if self.use_state:
            cur_state = (cur_state - self.state_mean) / self.state_std
            self.state_dim = len(cur_state)
        else:
            im = np.moveaxis(im, 2, 0)  # make H,W,C to C,H,w
            cur_state = (im - self.state_mean) / self.state_std
            self.state_dim = cur_state.shape

        return {'state': cur_state, 'lang': lang}, {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, int, Dict]:
        im, _, _, info = self.env.step(action)
        dist, s = lorl_gt_reward(self.env.sim.data.qpos[:], self.initial_state, self.orig_instr)

        reward = 0
        success = 0
        if s:
            success = 1
            reward = dist

        info.update({'success': success})
        return self.get_state(im), reward, s, info

    def get_state(self, obs: np.ndarray) -> Dict:
        if self.use_state:
            obs = self.env.sim.data.qpos[:].astype(np.float32)
        else:
            obs = np.moveaxis(obs, 2, 0)
        
        return {"state": obs, "lang": self.instr}

    def get_image(self, h: int = 1024, w: int = 1024) -> np.ndarray:
        obs = self.sim.render(h, w, camera_name="cam0") / 255.
        im = np.flip(obs, 0).copy()
        return (im[:, :, :3] * 255.0).astype(np.uint8)


class KitchenWrapper(Wrapper):
    def __init__(
        self,
        env: gym.Env,
        use_state: bool,
        state_mean: Union[float, np.ndarray] = 0.,
        state_std: Union[float, np.ndarray] = 1.,
        **kwargs: Any,
    ):
        self.uncond = kwargs["uncond"]
        super().__init__(env, use_state, state_mean, state_std, **kwargs)

    def _init(self):
        self.state_dim = 30 if self.use_state else (3, 1920, 2560)
        self.action_dim = self.env.action_space.shape[0]

        if isinstance(self.state_dim, tuple):
            self.observation_space = gym.spaces.Dict(
                {
                    "state": gym.spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=self.state_dim,
                        dtype=np.float32,
                    ),
                    "lang": String(),
                }
            )
        else:
            self.observation_space = gym.spaces.Dict(
                {
                    "state": gym.spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(self.state_dim,),
                        dtype=np.float32,
                    ),
                    "lang": String(),
                }
            )

        self.instr = None

    def seed(self, seed: Optional[int] = None):
        return self.env.seed(seed)

    def reset(
        self,
        instr: Optional[str] = None,
        orig_instr: Optional[str] = None,
        render: bool = False,
        **kwargs: Any,
    ) -> Tuple[Dict, Dict]:
        if "seed" in kwargs:
            self.seed(kwargs["seed"])
        
        if self.uncond:
            task_elements = set(KITCHEN_ID2ELEMENT)
        else:
            task_elements = set(kitchen_get_task_elements(instr)) if instr else None
        obs = self.env.reset(task_elements=task_elements)
        self.instr = instr

        state = ((obs[:30] - self.state_mean) / self.state_std) if self.use_state else obs[:30]
        obs_dict = {"state": state, "lang": instr if instr is not None else ""}

        if not self.use_state:
            image = np.asarray(self.env.render(mode="rgb_array")).transpose(2, 0, 1)
            obs_dict["image"] = image
        
        return obs_dict, {}
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, int, Dict]:
        obs, rew, done, info = self.env.step(action)
        rew_final = info["rewards"]['r_total'] if done else 0.
        success = done and not info.get("TimeLimit.truncated", False)
        info.update({"success": success})

        state = (obs[:30] - self.state_mean) / self.state_std if self.use_state else obs[:30]
        obs_dict = {"state": state, "lang": self.instr if self.instr is not None else ""}
        
        if not self.use_state:
            image = info.pop("images").transpose(2, 0, 1)
            obs_dict["image"] = image

        return obs_dict, rew_final, done, info
