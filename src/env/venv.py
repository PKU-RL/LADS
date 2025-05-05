import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import gym
import numpy as np
import torch

from src.env.concat import ConcatVectorEnv
from src.env.subproc import SubprocEnv, SubprocVectorEnv
from src.env.utils import multimap


def process_obs(x: Any) -> Any:
    if isinstance(x, str):
        x = np.array([x], dtype=np.object_) # IMPORTANT: cannot use np.array([x]) here
    elif isinstance(x, np.ndarray):
        x = np.expand_dims(x, axis=0)
    else:
        raise ValueError(f"Unsupported type {type(x)}")
    return x


class FromGymEnv(object):
    def __init__(self, gym_env: gym.Env, render_mode=None):
        self.ob_space = gym_env.observation_space
        self.ac_space = gym_env.action_space
        # self.max_steps = gym_env.max_steps
        self.num = 1
        self.gym_env = gym_env
        self.last_rew = 0.0
        self.last_first = True  # done
        self.last_bad = False   # time limit
        self.render_mode = render_mode
        
    def reset(self, **kwargs) -> None:
        self.last_ob, self.info = self.gym_env.reset(**kwargs)

    def observe(self) -> Tuple[Any, Any, Any, Any]:
        return (
            np.array([self.last_rew], "f"),
            multimap(process_obs, self.last_ob),
            np.array([self.last_first], bool),
            np.array([self.last_bad], bool),
        )

    def get_info(self) -> List[Dict]:
        # self.observe()
        return self.info

    def act(self, ac: Any) -> Tuple[Any, Any, Any, Any]:
        # Check we got an action consistent with num_envs=1
        assert len(ac) == 1
        aczero = multimap(lambda x: x[0], ac)
        # Caution: in gymnasium, terminated won't be set to True if the episode is finished by time limit!
        # self.last_ob, self.last_rew, terminated, truncated, self.info = self.gym_env.step(aczero)
        self.last_ob, self.last_rew, terminated, self.info = self.gym_env.step(aczero) # gym env w.o. time limit
        self.last_first = terminated
        self.last_bad = False
        if self.render_mode == "rgb_array":
            self.info["rgb"] = self.gym_env.render()
        return self.observe()   # return observation after taking action
    
    def render(self) -> np.ndarray:
        return self.gym_env.sim.render(64, 64, camera_name="cam0")

    def callmethod(
        self, method: str, *args: Sequence[Any], **kwargs: Sequence[Any]
    ) -> List[Any]:
        return [getattr(self.gym_env, method)(*args, **kwargs)]
    
    def callattr(self, attr: str) -> List[Any]:
        if hasattr(self, attr):
            return [getattr(self, attr)]
        return [getattr(self.gym_env, attr)]


def _make_gym_env(env_fn, env_kwargs, render_mode=None):
    gym_env = env_fn(**env_kwargs)
    env = FromGymEnv(gym_env, render_mode=render_mode)
    return env


def vectorize_gym(
    num: int,
    env_fn: Optional[Callable] = None,
    env_kwargs: Optional[dict] = None,
    use_subproc: bool = True,
    render_mode: Optional[str] = None,
    seed: Optional[int] = None,
    device: Union[str, torch.device] = "cpu",
    **kwargs: Any,
) -> Union[ConcatVectorEnv, SubprocVectorEnv]:
    if env_fn is None:
        env_fn = gym.make
    if env_kwargs is None:
        env_kwargs = {}
    
    if use_subproc and num > 1:
        envs = [
            SubprocEnv(
                env_fn=_make_gym_env,
                env_kwargs=dict(
                    env_fn=env_fn, 
                    env_kwargs=env_kwargs, 
                    render_mode=render_mode, 
                ),
            )
            for idx in range(num)
        ]
        return SubprocVectorEnv(envs, seed=seed, device=device, **kwargs)
    
    envs = [
        _make_gym_env(
            env_fn=env_fn, 
            env_kwargs=env_kwargs, 
            render_mode=render_mode,
        )
        for idx in range(num)
    ]
    return ConcatVectorEnv(envs, seed=seed, device=device, **kwargs)
