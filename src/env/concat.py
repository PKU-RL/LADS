from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import gym
import gym.spaces
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.env.utils import (String, _chunk_seq, allsame, assign, concat,
                           getitem, split)


class ConcatVectorEnv(object):
    """
    Concatenate multiple environments into a single environment.

    :param envs: list of environments to concatenate, must all have the same ac_space and ob_space
    """

    def __init__(
        self,
        envs: Sequence[gym.Env],
        seed: Optional[int] = None,
        image_encoder: bool = False, # only support resnet18 for now
        use_joint_state: bool = False,
        device: Union[str, torch.device] = "cuda",
    ):
        self.ob_space = envs[0].ob_space
        self.ac_space = envs[0].ac_space
        self.num = sum(env.num for env in envs)
        
        total_num = sum(env.num for env in envs)
        assert allsame([env.ac_space for env in envs])
        assert allsame([env.ob_space for env in envs])
        self.envs = envs

        self.episode_steps = np.zeros(total_num, dtype=int)
        # cache rew, obs, first, and bad arrays
        self.buf_rews, self.buf_obs, self.buf_firsts, self.buf_bads = None, None, None, None
        self.buf_infos = [{} for _ in range(self.num)]
        
        self.image_encoder, self.use_joint_state = None, use_joint_state
        if image_encoder:
            assert len(self.ob_space["state"].shape) == 3

            state_dim = 521 if use_joint_state else 512
            self.ob_space = gym.spaces.Dict(
                {
                    "state": gym.spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(state_dim,),
                        dtype=np.float32,
                    ),
                    "lang": String(),
                }
            )
            
            from torchvision import models, transforms
            resnet = models.resnet18(pretrained=True)
            self.image_encoder = nn.Sequential(*list(resnet.children())[:-1]).to(device).double()
            self.image_encoder.eval()
            
            self.transform = transforms.Compose([
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            
            self.device = device
        
        # reset the environments
        for i, env in enumerate(self.envs):
            env.reset(seed=seed + i if seed is not None else None)
        self.observe()
    
    def _wrap_id(
        self, id: Optional[Union[int, List[int], np.ndarray]] = None
    ) -> Union[List[int], np.ndarray]:
        if id is None:
            return list(range(self.num))
        return [id] if np.isscalar(id) else id  # type: ignore

    def _process_obs(self, obs: Any) -> Any:
        if self.image_encoder is None:
            if "image" in obs:
                obs["state"] = obs.pop("image")
            return obs
        
        with torch.no_grad():
            image = torch.from_numpy(obs.pop("image")).to(self.device)
            image = self.transform(F.interpolate(image, size=224) / 255.)
            image_embed = self.image_encoder(image.double())[:, :, 0, 0].float()

            if self.use_joint_state:
                image_embed = torch.cat((
                    image_embed,
                    torch.from_numpy(obs["state"][:, :9]).float().to(self.device)
                ), dim=-1)
            obs["state"] = image_embed # keep it in GPU to save time

        return obs

    def observe(
        self, id: Optional[Union[int, List[int], np.ndarray]] = None
    ) -> Tuple[Any, Any, Any, Any]:
        id = self._wrap_id(id)
        if self.buf_rews is None:
            rews, obs, firsts, bads = zip(*[env.observe() for env in self.envs])
            self.buf_rews, self.buf_firsts, self.buf_bads = map(np.concatenate, (rews, firsts, bads))
            self.buf_obs = self._process_obs(concat(obs))                    
        return (
            self.buf_rews[id],
            getitem(self.buf_obs, id),
            self.buf_firsts[id],
            self.buf_bads[id],
        )

    def get_info(
        self, id: Optional[Union[int, List[int], np.ndarray]] = None
    ) -> List[Dict]:
        id = self._wrap_id(id)
        # return self.buf_infos[id]
        return [self.envs[env_id].get_info() for env_id in id]

    def act(
        self, ac: Any, id: Optional[Union[int, List[int], np.ndarray]] = None
    ) -> None:
        id = self._wrap_id(id)
        self.episode_steps[id] += 1
        split_ac = split(ac, sections=np.cumsum(np.ones_like(id)))
        
        rews, obs, firsts, bads = [], [], [], []
        for i, env_id in enumerate(id):
            r, o, f, b = self.envs[env_id].act(split_ac[i])
            rews.append(r)
            obs.append(o)
            firsts.append(f)
            bads.append(b)
        rews, firsts, bads = map(np.concatenate, (rews, firsts, bads))
        obs = self._process_obs(concat(obs))
        
        self.buf_rews[id] = rews
        self.buf_firsts[id] = firsts
        self.buf_bads[id] = bads
        assign(self.buf_obs, obs, id)
    
    def reset(
        self, id: Optional[Union[int, List[int], np.ndarray]] = None, **kwargs: Any,
    ) -> None:
        id = self._wrap_id(id)
        for env_id in id:
            self.envs[env_id].reset(**kwargs)

        reset_obs = [self.envs[env_id].observe()[1] for env_id in id]
        reset_obs = self._process_obs(concat(reset_obs))
        assign(self.buf_obs, reset_obs, id)
        self.buf_firsts[id] = True

    def render(
        self, id: Optional[Union[int, List[int], np.ndarray]] = None
    ) -> List[np.ndarray]:
        id = self._wrap_id(id)

        imgs = []
        for env_id in id:
            imgs.append(self.envs[env_id].render())
        return imgs
    
    def close(self) -> None:
        for env in self.envs:
            env.close()

    def callmethod(
        self, method: str, *args: Sequence[Any], **kwargs: Sequence[Any]
    ) -> List[Any]:
        result = []
        for env in self.envs:
            result.extend(env.callmethod(method, *args, **kwargs))
        return result
