import contextlib
import multiprocessing as mp
import os
import pickle
import threading
import traceback
from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import gym
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.env.utils import (String, _chunk_seq, allsame, assign, concat,
                           getitem, split)

_clear_lock = threading.Lock()

CODECS = {"pickle": (pickle.dumps, pickle.loads)}

try:
    import cloudpickle
except ImportError:
    pass
else:
    CODECS["cloudpickle"] = (cloudpickle.dumps, cloudpickle.loads)


class SubprocError(Exception):
    pass


class SubprocEnv(object):
    """
    Create an environment in a subprocess using the provided function.

    :param env_fn: function to call to create the gym environment, defaults to `gym.make` 
    :param env_kwargs: keyword arguments to pass to env_fn
    :param daemon: if set to False, don't create daemon processes, the parent process will block
        when exiting until all non-daemon child processes have exited
    """

    def __init__(self, env_fn, env_kwargs=None, daemon=True):
        if env_kwargs is None:
            env_kwargs = {}
        # tensorflow is not fork safe, and fork doesn't work on all platforms anyway
        self._ctx = mp.get_context("spawn")
        self._p2c, c2p = self._ctx.Pipe()

        # pickle cannot pickle functions, so fallback to cloudpickle if pickle fails
        last_err = None
        for codec, (encode, decode) in CODECS.items():
            try:
                env_fn_serialized = encode(env_fn)
                env_kwargs_serialized = encode(env_kwargs)
            except Exception as e:
                last_err = e
            else:
                break
        else:
            raise Exception(
                f"all attempted encoders failed, tried: {', '.join(CODECS.keys())}. "
                f"Last error was:\n  {last_err}.\n\nIf you are pickling a function defined "
                f"inside of another function, try `pip install cloudpickle` to enable cloudpickle encoding"
            )

        self._child = self._ctx.Process(
            target=_worker,
            kwargs=dict(
                decode=decode,
                env_fn_serialized=env_fn_serialized,
                env_kwargs_serialized=env_kwargs_serialized,
                p2c=self._p2c,
                c2p=c2p,
            ),
            daemon=daemon,
        )
        # clear mpi vars to avoid issues with MPI_init being called in subprocesses
        with _clear_mpi_env_vars():
            self._child.start()
        # close child connection to avoid hangs when child exits unexpectedly
        c2p.close()
    
    def reset(self, **kwargs):
        return self._call_method_in_worker("reset", **kwargs)

    def observe(self):
        return self._call_method_in_worker("observe")

    def get_info(self):
        return self._call_method_in_worker("get_info")

    def act(self, ac: Any):
        # self._call_method_in_worker_noreturn("act", ac=ac)
        return self._call_method_in_worker("act", ac=ac)

    def recv(self) -> Any:
        return self._recv_return_in_worker()

    def callmethod(
        self, method: str, *args: Sequence[Any], **kwargs: Sequence[Any]
    ) -> List[Any]:
        return self._call_method_in_worker("callmethod", method, *args, **kwargs)
    
    def callattr(self, attr: str) -> List[Any]:
        return self._call_method_in_worker("callattr", attr)

    def _communicate(self, method, *args, **kwargs):
        try:
            return method(*args, **kwargs)
        except (EOFError, ConnectionResetError):
            self._child.join()
            raise SubprocError(
                f"child process exited with exit code {self._child.exitcode}"
            )

    def _call_method_in_worker(self, method, *args, **kwargs):
        self._communicate(
            self._p2c.send,
            dict(send_response=True, method=method, args=args, kwargs=kwargs),
        )
    
    def _call_method_in_worker_noreturn(self, method, *args, **kwargs):
        self._communicate(
            self._p2c.send,
            dict(send_response=False, method=method, args=args, kwargs=kwargs),
        )
        
    def _recv_return_in_worker(self):
        result, err = self._communicate(self._p2c.recv)
        if err is not None:
            raise SubprocError from Exception("exception in subprocess:\n\n" + err)
        return result

    def close(self):
        if hasattr(self, "_child") and self._child is not None:
            if self._child.is_alive():
                self._p2c.send(None)
                self._child.join()
                self._p2c.close()
            self._child = None
            self._p2c = None

    def __del__(self):
        self.close()


def _worker(p2c, c2p, decode, env_fn_serialized, env_kwargs_serialized):
    try:
        p2c.close()
        result = None
        err = None
        try:
            env_fn = decode(env_fn_serialized)
            env_kwargs = decode(env_kwargs_serialized)
            env = env_fn(**env_kwargs)
        except Exception as e:
            err = traceback.format_exc()
            c2p.send((result, err))
            return
        else:
            result = (env.ob_space, env.ac_space, env.num)
            c2p.send((result, err))

        while True:
            msg = c2p.recv()
            if msg is None:
                # this is sent to tell the child to exit
                return

            result = None
            try:
                fn = getattr(env, msg["method"])
                result = fn(*msg["args"], **msg["kwargs"])
            except Exception as e:
                err = traceback.format_exc()
            if msg["send_response"]:
                c2p.send((result, err))
            # if send_response is False but an error occurred, the an error will be sent the next time
            # send_response is True
    except KeyboardInterrupt:
        print("Subproc worker: got KeyboardInterrupt")


class SubprocVectorEnv(object):
    def __init__(
        self, 
        envs: Sequence[SubprocEnv],
        seed: Optional[int] = None,
        image_encoder: bool = False,
        use_joint_state: bool = False,
        device: Union[str, torch.device] = "cpu",
    ):
        ob_spaces, ac_spaces, nums = zip(*[env.recv() for env in envs])
        self.ob_space = ob_spaces[0]
        self.ac_space = ac_spaces[0]
        self.num = sum(nums)
        self.env_num = nums
        
        assert allsame(ob_spaces)
        assert allsame(ac_spaces)
        self.envs = envs

        self.episode_steps = np.zeros(self.num, dtype=int)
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
            env.recv()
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
            for env in self.envs:
                env.observe()
            rews, obs, firsts, bads = zip(*[env.recv() for env in self.envs])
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
        for env_id in id:
            self.envs[env_id].get_info()
        return [self.envs[env_id].recv() for env_id in id]
    
    def act(
        self, ac: Any, id: Optional[Union[int, List[int], np.ndarray]] = None
    ) -> None:
        id = self._wrap_id(id)
        self.episode_steps[id] += 1
        split_ac = split(ac, sections=np.cumsum(np.ones_like(id)))

        for i, env_id in enumerate(id):
            self.envs[env_id].act(split_ac[i])
        
        rews, obs, firsts, bads = [], [], [], []
        for env_id in id:
            r, o, f, b = self.envs[env_id].recv()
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
            self.envs[env_id].recv()

        self.episode_steps[id] = 0
        
        for env_id in id:
            self.envs[env_id].observe()
        reset_obs = [self.envs[env_id].recv()[1] for env_id in id]
        reset_obs = self._process_obs(concat(reset_obs))
        assign(self.buf_obs, reset_obs, id)
        self.buf_firsts[id] = True

    def callmethod(
        self, method: str, *args: Sequence[Any], **kwargs: Sequence[Any]
    ) -> List[Any]:
        for env in self.envs:
            env.callmethod(method, *args, **kwargs)
        
        result = []
        for env in self.envs:
            result.extend(env.recv())

        return result


@contextlib.contextmanager
def _clear_mpi_env_vars():
    """
    from mpi4py import MPI will call MPI_Init by default.  If we spawn a child process that also calls MPI_Init and
    has MPI environment variables defined, MPI will think that the child process is an MPI process just like the
    parent and do bad things such as hang or crash.

    This context manager is a hacky way to clear those environment variables temporarily such as when we are starting
    multiprocessing Processes.
    """
    with _clear_lock:
        removed_environment = {}
        for k, v in list(os.environ.items()):
            for prefix in ["OMPI_", "PMI_"]:
                if k.startswith(prefix):
                    removed_environment[k] = v
                    del os.environ[k]
        try:
            yield
        finally:
            os.environ.update(removed_environment)