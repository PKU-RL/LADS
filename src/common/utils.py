import itertools
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def pad(x, max_len, axis=1, const=0, mode='pre'):
    """Pads input sequence with given const along a specified dim

    Inputs:
        x: Sequence to be padded
        max_len: Max padding length
        axis: Axis to pad (Default: 1)
        const: Constant to pad with (Default: 0)
        mode: ['pre', 'post'] Specifies whether to add padding pre or post to the sequence
    """

    if isinstance(x, tuple):
        x = np.array(x)

    pad_size = max_len - x.shape[axis]
    if pad_size <= 0:
        return x

    npad = [(0, 0)] * x.ndim
    if mode == 'pre':
        npad[axis] = (pad_size, 0)
    elif mode == 'post':
        npad[axis] = (0, pad_size)
    else:
        raise NotImplementedError

    if isinstance(x, np.ndarray):
        x_padded = np.pad(x, pad_width=npad, mode='constant', constant_values=const)
    elif isinstance(x, torch.Tensor):
        # pytorch starts padding from final dim so need to reverse chaining order
        npad = tuple(itertools.chain(*reversed(npad)))
        x_padded = F.pad(x, npad, mode='constant', value=const)
    else:
        raise NotImplementedError
    return x_padded


def calculate_state_means_stds(states_list: List[np.ndarray], state_dim: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    # used for input normalization
    if state_dim is None:
        states = np.concatenate(states_list, axis=0)
    else:
        states = [traj[:, :state_dim].reshape(-1, state_dim) for traj in states_list]
    state_mean, state_std = np.mean(states, axis=0), np.std(states, axis=0) + 1e-6
    return state_mean, state_std


def symlog(x: np.ndarray):
    """
    Symmetric log scaling
    """
    return np.sign(x) * np.log1p(np.abs(x))


def symexp(x: np.ndarray):
    """
    Symmetric exponential scaling
    """
    return np.sign(x) * (np.exp(np.abs(x)) - 1)


def entropy(x: np.ndarray):
    """
    Computes entropy of a given distribution
    """
    return -np.sum(x * np.log(x + 1e-6))
