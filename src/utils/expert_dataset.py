import os
import pickle
from typing import IO, Any, Dict, List, Tuple

import h5py
import kornia.augmentation as K
import numpy as np
import pandas as pd
import torch
from src.common.utils import calculate_state_means_stds, pad, symlog
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm


class ExpertDataset(Dataset):
    """Dataset for expert trajectories.
    Assumes expert dataset is a dict with keys {states, actions, rewards, lengths} with values
    of given shapes.
        shapes:
            expert["language"] = [num_experts]
            expert["states"] =  [num_experts, max_length, state_dim]
            expert["actions"] =  [num_experts, max_length, action_dim]
            expert["rewards"] =  [num_experts, max_length]
            expert["lengths"] =  [num_experts]
            expert["dones"] =  [num_experts, max_length]
    """

    def __init__(self,
                 expert_location: str,
                 num_trajectories: int = 1,
                 subsample_frequency: int = 1,
                 seed: int = 0,
                 full_traj: bool = True,
                 normalize_states: bool = True,
                 no_lang=False,
                 **kwargs):
        """Subsamples an expert dataset from saved expert trajectories.
        Args:
            expert_location:          Location of saved expert trajectories.
            num_trajectories:         Number of expert trajectories to sample (randomized).
            subsample_frequency:      Subsamples each trajectory at specified frequency of steps.
            seed:                     Seed for sampling trajectories.
            full_traj:                If True, each item will be a full trajectory and not just a (s,s',a,r,d) tuple
        """
        all_trajectories = load_trajectories(expert_location, num_trajectories, seed, **kwargs)
        self.kwargs = kwargs
        self.trajectories = {}
        self.full_traj = full_traj
        self.normalize_states = normalize_states
        self.no_lang = no_lang
        
        # if 'aug' in self.kwargs and self.kwargs['aug']:
        if self.kwargs.get("aug", False) and "lorel" in expert_location:
            ## From the LORL paper
            self.aug = torch.nn.Sequential(
                # transforms.ColorJitter(brightness=0.02, contrast=0.02, saturation=0.02, hue=0.02),
                # transforms.RandomAffine(20, translate=(0.1, 0.1), scale=(0.9, 1.1))
                K.ColorJitter(brightness=0.02, contrast=0.02, saturation=0.02, hue=0.02),
                K.RandomAffine(20, translate=(0.1, 0.1), scale=(0.9, 1.1))
            )
        
        if self.kwargs.get("aug", False) and "kitchen" in expert_location:
            self.aug = lambda x: x + torch.randn_like(x, device=x.device) * 1e-4

        # skip the direction part for normalization
        if 'babyai' in expert_location and kwargs.get("use_direction", True):
            self.normalize_state_dim = all_trajectories["states"][0].shape[-1] - 4
        else:
            self.normalize_state_dim = None

        if normalize_states:
            self.state_mean, self.state_std = calculate_state_means_stds(all_trajectories["states"], self.normalize_state_dim)
        else:
            # self.state_mean, self.state_std = np.zeros_like(all_trajectories["states"][0][0]), np.ones_like(all_trajectories["states"][0][0])
            self.state_mean, self.state_std = 0., 1.

        # Randomize start index of each trajectory for subsampling
        # start_idx = torch.randint(0, subsample_frequency, size=(num_trajectories,)).long()

        # Subsample expert trajectories with every `subsample_frequency` step.
        for k, v in all_trajectories.items():
            data = v

            if k != "lengths":
                samples = []
                for i in range(num_trajectories):
                    samples.append(data[i][0::subsample_frequency])
                self.trajectories[k] = samples
            else:
                # Adjust the length of trajectory after subsampling
                self.trajectories[k] = np.array(data) // subsample_frequency

        if not full_traj:
            self.length = self.trajectories["lengths"].sum().item()
        else:
            self.length = len(self.trajectories["lengths"])
            self.total_timesteps = self.trajectories["lengths"].sum().item()

        del all_trajectories  # Not needed anymore

        self.max_length = max(self.trajectories["lengths"])

        # Convert flattened index i to trajectory indx and offset within trajectory
        if not self.full_traj:
            traj_idx = 0
            i = 0
            self.get_idx = []

            for _j in range(self.length):
                while self.trajectories["lengths"][traj_idx].item() <= i:
                    i -= self.trajectories["lengths"][traj_idx].item()
                    traj_idx += 1

                self.get_idx.append((traj_idx, i))
                i += 1

    def __len__(self) -> int:
        """Return the length of the dataset."""
        return self.length

    def __getitem__(self, i):
        if not self.full_traj:
            traj_idx, i = self.get_idx[i]

            state = np.array(self.trajectories["states"][traj_idx][i])
            next_state = np.array(self.trajectories["states"][traj_idx][i+1])

            # Rescale states and next_states to [0, 1] if are images
            # if isinstance(states, np.ndarray) and states.ndim == 3:
            #     states = np.array(states) / 255.0
            # if isinstance(states, np.ndarray) and next_states.ndim == 3:
            #     next_states = np.array(next_states) / 255.0
            if self.normalize_states:
                state[:self.normalize_state_dim] = (
                    state[:self.normalize_state_dim] - self.state_mean) / self.state_std
                next_state[:self.normalize_state_dim] = (
                    next_state[:self.normalize_state_dim] - self.state_mean) / self.state_std
            
            if self.kwargs["symlog_states"]:
                state = symlog(state)
                next_state = symlog(next_state)

            return (state,
                    next_state,
                    np.array(self.trajectories["actions"][traj_idx][i]),
                    # self.trajectories["rewards"][traj_idx][i],
                    np.array(self.trajectories["dones"][traj_idx][i]))
        else:
            states = self.trajectories["states"][i]
            states = np.array(states)
            # move this outside so that we can augment in batch
            # if 'aug' in self.kwargs and self.kwargs['aug']:
            #     states = self.aug(torch.from_numpy(states))

            # Rescale states and next_states to [0, 1] if are images
            # if isinstance(states, np.ndarray) and states.ndim == 3:
            #     states = np.array(states) / 255.0
            if self.normalize_states:
                if self.normalize_state_dim is not None:
                    states[:, :self.normalize_state_dim] = (
                        states[:, :self.normalize_state_dim] - self.state_mean) / self.state_std
                else:
                    states = (states - self.state_mean) / self.state_std
            
            if "symlog_states" in self.kwargs and self.kwargs["symlog_states"]:
                states = symlog(states)

            timesteps = np.arange(0, states.shape[0])
            attention_mask = np.ones(states.shape[0])

            language = '' if self.no_lang else self.trajectories["language"][i]

            return (language,
                    pad(states, self.max_length, axis=0, mode="post"),
                    pad(self.trajectories["actions"][i], self.max_length, axis=0, mode="post"),
                    pad(timesteps, self.max_length, axis=0, mode="post"),
                    pad(self.trajectories["dones"][i], self.max_length, axis=0, mode="post"),
                    pad(attention_mask, self.max_length, axis=0, mode="post")
                    )


def load_trajectories(expert_location: str,
                      num_trajectories: int = 10,
                      seed: int = 0,
                      **kwargs) -> Dict[str, Any]:
    """Load expert trajectories
    Args:
        expert_location:          Location of saved expert trajectories.
        num_trajectories:         Number of expert trajectories to sample (randomized).
        deterministic:            If true, random behavior is switched off.
    Returns:
        Dict containing keys {"states", "lengths"} and optionally {"actions", "rewards", "language", "dones"} with values
        containing corresponding expert data attributes.
    """
    if os.path.isfile(expert_location) or os.path.isdir(expert_location):
        # Load data from single file.
        if 'babyai' in expert_location:
            raise NotImplementedError
            trajs = load_babyai_data(expert_location, num_trajectories, seed, **kwargs)
            # BabyAI does the random shuffling and taking subset for us
            return trajs
        elif 'lorel' in expert_location:
            if kwargs.get("load_pickle", False):
                trajs = load_lorel_data_pickle(expert_location, **kwargs)
            else:
                trajs = load_lorel_data_hdf5(expert_location, **kwargs)
        elif 'calvin' in expert_location:
            raise NotImplementedError
            trajs = load_calvin_data(expert_location, num_trajectories, seed, **kwargs)
        elif 'kitchen' in expert_location:
            trajs = load_kitchen_data(expert_location, num_trajectories, **kwargs)
        else:
            with open(expert_location, 'rb') as f:
                trajs = read_file(expert_location, f)

            # Add empty strings if no language instructions in the trajectories
            if "language" not in trajs:
                trajs["language"] = ["" for i in range(len(trajs["states"]))]

        rng = np.random.RandomState(seed)
        # Sample random `num_trajectories` experts.
        perm = np.arange(len(trajs["states"]))
        perm = rng.permutation(perm)

        idx = perm[:num_trajectories]
        for k, v in trajs.items():
            # if not torch.is_tensor(v):
            #     v = np.array(v)  # convert to numpy array
            trajs[k] = [v[i] for i in idx]
    else:
        raise ValueError(f"{expert_location} is not a valid path")
    return trajs


def read_file(path: str, file_handle: IO[Any]) -> Dict[str, Any]:
    """Read file from the input path. Assumes the file stores dictionary data.
    Args:
        path:               Local or S3 file path.
        file_handle:        File handle for file.
    Returns:
        The dictionary representation of the file.
    """
    if path.endswith("pt"):
        data = torch.load(file_handle)
    elif path.endswith("pkl"):
        data = pickle.load(file_handle)
    elif path.endswith("npy"):
        data = np.load(file_handle, allow_pickle=True)
        if data.ndim == 0:
            data = data.item()
    else:
        raise NotImplementedError
    return data


def load_lorel_data_pickle(expert_location, **kwargs):
    trajs = {"states": [], "actions": [], "rewards": [], "lengths": [], "language": [], "dones": []}
    data = pickle.load(open(os.path.join(expert_location, "data.pkl"), 'rb'))
    num_trajs, traj_len = data['actions'].shape[0], data['actions'].shape[1]
    if "state" in data.keys() and kwargs['use_state']:
        trajs["states"] = data["state"]
    else:
        trajs["states"] = np.moveaxis(data["ims"], 4, 2)  # making images C,H,W
    trajs["actions"] = data["actions"]
    trajs["rewards"] = np.array([[None for _ in range(traj_len)] for _ in range(num_trajs)])
    trajs["lengths"] = np.array([traj_len]*num_trajs)
    trajs["dones"] = np.array([[0]*(traj_len-1) + [1] for _ in range(num_trajs)])

    if 'sawyer' in expert_location:
        trajs["language"] = data['langs'].reshape(-1)
    elif 'franka' in expert_location:
        trajs["states"] = np.concatenate([trajs["states"], trajs["states"]], axis=0)
        trajs["actions"] = np.concatenate([trajs["actions"], trajs["actions"]], axis=0)
        trajs["rewards"] = np.concatenate([trajs["rewards"], trajs["rewards"]], axis=0)
        trajs["lengths"] = np.concatenate([trajs["lengths"], trajs["lengths"]], axis=0)
        trajs["dones"] = np.concatenate([trajs["dones"], trajs["dones"]], axis=0)
        trajs["language"] = data['langs'].T.reshape(-1)
    else:
        raise NotImplementedError

    assert len(
        trajs["states"]) == len(
        trajs["actions"]) == len(
        trajs["rewards"]) == len(
        trajs["lengths"]) == len(
        trajs["language"]) == len(
        trajs["dones"])
    return trajs


def load_lorel_data_hdf5(expert_location, **kwargs):
    trajs = {"states": [], "actions": [], "lengths": [], "language": [], "dones": []}
    langs = pd.read_csv(os.path.join(expert_location, "labels.csv"))
    langs = langs["Text Description"].str.strip().to_numpy().reshape(-1)
    
    # filter
    filtr = np.array([int(("nothing" in l) or ("nan" in l) or ("wave" in l)) for l in langs]) == 0
    langs = langs[filtr]
    print("Unique Instructions", len(np.unique(langs[:])))
    
    if kwargs["use_state"]:
        data = h5py.File(os.path.join(expert_location, "data.hdf5"), 'r')
        trajs["states"] = data["sim"]["state"][filtr]
    else:
        data = h5py.File(os.path.join(expert_location, "data.hdf5"), 'r')
        trajs["states"] = np.empty((len(data["sim"]["ims"]), 20, 64, 64, 3), dtype=np.float32)

        ct = 1000
        print("Loading image data...")
        for dti in tqdm(range(0, len(data["sim"]["ims"]), ct)):
            trajs["states"][dti:(dti+ct)] = data["sim"]["ims"][dti:(dti+ct)]
        trajs["states"] = trajs["states"][filtr]                # BTCHW
        trajs["states"] = np.moveaxis(trajs["states"], -1, 2)   # BTCHW
    
    trajs["actions"] = data["sim"]["actions"][filtr]
    num_trajs, traj_len = trajs["actions"].shape[0], trajs["actions"].shape[1]
    trajs["lengths"] = np.array([traj_len]*num_trajs)
    if "dones" in data["sim"].keys():
        trajs["dones"] = data["sim"]["dones"][filtr]
    else:
        trajs["dones"] = np.array([[0]*(traj_len-1) + [1] for _ in range(num_trajs)])
    trajs["language"] = langs
    
    assert len(
        trajs["states"]) == len(
        trajs["actions"]) == len(
        trajs["lengths"]) == len(
        trajs["language"]) == len(
        trajs["dones"])
    return trajs


def load_kitchen_data(expert_location, num_trajs, val=False, **kwargs):
    file = os.path.join(expert_location, "test.pkl" if val else "train.pkl")
    with open(file, "rb") as f:
        data = pickle.load(f)
    trajs = {k: data[k][:num_trajs] for k in data}
    
    if kwargs['use_state']: # drop last 30 dimentions (all zero)
        for i, traj_states in enumerate(trajs["states"]):
            trajs["states"][i] = traj_states[..., :30] 

    return trajs
