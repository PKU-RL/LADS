import os
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Union

import cv2
import gym
import imageio
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.nn import DataParallel
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.common.utils import entropy
from src.env.concat import ConcatVectorEnv
from src.env.subproc import SubprocVectorEnv
from src.env.utils import (KITCHEN_TEST_INSTRS, KITCHEN_TRAIN_INSTRS,
                           LORL_COMPOSITION_INSTRS, LORL_EVAL_INSTRS,
                           LORL_INSTRS_ABBR, kitchen_get_task_elements,
                           kitchen_get_task_id)
from src.env.wrapper import Wrapper
from src.hrl_model import HRLModel
from src.utils.viz import get_tokens, plot_hist, viz_matrix_instr


class Trainer:
    def __init__(
        self,
        model: Union[HRLModel, DataParallel],
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader,
        scheduler: torch.optim.lr_scheduler._LRScheduler = None,
        # eval online
        env: Union[gym.Env, SubprocVectorEnv, ConcatVectorEnv] = None,
        env_name: str = "LorlEnv-v0",
        eval_interval: int = 10,
        eval_parallel: int = 1,
        num_eval_episodes: int = 10,
        skip_words: Sequence[str] = [],
        # eval offline
        val_loader: DataLoader = None,
        # misc
        log_interval: int = 1,
        log_dir: str = None,
        use_wandb: bool = False,
        device: str = "cpu",
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader

        self.env = env
        self.env_name = env_name
        self.eval_interval = eval_interval
        self.eval_parallel = eval_parallel
        self.num_eval_episodes = num_eval_episodes
        self.skip_words = skip_words

        self.val_loader = val_loader

        self.log_interval = log_interval
        self.log_dir = log_dir
        self.use_wandb = use_wandb
        self.device = device

        self.start_time = time.time()
        
        model = self.model
        if hasattr(model, "module"):
            model = model.module
        model.step()

    def train_iteration(self, iter_num: int, stdout: bool = True) -> Dict[str, float]:
        logs = dict()

        train_losses = defaultdict(list)

        train_start = time.time()

        model = self.model
        if hasattr(model, "module"):
            model = model.module
        
        discrete = model.dt.discrete_act
        action_dim = model.action_dim
        
        option_stats = None
        if model.method == "hrl":
            option_stats = {}
            for i in range(model.encoder.num_options):
                option_stats[i] = 0

        self.model.train()
        
        forward_backward_time = 0.
        bar = tqdm(self.train_loader) if stdout else self.train_loader
        for langs, states, actions, timesteps, dones, attention_mask in bar:
            states = states.float().to(self.device)
            actions = actions.float().to(self.device)
            timesteps = timesteps.long().to(self.device)
            dones = dones.long().to(self.device)
            attention_mask = attention_mask.long().to(self.device)

            if discrete:
                action_targets = actions.clone().detach().long()
                actions = F.one_hot(actions.long(), action_dim).float()
            else:
                action_targets = actions.clone().detach()

            forward_start = time.time()
            # augment image state
            if hasattr(self.train_loader.dataset, "aug"):
                states[attention_mask.bool()] = self.train_loader.dataset.aug(states[attention_mask.bool()])

            outputs = self.model(langs, states, actions, timesteps, attention_mask)
            losses = model.loss(outputs, action_targets, attention_mask)
            for key, loss in losses.items():
                train_losses[key].append(loss.item())

            self.optimizer.zero_grad()
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.25)
            self.optimizer.step()

            forward_backward_time += time.time() - forward_start

            model.step()
            if self.scheduler is not None:
                self.scheduler.step()

            if model.method == "hrl":
                for idx in outputs["option_indices"][outputs["option_masks"].bool()]:
                    option_stats[idx.item()] += 1
                
        logs["time/train"] = time.time() - train_start
        logs["time/data"] = logs["time/train"] - forward_backward_time
        logs["time/total"] = time.time() - self.start_time
        for key, loss in train_losses.items():
            logs[f"train/{key}"] = np.mean(loss)
        logs["train/lr"] = self.optimizer.param_groups[0]['lr']
        if model.lang_reconstruct:
            logs["train/lang_recon_coef"] = model.lang_recon_loss_coef
            if model.lang_reconstructor.loss_type == "clip":
                logs["train/lang_recon_temp"] = model.lang_reconstructor.logit_scale.exp().item()

        if model.method == "hrl":
            try:
                logs["train/vq_lr"] = self.optimizer.param_groups[1]['lr']
            except IndexError:
                pass
            logs["train/option_prior_ent"] = outputs["option_prior_ent"].item()
            logs["train/option_prior_mi"] = outputs["option_prior_mi"].item()

            total_num = sum(option_stats.values())
            for key, value in option_stats.items():
                option_stats[key] = value / total_num
            logs["train/option_dist"] = plot_hist(option_stats, rot_x=False)
            logs["train/option_ent"] = entropy(np.array(list(option_stats.values())))

        if iter_num % self.eval_interval == 0:
            eval_start = time.time()

            self.model.eval()
            eval_outputs = self.evaluate(iter_num, stdout=stdout)
            for key, value in eval_outputs["online"].items():
                if "misc" in key:
                    logs[f"eval_{key}"] = value
                else:
                    logs[f"eval/{key}"] = value
            if eval_outputs["offline"] is not None:
                for key, value in eval_outputs["offline"].items():
                    logs[f"validation/{key}"] = value
            
            logs["time/eval"] = time.time() - eval_start

            if self.log_dir is not None:
                if eval_outputs["offline"] is not None:
                    eval_outputs_cat = {}
                    for key, value in eval_outputs["online"].items():
                        if "misc" in key:
                            eval_outputs_cat[f"eval_{key}"] = value
                        else:
                            eval_outputs_cat[f"eval_online/{key}"] = value
                    for key, value in eval_outputs["offline"].items():
                        eval_outputs_cat[f"eval_offline/{key}"] = value
                    logkv(iter_num, eval_outputs_cat, os.path.join(self.log_dir, "eval.csv"))
                else:
                    logkv(iter_num, eval_outputs["online"], os.path.join(self.log_dir, "eval.csv"))
        
        if iter_num == 1 or iter_num % self.log_interval == 0:
            if stdout:
                print(f"############ Iteration {iter_num} ############")
                for key, value in logs.items():
                    print(f"{key}: {value}")
            
            if self.log_dir is not None:
                train_outputs= {k[6:]: v for k, v in logs.items() if k.startswith("train/")}
                logkv(iter_num, train_outputs, os.path.join(self.log_dir, "train.csv"))

        return logs
    
    @torch.no_grad()
    def evaluate(self, iter_num: int, stdout: bool = True) -> Dict[str, float]:
        model = self.model
        if hasattr(model, "module"):
            model = model.module
        
        instrs_dict = {}
        if model.method == "hrl":
            num_options = model.encoder.num_options
            instrs_dict = {i: [] for i in range(num_options)}
            
        if "BabyAI" in self.env_name:
            raise NotImplementedError
            
        elif self.env_name == "LorlEnv-v0":
            max_ep_len = self.train_loader.dataset.max_length

            lengths, returns, success = [], [], []
            instr_wise_stats = {k: [] for k in LORL_EVAL_INSTRS.keys()}
            
            if isinstance(self.env, Union[SubprocVectorEnv, ConcatVectorEnv]):
                bar = range(1, self.num_eval_episodes + 1, self.eval_parallel)
                bar = tqdm(bar, desc='Evaluation on seen tasks') if stdout else bar
                for i in bar:
                    for orig_instr, rephrasals in LORL_EVAL_INSTRS.items():
                        instr_list = rephrasals['seen']
                        for instr in instr_list:
                            eval_output = eval_episode_parallel(self.env, self.env_name, instr, orig_instr, model, 
                                                                max_ep_len, instrs_dict, self.device)

                            returns.extend(eval_output["episode_return"])
                            lengths.extend(eval_output["episode_length"])
                            success.extend(eval_output["success"])
                            instr_wise_stats[orig_instr].extend(eval_output["success"])
            else:
                bar = range(1, self.num_eval_episodes + 1)
                bar = tqdm(bar, desc='Evaluation on seen tasks') if stdout else bar
                for i in bar:
                    for orig_instr, rephrasals in LORL_EVAL_INSTRS.items():
                        instr_list = rephrasals['seen']
                        for instr in instr_list:
                            eval_output = eval_episode(self.env, self.env_name, instr, orig_instr, model, 
                                                       max_ep_len, instrs_dict, self.device)

                            returns.append(eval_output["episode_return"])
                            lengths.append(eval_output["episode_length"])
                            success.append(eval_output["success"])
                            instr_wise_stats[orig_instr].append(eval_output["success"])
            
            instr_wise_stats = {k: np.mean(instr_wise_stats[k]) for k in instr_wise_stats.keys()}

            metrics = {
                f'length_mean': np.mean(lengths),
                f'return_mean': np.mean(returns),
                f'success_rate': np.mean(success),
                f'instr_wise': plot_hist(instr_wise_stats),
            }
            
            for k, v in instr_wise_stats.items():
                metrics['success_rate_' + '_'.join(k.split())] = v

            if model.method == "hrl" and model.encoder.use_vq and self.use_wandb:
                viz_matrix_instr(instrs_dict, num_options, iter_num)
              
        elif self.env_name == "Kitchen-v0":
            # evaluation on training tasks
            lengths, returns, success = [], [], []

            if isinstance(self.env, Union[SubprocVectorEnv, ConcatVectorEnv]):
                bar = KITCHEN_TRAIN_INSTRS
                bar = tqdm(bar, desc='Evaluation on training tasks') if stdout else bar
                for instr in bar:
                    for i in range(1, self.num_eval_episodes + 1, self.eval_parallel):
                        eval_output = eval_episode_parallel(self.env, self.env_name, instr, instr,
                                                            model, 300, instrs_dict, self.device)

                        returns.extend(eval_output["episode_return"])
                        lengths.extend(eval_output["episode_length"])
                        success.extend(eval_output["success"])
            else:
                bar = KITCHEN_TRAIN_INSTRS
                bar = tqdm(bar, desc='Evaluation on training tasks') if stdout else bar
                for instr in bar:
                    for i in range(1, self.num_eval_episodes + 1):
                        eval_output = eval_episode(self.env, self.env_name, instr, instr, model,
                                                   300, instrs_dict, self.device)

                        returns.append(eval_output["episode_return"])
                        lengths.append(eval_output["episode_length"])
                        success.append(eval_output["success"])
            
            metrics = {
                'length_seen': np.mean(lengths),
                'return_seen': np.mean(returns),
                'success_seen': np.mean(success),
            }

            # detailed results
            k_subgoals = [
                np.mean(np.array(returns) == 1),
                np.mean(np.array(returns) == 2),
                np.mean(np.array(returns) == 3),
                np.mean(np.array(returns) == 4),
            ]
            metrics["misc/return_seen_4"] = k_subgoals[3]
            metrics["misc/return_seen_3"] = k_subgoals[2] + metrics["misc/return_seen_4"]
            metrics["misc/return_seen_2"] = k_subgoals[1] + metrics["misc/return_seen_3"]
            metrics["misc/return_seen_1"] = k_subgoals[0] + metrics["misc/return_seen_2"]

            # evaluation on test tasks
            lengths, returns, success = [], [], []
            instr_wise_success = {kitchen_get_task_id(k): [] for k in KITCHEN_TEST_INSTRS}
            instr_wise_returns = {kitchen_get_task_id(k): [] for k in KITCHEN_TEST_INSTRS}

            if isinstance(self.env, Union[SubprocVectorEnv, ConcatVectorEnv]):
                bar = KITCHEN_TEST_INSTRS
                bar = tqdm(bar, desc='Evaluation on test tasks') if stdout else bar
                for instr in bar:
                    for i in range(1, self.num_eval_episodes + 1, self.eval_parallel):
                        eval_output = eval_episode_parallel(self.env, self.env_name, instr, instr,
                                                            model, 300, instrs_dict, self.device)

                        returns.extend(eval_output["episode_return"])
                        lengths.extend(eval_output["episode_length"])
                        success.extend(eval_output["success"])
                        instr_wise_success[kitchen_get_task_id(instr)].extend(eval_output["success"])
                        instr_wise_returns[kitchen_get_task_id(instr)].extend(eval_output["episode_return"])
            else:
                bar = KITCHEN_TEST_INSTRS
                bar = tqdm(bar, desc='Evaluation on test tasks') if stdout else bar
                for instr in bar:
                    for i in range(1, self.num_eval_episodes + 1):
                        eval_output = eval_episode(self.env, self.env_name, instr, instr, model,
                                                   300, instrs_dict, self.device)

                        returns.append(eval_output["episode_return"])
                        lengths.append(eval_output["episode_length"])
                        success.append(eval_output["success"])
                        instr_wise_success[kitchen_get_task_id(instr)].append(eval_output["success"])
                        instr_wise_returns[kitchen_get_task_id(instr)].append(eval_output["episode_return"])

            instr_wise_k_subgoals = {k: [
                np.mean(np.array(instr_wise_returns[k]) == 1),
                np.mean(np.array(instr_wise_returns[k]) == 2),
                np.mean(np.array(instr_wise_returns[k]) == 3),
                np.mean(np.array(instr_wise_returns[k]) == 4),
            ] for k in instr_wise_returns.keys()}

            instr_wise_success = {k: np.mean(v) for k, v in instr_wise_success.items()}
            instr_wise_returns = {k: np.mean(v) for k, v in instr_wise_returns.items()}
            
            metrics.update({
                'length_unseen': np.mean(lengths),
                'return_unseen': np.mean(returns),
                'success_unseen': np.mean(success),
                'instr_wise_success': plot_hist(instr_wise_success),
                'instr_wise_returns': plot_hist(instr_wise_returns),
            })

            for k, v in instr_wise_success.items():
                metrics['success_unseen_' + k] = v
            for k, v in instr_wise_returns.items():
                metrics['returns_unseen_' + k] = v
            for k, v in instr_wise_k_subgoals.items():
                metrics[f'misc/return_unseen_{k}_4'] = v[3]
                metrics[f'misc/return_unseen_{k}_3'] = v[2] + metrics[f'misc/return_unseen_{k}_4']
                metrics[f'misc/return_unseen_{k}_2'] = v[1] + metrics[f'misc/return_unseen_{k}_3']
                metrics[f'misc/return_unseen_{k}_1'] = v[0] + metrics[f'misc/return_unseen_{k}_2']
            
            if model.method == "hrl" and model.encoder.use_vq and self.use_wandb:
                viz_matrix_instr(instrs_dict, num_options, iter_num)
        
        else:
            raise ValueError(f"Unknown env name {self.env_name}.")
        
        metrics_offline = None

        return {"online": metrics, "offline": metrics_offline}

    def save(self, iter_num: int, filepath: str, config: DictConfig):
        model = self.model
        if hasattr(self.model, 'module'):
            model = self.model.module

        model_state_dict = model.state_dict()
        # if model.train_lm:
        if getattr(model, "train_lm", False):
            model_state_dict = {
                k: v for k, v in model_state_dict.items() 
                if not k.startswith("lang_reconstructor.lm")
            }
        else:
            model_state_dict = {
                k: v for k, v in model_state_dict.items() if not (
                k.startswith('lm') or k.startswith("lang_reconstructor.lm"))
            }

        torch.save({'model': model_state_dict,
                    'optimizer': self.optimizer.state_dict(),
                    'scheduler': self.scheduler.state_dict(),
                    'iter_num': iter_num,
                    'train_dataset_max_length': self.train_loader.dataset.max_length,
                    'config': config}, filepath)

    def load(self, filepath):
        checkpoint = torch.load(filepath)
        self.model.load_state_dict(checkpoint['model'], strict=False)
        return {
            'iter_num': checkpoint['iter_num'], 
            'train_dataset_max_length': checkpoint['train_dataset_max_length'], 
            'config': checkpoint['config']
        }
    
    def load_options(self, filepath):
        checkpoint = torch.load(filepath)
        encoder_dict = {k[8:]: v for k, v in checkpoint['model'].items() if k.startswith('encoder')}
        decoder_dict = {k[8:]: v for k, v in checkpoint['model'].items() if k.startswith('decoder')}
        self.model.encoder.load_state_dict(encoder_dict)
        self.model.decoder.load_state_dict(decoder_dict)

        self.model.encoder.pretrained_vq = True

        return {
            'iter_num': checkpoint['iter_num'], 
            'train_dataset_max_length': checkpoint['train_dataset_max_length'], 
            'config': checkpoint['config']
        }


def eval_episode(
    env: Wrapper,
    env_name: str,
    instr: str,
    orig_instr: str,
    model: HRLModel,
    max_ep_len: int,
    instrs_dict: Optional[Dict[int, list]] = None,
    device: str = "cpu",
    render: bool = False,
    render_path: Optional[str] = None,
    embeds_dict: Optional[Dict[str, list]] = None,
) -> Dict[str, Any]:
    observation, _ = env.reset(instr, orig_instr)
    cur_state, lang = observation['state'], observation['lang']

    state_dim = env.state_dim
    action_dim = env.action_dim
    discrete = model.discrete_act
    if not discrete:
        action_lb = torch.from_numpy(env.action_space.low).to(device)
        action_ub = torch.from_numpy(env.action_space.high).to(device)

    cur_state = torch.from_numpy(cur_state.copy()).to(device)
    # state_dim = cur_state.shape if len(cur_state.shape) > 1 else cur_state.shape[0]

    if isinstance(state_dim, tuple):
        states = cur_state.reshape(1, 1, *state_dim)
    else:
        states = cur_state.reshape(1, 1, state_dim)

    actions = torch.zeros((1, 0, action_dim), device=device, dtype=torch.float32)
    timesteps = torch.tensor(0, device=device, dtype=torch.long).reshape(1, 1)

    episode_return, episode_length, success = 0, 0, 0
    imgs, options_list = [], []

    if model.use_lang:
        with torch.no_grad():
            lm_embeddings, lm_attn_mask = model.lm(lang)
    else:
        lm_embeddings, lm_attn_mask = None, None

    option = torch.empty(1, model.option_dim, device=device)
    index = torch.empty(1, dtype=torch.long, device=device)
    for t in range(max_ep_len):
        # add dummy action
        actions = torch.cat([actions, torch.zeros((1, 1, action_dim), device=device)], dim=1)
        attention_mask = torch.ones_like(timesteps).long()
        action, option, index, hidden_state = model.get_action(
            states, actions, timesteps, attention_mask, lm_embeddings=lm_embeddings, 
            lm_attn_mask=lm_attn_mask, last_options=option, last_indices=index)

        if index is not None:
            options_list.append(index.item())

        if model.discrete_act:
            actions[:, -1] = F.one_hot(action, action_dim)
        else:
            action = torch.clamp(action, action_lb, action_ub)
            actions[:, -1] = action

        action = action.detach().cpu().numpy()
        # assert action in env.action_space, "Transformer predicted action outside env action space"

        if render:
            if env_name == "LorlEnv-v0":
                img = env.get_image(512, 512)
            elif env_name == "Kitchen-v0":
                img = env.render(mode="rgb_array")
                H, W = img.shape[:2]
                img = cv2.resize(img, (W // 4, H // 4))
            else:
                raise NotImplementedError

            if index is not None:
                img = cv2.putText(img, f"Option: {index.item()}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, 
                                  (0, 255, 0), 2, cv2.LINE_AA)
            imgs.append(img)
        
        if embeds_dict is not None and hidden_state[0].any():
            assert t % model.horizon == 0, "Embeds dict should be updated at horizon"
            embeds_dict[instr].append(hidden_state[0].detach().cpu().numpy())

        obs, reward, done, info = env.step(action[0])
        state, lang = obs['state'], obs['lang']
            
        if isinstance(state_dim, tuple):
            cur_state = torch.from_numpy(state.copy()).to(device=device).reshape(1, *state_dim)
        else:
            cur_state = torch.from_numpy(state).to(device=device).reshape(1, state_dim)
        states = torch.cat([states, cur_state.unsqueeze(1)], dim=1)
        timesteps = torch.cat([timesteps,
            torch.ones((1, 1), device=device, dtype=torch.long) * (t + 1)], dim=1)

        episode_return += reward
        episode_length += 1

        if done:
            success = info.get('success', -1)
            break
    
    if render: # add last frame
        if env_name == "LorlEnv-v0":
            img = env.get_image(512, 512)
        elif env_name == "Kitchen-v0":
            img = env.render(mode="rgb_array")
            H, W = img.shape[:2]
            img = cv2.resize(img, (W // 4, H // 4))
        else:
            raise NotImplementedError

        if index is not None:
            img = cv2.putText(img, f"Option: {index.item()}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, 
                              (0, 255, 0), 2, cv2.LINE_AA)
        imgs.append(img)

    if options_list and model.use_lang and model.encoder.use_vq:
        options_list = np.array(options_list)[::model.horizon]

        if env_name == "LorlEnv-v0" and instrs_dict is not None:
            for o in options_list:
                if orig_instr in LORL_INSTRS_ABBR:
                    instrs_dict[o].append(LORL_INSTRS_ABBR[orig_instr])
        elif env_name == "Kitchen-v0" and instrs_dict is not None:
            for o in options_list:
                elements = kitchen_get_task_elements(orig_instr)
                instrs_dict[o].extend(elements)
    
    if render:
        assert render_path is not None, "Please provide render_path to save images"
        if env_name == "LorlEnv-v0":
            imageio.mimsave(render_path + f"-{int(success)}.mp4", imgs, fps=15)
        else: # Kitchen-v0
            imageio.mimsave(render_path + f"-{int(episode_return)}.mp4", imgs, fps=30)

    return {
        "episode_return": episode_return,
        "episode_length": episode_length,
        "success": success,
        "lang": lang,
        "options_list": options_list,
        "instrs_dict": instrs_dict,
    }


def eval_episode_parallel(
    venv: SubprocVectorEnv,
    env_name: str,
    instr: str,
    orig_instr: str,
    model: HRLModel,
    max_ep_len: int,
    instrs_dict: Optional[Dict[int, list]] = None,
    device: str = "cpu",
    render: bool = False,
    render_path: Optional[List[str]] = None,
) -> Dict[str, Any]:
    venv.reset(instr=instr, orig_instr=orig_instr)
    observation = venv.observe()[1]
    cur_state, lang = observation["state"], instr

    if len(venv.ob_space["state"].shape) > 1:
        state_dim = tuple(venv.ob_space["state"].shape)
    else:
        state_dim = venv.ob_space["state"].shape[0]
    action_dim = venv.ac_space.shape[0]
    discrete = model.discrete_act
    if not discrete:
        action_lb = torch.from_numpy(venv.ac_space.low).to(device)
        action_ub = torch.from_numpy(venv.ac_space.high).to(device)
    
    cur_state = torch.as_tensor(cur_state, device=device).float()

    if isinstance(state_dim, tuple):
        states = cur_state.reshape(venv.num, 1, *state_dim)
    else:
        states = cur_state.reshape(venv.num, 1, state_dim)
    
    actions = torch.zeros((venv.num, 0, action_dim), device=device, dtype=torch.float32)
    timesteps = torch.zeros((venv.num, 1), device=device, dtype=torch.long)

    episode_return, episode_length, success = np.zeros(venv.num), np.zeros(venv.num), np.zeros(venv.num)
    options_list = [[] for _ in range(venv.num)]
    imgs = [[] for _ in range(venv.num)]

    if model.use_lang:
        with torch.no_grad():
            lm_embeddings, lm_attn_mask = model.lm(lang)
            lm_embeddings = lm_embeddings.repeat(venv.num, 1, 1)
            lm_attn_mask = lm_attn_mask.repeat(venv.num, 1)
    else:
        lm_embeddings, lm_attn_mask = None, None

    done_mask = np.zeros(venv.num, dtype=bool)
    option = torch.empty(venv.num, model.option_dim, device=device)
    index = torch.empty(venv.num, dtype=torch.long, device=device)
    for t in range(max_ep_len):
        actions = torch.cat([actions, torch.zeros((venv.num, 1, action_dim), device=device)], dim=1)
        attention_mask = torch.ones_like(timesteps).long()
        action, option, index, hidden_state = model.get_action(
            states, actions, timesteps, attention_mask, lm_embeddings=lm_embeddings, 
            lm_attn_mask=lm_attn_mask, last_options=option, last_indices=index)
        
        if index is not None:
            for i, idx in enumerate(index):
                if not done_mask[i]:
                    options_list[i].append(idx.item())
        
        if model.discrete_act:
            actions[:, -1] = F.one_hot(action, action_dim)
        else:
            action = torch.clamp(action, action_lb, action_ub)
            actions[:, -1] = action
        
        action = action.detach().cpu().numpy()

        if render:
            if env_name == "Kitchen-v0":
                cur_imgs = venv.callmethod("render", mode="rgb_array")
                H, W = cur_imgs[0].shape[:2]
                cur_imgs = [cv2.resize(img, (W // 4, H // 4)) for img in cur_imgs]
            else:
                raise NotImplementedError

            if index is not None:
                for i in range(len(cur_imgs)):
                    cur_imgs[i] = cv2.putText(cur_imgs[i], f"Option: {index[i].item()}", 
                                              (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, 
                                              (0, 255, 0), 2, cv2.LINE_AA)
            
            for i in np.where(~done_mask)[0]:
                imgs[i].append(cur_imgs[i])

        venv.act(action)
        reward, obs, done, _ = venv.observe()
        state = obs["state"]

        if isinstance(state_dim, tuple):
            cur_state = torch.as_tensor(state, device=device).float().reshape(venv.num, 1, *state_dim)
        else:
            cur_state = torch.as_tensor(state, device=device).float().reshape(venv.num, 1, state_dim)
        states = torch.cat([states, cur_state], dim=1)
        timesteps = torch.cat([timesteps,
            torch.ones((venv.num, 1), device=device, dtype=torch.long) * (t + 1)], dim=1)
        
        episode_return[~done_mask] += reward[~done_mask]
        episode_length[~done_mask] += 1

        valid_done = done & ~done_mask
        if valid_done.any():
            valid_done_indices = np.where(valid_done)[0]
            valid_done_info = venv.get_info(valid_done_indices)
            success[valid_done_indices] = [info['success'] for info in valid_done_info]

            done_mask[valid_done_indices] = True
        
        if done_mask.all():
            break

    if options_list[0] and model.use_lang:
        options_list_flatten = []
        for o_list in options_list:
            options_list_flatten.extend(np.array(o_list)[::model.horizon])
        
        if env_name == "LorlEnv-v0" and instrs_dict is not None:
            for o in options_list_flatten:
                if orig_instr in LORL_INSTRS_ABBR:
                    instrs_dict[o].append(LORL_INSTRS_ABBR[orig_instr])
        elif env_name == "Kitchen-v0" and instrs_dict is not None:
            for o in options_list_flatten:
                elements = kitchen_get_task_elements(orig_instr)
                instrs_dict[o].extend(elements)
    
    if render:
        assert render_path is not None, "Please provide render_path to save images"
        assert len(render_path) == len(imgs), "Number of render paths should match number of episodes"
        for i, img_list in enumerate(imgs):
            if env_name == "LorlEnv-v0":
                imageio.mimsave(render_path[i] + f"-{int(success[i])}.mp4", img_list, fps=15)
            else: # Kitchen-v0
                imageio.mimsave(render_path[i] + f"-{int(episode_return[i])}.mp4", img_list, fps=30)
    
    return {
        "episode_return": episode_return,
        "episode_length": episode_length,
        "success": success,
        "lang": lang,
        "options_list": options_list,
        "instrs_dict": instrs_dict,
    }

def logkv(iter_num: int, x: Dict, filename: str):
    log_ks, log_vs = ["iter"], [str(iter_num)]
    for k, v in x.items():
        if isinstance(v, int) or isinstance(v, float):
            log_ks.append(k)
            log_vs.append(str(v))
    
    with open(filename, "a") as f:
        if f.tell() == 0:
            f.write(",".join(log_ks) + "\n")
        f.write(",".join(log_vs) + "\n")
