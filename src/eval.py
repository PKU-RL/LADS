import argparse
import math
import os
import random
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict

import gym
import lorl_env
import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.env.utils import (KITCHEN_TEST_INSTRS, KITCHEN_TRAIN_INSTRS,
                           LORL_COMPOSITION_INSTRS, LORL_EVAL_INSTRS,
                           kitchen_get_task_elements)
from src.env.wrapper import Wrapper
from src.hrl_model import HRLModel
from src.main import make_env
from src.trainer import eval_episode, eval_episode_parallel
from src.utils.expert_dataset import ExpertDataset
from src.utils.viz import viz_embed


@torch.no_grad()
def eval(
    args: DictConfig,
    model_state_dict: Dict[str, Any],
    num_eval_episodes: int = 100,
    num_parallel: int = 1,
    composition: bool = False,
    rephrasal: bool = False,
    render: bool = False,
    seed: int = 0,
):
    # train_dataset_args = dict(args.train_dataset)
    # train_dataset = ExpertDataset(**train_dataset_args, use_state=args.env.use_state)
    # train_loader = DataLoader(train_dataset, args.batch_size, shuffle=True, pin_memory=True, drop_last=True)
    # save loading time
    if args.env.name == "LorlEnv-v0":
        MAX_LENGTH = 20
    elif args.env.name == "Kitchen-v0":
        MAX_LENGTH = 409
    else:
        raise ValueError
    state_mean, state_std = 0., 1.

    # state_dim, action_dim = args.env.state_dim, args.env.action_dim
    env_name = args.env.eval_env if args.env.eval_env else args.env.name
    print(f"--> Testing on {env_name}")

    env = make_env(env_name, args.env.use_state, state_mean, state_std, num_parallel, 
                   args.env.get("use_subproc", True), seed, args.trainer.device, 
                   args.env.get("image_encoder", False), args.env.get("use_joint_state", False))
    try:
        state_dim, action_dim = env.observation_space["state"].shape, env.action_space.shape[0]
    except AttributeError:
        state_dim, action_dim = env.ob_space["state"].shape, env.ac_space.shape[0]
    state_dim = state_dim[0] if len(state_dim) == 1 else state_dim

    if args.model.horizon == "max":
        args.model.horizon = MAX_LENGTH
    
    encoder_args, decoder_args, lang_recon_args = {}, {}, {}
    if args.method == "hrl":
        encoder_args = dict(args.encoder)
        encoder_args["option_dim"] = args.option_dim
        encoder_args["codebook_dim"] = args.codebook_dim
        encoder_args["num_options"] = args.num_options

        decoder_args = dict(args.decoder)
        decoder_args["output_size"] = action_dim
        decoder_args["option_dim"] = args.option_dim

        lang_recon_args = dict(args.lang_reconstructor)
        num_subseq = math.ceil(MAX_LENGTH / args.model.horizon)
        lang_recon_args["input_size"] = args.option_dim
        lang_recon_args["input_num"] = num_subseq
        lang_recon_args["device"] = args.trainer.device
    
    decision_transformer_args = {"state_dim": state_dim,
                                 "action_dim": action_dim,
                                 "hidden_size": args.dt.hidden_size,
                                 "use_lang": args.use_lang,
                                 "lang_attn": args.lang_attn,
                                 "predict_act": args.method != "hrl",
                                 "discrete_act": args.env.discrete,
                                 "spec_init": args.spec_init,
                                 "predict_opt": args.method == "hrl",
                                 "option_dim": args.option_dim,
                                 "max_length": MAX_LENGTH,
                                 "max_ep_len": MAX_LENGTH * args.env.eval_episode_factor,
                                 "n_layer": args.dt.n_layer,
                                 "n_head": args.dt.n_head,
                                 "activation_function": args.dt.activation_function,
                                 "n_positions": args.dt.n_positions,
                                 "n_ctx": args.dt.n_positions,
                                 "resid_pdrop": args.dt.dropout,
                                 "attn_pdrop": args.dt.dropout,
                                 }
    hrl_model_args = dict(args.model)

    model = HRLModel(env_name,
                     decision_transformer_args,
                     lang_recon_args=lang_recon_args,
                     encoder_args=encoder_args,
                     decoder_args=decoder_args,
                     device=args.trainer.device,
                     **hrl_model_args)
    
    if args.parallel:
        model = torch.nn.DataParallel(model).to(args.trainer.device)
    else:
        model = model.to(args.trainer.device)

    model.load(model_state_dict)
    model.eval()

    if hasattr(model, "module"):
        model = model.module

    words_dict = {}
    if model.method == "hrl":
        num_options = model.encoder.num_options
        words_dict = {i: [] for i in range(num_options)}
    
    max_ep_len = MAX_LENGTH

    if composition:
        eval_composition(env, env_name, model, num_eval_episodes, num_parallel, max_ep_len, 
                         words_dict, args.trainer.device, render)
    else:
        assert env_name == "LorlEnv-v0", "Only LORL environment supported for atomic evaluation"
        eval_atom(env, env_name, model, num_eval_episodes, num_parallel, rephrasal, max_ep_len, 
                  words_dict, args.trainer.device, render)


def eval_atom(
    env: gym.Env,
    env_name: str,
    model: HRLModel,
    num_eval_episodes: int,
    num_parallel: int,
    rephrasal: bool,
    max_ep_len: int,
    words_dict: Dict[int, Any],
    device: str = "cpu",
    render: bool = False,
):
    if render:
        render_path = os.path.join("data", "videos", f"eval_{env_name}")
        render_path = os.path.join(render_path, datetime.now().strftime("%m%d_%H%M%S"))
        os.makedirs(render_path, exist_ok=True)
    else:
        render_path = None

    lengths, returns, success = [], [], []
    instr_wise_stats = {k: [] for k in LORL_EVAL_INSTRS.keys()}
    rephrasal_wise_stats = {k: [] for k in [
        'seen', 'unseen verb', 'unseen noun', 'unseen verb noun', 'human']}
    embeds_dict = defaultdict(list)
    
    if render:
        for orig_instr in instr_wise_stats.keys():
            os.makedirs(os.path.join(render_path, orig_instr), exist_ok=True)

    if isinstance(env, Wrapper):
        for i in tqdm(range(1, num_eval_episodes + 1)):
            for orig_instr, rephrasals in LORL_EVAL_INSTRS.items():
                for rephrasal_type, instr_list in rephrasals.items():
                    if not rephrasal and rephrasal_type != "seen":
                        continue

                    for instr in instr_list:
                        render_path_ = None
                        if render:
                            render_path_ = os.path.join(render_path, orig_instr, f"{instr}-{i}")

                        eval_output = eval_episode(env, env_name, instr, orig_instr, model, max_ep_len, 
                                                   words_dict, device, render, render_path_, embeds_dict)
                        returns.append(eval_output["episode_return"])
                        lengths.append(eval_output["episode_length"])
                        success.append(eval_output["success"])
                        if rephrasal_type == "seen":
                            instr_wise_stats[orig_instr].append(eval_output["success"])
                        rephrasal_wise_stats[rephrasal_type].append(eval_output["success"])
    else:
        for i in tqdm(range(1, num_eval_episodes + 1, num_parallel)):
            for orig_instr, rephrasals in LORL_EVAL_INSTRS.items():
                for rephrasal_type, instr_list in rephrasals.items():
                    if not rephrasal and rephrasal_type != "seen":
                        continue

                    for instr in instr_list:
                        render_path_ = None
                        if render:
                            render_path_ = [
                                os.path.join(render_path, orig_instr, f"{instr}-{i+j}") 
                                for j in range(num_parallel)
                            ]

                        eval_output = eval_episode_parallel(env, env_name, instr, orig_instr, model, 
                                                            max_ep_len, words_dict, device, render,
                                                            render_path_)
                        returns.extend(eval_output["episode_return"])
                        lengths.extend(eval_output["episode_length"])
                        success.extend(eval_output["success"])
                        if rephrasal_type == "seen":
                            instr_wise_stats[orig_instr].extend(eval_output["success"])
                        rephrasal_wise_stats[rephrasal_type].extend(eval_output["success"])

    instr_wise_stats = {k: np.mean(instr_wise_stats[k]) for k in instr_wise_stats.keys()}
    rephrasal_wise_stats = {k: np.mean(rephrasal_wise_stats[k]) for k in rephrasal_wise_stats.keys()}

    print(f"Success rate: {np.mean(success):.4f}, "
          f"Return: {np.mean(returns):.4f}, "
          f"Length: {np.mean(lengths):.4f}")
    
    print("##### Instruction-wise success rate #####")
    for instr, success_rate in instr_wise_stats.items():
        print(f"{instr}: {success_rate:.4f} ", end="")
    print("")

    print("##### Rephrasal-wise success rate #####")
    for rephrasal_type, success_rate in rephrasal_wise_stats.items():
        print(f"{rephrasal_type}: {success_rate:.4f} ", end="")
    print("")

    if embeds_dict:
        viz_embed(embeds_dict, render_path)


def eval_composition(
    env: gym.Env,
    env_name: str,
    model: HRLModel,
    num_eval_episodes: int,
    num_parallel: int,
    max_ep_len: int,
    words_dict: Dict[int, Any],
    device: str = "cpu",
    render: bool = False,
):
    if render:
        render_path = os.path.join("data", "videos", f"eval_{env_name}")
        render_path = os.path.join(render_path, datetime.now().strftime("%m%d_%H%M%S"))
        os.makedirs(render_path, exist_ok=True)
    
    if env_name == "LorlEnv-v0":
        lengths, returns, success = [], [], []
        instr_wise_stats = {k: [] for k in LORL_COMPOSITION_INSTRS}

        if isinstance(env, Wrapper):
            for i in tqdm(range(1, num_eval_episodes + 1)):
                for orig_instr in LORL_COMPOSITION_INSTRS:
                    eval_output = eval_episode(env, env_name, orig_instr, orig_instr, model, 
                                               max_ep_len * 2, words_dict, device)
                    returns.append(eval_output["episode_return"])
                    lengths.append(eval_output["episode_length"])
                    success.append(eval_output["success"])
                    instr_wise_stats[orig_instr].append(eval_output["success"])
        else:
            for i in tqdm(range(1, num_eval_episodes + 1, num_parallel)):
                for orig_instr in LORL_COMPOSITION_INSTRS:
                    eval_output = eval_episode_parallel(env, env_name, orig_instr, orig_instr, model, 
                                                        max_ep_len * 2, words_dict, device)
                    returns.extend(eval_output["episode_return"])
                    lengths.extend(eval_output["episode_length"])
                    success.extend(eval_output["success"])
                    instr_wise_stats[orig_instr].extend(eval_output["success"])
        
        instr_wise_stats = {k: np.mean(instr_wise_stats[k]) for k in instr_wise_stats.keys()}
        
        print(f"Success rate: {np.mean(success):.4f}, "
            f"Return: {np.mean(returns):.4f}, "
            f"Length: {np.mean(lengths):.4f}")
        
        print("##### Instruction-wise success rate #####")
        for instr, success_rate in instr_wise_stats.items():
            print(f"{instr}: {success_rate:.4f} ", end="")
        print("")

    elif env_name == "Kitchen-v0":
        lengths, returns, success = [], [], []

        if render:
            instrs = [" -> ".join(kitchen_get_task_elements(k)) for k in KITCHEN_TRAIN_INSTRS]
            for instr in instrs:
                os.makedirs(os.path.join(render_path, f"{instr}"), exist_ok=True)

        tbar = tqdm(KITCHEN_TRAIN_INSTRS, desc="Evaluating on seen tasks")
        if isinstance(env, Wrapper):
            for instr in tbar:
                for i in range(1, num_eval_episodes + 1):
                    render_path_ = None
                    if render:
                        task_elements = kitchen_get_task_elements(instr)
                        render_path_ = os.path.join(render_path, " -> ".join(task_elements), str(i))
                    
                    eval_output = eval_episode(env, env_name, instr, instr, model, 300, 
                                               words_dict, device, render, render_path_)
                    lengths.append(eval_output["episode_length"])
                    returns.append(eval_output["episode_return"])
                    success.append(eval_output["success"])

                    tbar.set_postfix({"returns": np.mean(returns)})
        else:
            for instr in tbar:
                for i in range(1, num_eval_episodes + 1, num_parallel):
                    render_path_ = None
                    if render:
                        task_elements = kitchen_get_task_elements(instr)
                        render_path_ = [
                            os.path.join(render_path, " -> ".join(task_elements), str(i+j)) 
                            for j in range(num_parallel)
                        ]
                    
                    eval_output = eval_episode_parallel(env, env_name, instr, instr, model,
                                                        300, words_dict, device, render, render_path_)
                    lengths.extend(eval_output["episode_length"])
                    returns.extend(eval_output["episode_return"])
                    success.extend(eval_output["success"])

                    tbar.set_postfix({"returns": np.mean(returns)})
        
        returns = np.array(returns)
        # detailed results
        return_stats = np.array([
            np.mean(returns >= 1),
            np.mean(returns >= 2),
            np.mean(returns >= 3),
            np.mean(returns >= 4),
        ])

        print(f"Success rate: {np.mean(success):.4f}, "
              f"Return: {np.mean(returns):.4f}, "
              f"Length: {np.mean(lengths):.4f}, "
              f"Return stats 1: {return_stats[0]:.4f}, "
              f"Return stats 2: {return_stats[1]:.4f}, "
              f"Return stats 3: {return_stats[2]:.4f}, "
              f"Return stats 4: {return_stats[3]:.4f}.")

        lengths, returns, success = [], [], []
        instr_wise_success = {" -> ".join(kitchen_get_task_elements(k)): [] 
                              for k in KITCHEN_TEST_INSTRS}
        instr_wise_returns = {" -> ".join(kitchen_get_task_elements(k)): [] 
                              for k in KITCHEN_TEST_INSTRS}

        if render:
            for instr in instr_wise_success.keys():
                os.makedirs(os.path.join(render_path, f"{instr}"), exist_ok=True)

        if isinstance(env, Wrapper):
            for instr in tqdm(KITCHEN_TEST_INSTRS, desc="Evaluating on unseen tasks"):
                task_elements = kitchen_get_task_elements(instr)
                for i in range(1, num_eval_episodes * 5 + 1):
                    render_path_ = None
                    if render:
                        render_path_ = os.path.join(render_path, " -> ".join(task_elements), str(i))
                    
                    eval_output = eval_episode(env, env_name, instr, instr, model, 300, 
                                               words_dict, device, render, render_path_)
                    lengths.append(eval_output["episode_length"])
                    returns.append(eval_output["episode_return"])
                    success.append(eval_output["success"])
                    instr_wise_success[" -> ".join(task_elements)].append(eval_output["success"])
                    instr_wise_returns[" -> ".join(task_elements)].append(eval_output["episode_return"])
        else:
            for instr in tqdm(KITCHEN_TEST_INSTRS, desc="Evaluating on unseen tasks"):
                task_elements = kitchen_get_task_elements(instr)
                for i in range(1, num_eval_episodes * 5 + 1, num_parallel):
                    render_path_ = None
                    if render:
                        task_elements = kitchen_get_task_elements(instr)
                        render_path_ = [
                            os.path.join(render_path, " -> ".join(task_elements), str(i+j)) 
                            for j in range(num_parallel)
                        ]
                    
                    eval_output = eval_episode_parallel(env, env_name, instr, instr, model, 
                                                        300, words_dict, device, render, render_path_)
                    lengths.extend(eval_output["episode_length"])
                    returns.extend(eval_output["episode_return"])
                    success.extend(eval_output["success"])
                    instr_wise_success[" -> ".join(task_elements)].extend(eval_output["success"])
                    instr_wise_returns[" -> ".join(task_elements)].extend(eval_output["episode_return"])
        
        instr_wise_return_stats = {k: np.array([
            np.mean(np.array(v) >= 1),
            np.mean(np.array(v) >= 2),
            np.mean(np.array(v) >= 3),
            np.mean(np.array(v) >= 4),
        ]) for k, v in instr_wise_returns.items()}

        instr_wise_success = {k: np.mean(v) for k, v in instr_wise_success.items()}
        instr_wise_returns = {k: np.mean(v) for k, v in instr_wise_returns.items()}

        print(f"Success rate: {np.mean(success):.4f}, "
              f"Return: {np.mean(returns):.4f}, "
              f"Length: {np.mean(lengths):.4f}")
        
        print("##### Instruction-wise success rate #####")
        for instr, success_rate in instr_wise_success.items():
            print(f"{instr}: {success_rate:.4f} ", end="")
        print("")

        print("##### Instruction-wise returns #####")
        for instr, returns in instr_wise_returns.items():
            print(f"{instr}: {returns:.4f} ", end="")
        print("")

        print("##### Instruction-wise return stats #####")
        for instr, return_stats in instr_wise_return_stats.items():
            print(f"{instr}: "
                  f"Return stats 1: {return_stats[0]:.4f}, "
                  f"Return stats 2: {return_stats[1]:.4f}, "
                  f"Return stats 3: {return_stats[2]:.4f}, "
                  f"Return stats 4: {return_stats[3]:.4f}.")
            
    else:
        raise ValueError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--n_episodes", type=int, default=100)
    parser.add_argument("--n_parallel", type=int, default=1)
    parser.add_argument("--composition", action="store_true")
    parser.add_argument("--rephrasal", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    assert args.checkpoint_path is not None, "Checkpoint path required"
    checkpoint = torch.load(args.checkpoint_path)
    model = checkpoint["model"]
    cfg = DictConfig(checkpoint["config"])

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(cfg.trainer.device)
    if device.type == 'cuda' and torch.cuda.is_available() and cfg.cuda_deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    eval(cfg, model, args.n_episodes, args.n_parallel, args.composition, args.rephrasal, args.render, args.seed)


if __name__ == "__main__":
    main()
