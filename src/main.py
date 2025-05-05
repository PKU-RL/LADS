import math
import os
import random
from datetime import datetime
from typing import Any, Union

import gym
import hydra
import lorl_env
import numpy as np
import torch
import wandb
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from src.env.concat import ConcatVectorEnv
from src.env.subproc import SubprocVectorEnv
from src.env.venv import vectorize_gym
from src.env.wrapper import KitchenWrapper, LorlWrapper, Wrapper
from src.hrl_model import HRLModel
from src.trainer import Trainer
from src.utils.expert_dataset import ExpertDataset

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def make_env(
    env_name: str,
    use_state: bool,
    state_mean: np.ndarray,
    state_std: np.ndarray,
    num_parallel: int = 1,
    use_subproc: bool = False,
    seed: int = 69,
    device: Union[str, torch.device] = "cpu",
    # for image Kitchen
    image_encoder: bool = False,
    use_joint_state: bool = False,
    uncondtional: bool = False,
) -> Union[Wrapper, SubprocVectorEnv, ConcatVectorEnv]:
    def _make_gym_env(env_name: str, **kwargs: Any) -> Wrapper:
        if "BabyAI" in env_name:
            raise NotImplementedError
            np.bool = np.bool_
            return BabyAIWrapper(gym.make(env_name), **kwargs)
        if env_name == "LorlEnv-v0":
            return LorlWrapper(gym.make(env_name, img_obs=not use_state), **kwargs)
        if env_name == "Kitchen-v0":
            return KitchenWrapper(gym.make(env_name, img_obs=not use_state), uncond=uncondtional, **kwargs)
        raise ValueError(f"Unknown environment: {env_name}")

    if num_parallel == 1 and env_name == "LorlEnv-v0":
        env = _make_gym_env(env_name, use_state=use_state, state_mean=state_mean, state_std=state_std)
        env.seed(seed) # fixed seed for stable evaluation
        return env
    
    if image_encoder:
        assert env_name == "Kitchen-v0", "Only Kitchen supports image encoder"
        assert not use_state, "Image encoder only works with raw images"

    return vectorize_gym(
        num_parallel,
        env_fn=_make_gym_env,
        env_kwargs={
            "env_name": env_name,
            "use_state": use_state,
            "state_mean": state_mean,
            "state_std": state_std,
        },
        use_subproc=use_subproc if num_parallel > 1 else False,
        seed=seed,
        device=device,
        # for Kitchen
        image_encoder=image_encoder,
        use_joint_state=use_joint_state,
    )


def train(args: DictConfig):
    args.method = args.model.method
    exp_name = f'{args.project_name}-{args.train_dataset.num_trajectories}-{args.method}'
    if args.exp_tag is not None:
        exp_name += f'-{args.exp_tag}'
    args.savepath = os.path.join(args.hydra_base_dir, datetime.now().strftime("%Y-%m-%d"),
                                 f"{exp_name}-{datetime.now().strftime('%H%M%S')}")
    if not os.path.isdir(args.savepath):
        os.makedirs(args.savepath, exist_ok=True)
    with open(os.path.join(args.savepath, "config.yaml"), "w") as f:
        OmegaConf.save(args, f)

    if args.wandb:
        wandb.init(
            name=exp_name,
            group=args.method,
            project=f'LADS_{args.env.name}_{args.proj_name}',
            config=dict(args),
            dir=args.savepath,
        )

    # load dataset
    train_dataset_args = dict(args.train_dataset)
    train_dataset = ExpertDataset(**train_dataset_args, use_state=args.env.use_state)
    train_loader = DataLoader(train_dataset, args.batch_size, shuffle=True, pin_memory=True, drop_last=True,
                              num_workers=16)

    print('=' * 50)
    print(f'Starting new experiment: {args.env.name} {args.train_dataset.num_trajectories}')
    print(f'{len(train_dataset)} trajectories, {train_dataset.total_timesteps} timesteps found')
    print('=' * 50)

    state_dim = args.env.state_dim
    state_dim = eval(state_dim) if isinstance(state_dim, str) else state_dim
    action_dim = args.env.action_dim
    
    if args.env.eval_env:
        env_name = args.env.eval_env
    else:
        env_name = args.env.name
    print(f"--> Testing on {env_name}")

    env = make_env(env_name, args.env.use_state, train_dataset.state_mean, train_dataset.state_std,
                   args.trainer.eval_parallel, args.env.get("use_subproc", True), args.seed, args.trainer.device,
                   args.env.get("image_encoder", False), args.env.get("use_joint_state", False), not args.use_lang)
    
    val_loader = None
    if args.env.eval_offline:
        raise NotImplementedError
    
    print(f'--> Train episode max length: {train_dataset.max_length}')
    if args.model.horizon == "max":
        args.model.horizon = train_dataset.max_length
    
    encoder_args, decoder_args, lang_recon_args = {}, {}, {}
    if args.method == "hrl":
        encoder_args = dict(args.encoder)
        encoder_args["option_dim"] = args.option_dim
        encoder_args["codebook_dim"] = args.codebook_dim
        encoder_args["num_options"] = args.num_options
        encoder_args["spec_init"] = args.spec_init

        decoder_args = dict(args.decoder)
        decoder_args["output_size"] = action_dim
        decoder_args["option_dim"] = args.option_dim
        decoder_args["spec_init"] = args.spec_init

        lang_recon_args = dict(args.lang_reconstructor)
        num_subseq = math.ceil(train_dataset.max_length / args.model.horizon)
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
                                 "num_options": args.num_options,
                                 "max_length": train_dataset.max_length,
                                 "max_ep_len": train_dataset.max_length,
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
                     train_lm=args.train_lm,
                     **hrl_model_args)
    
    if args.parallel:
        model = torch.nn.DataParallel(model).to(args.trainer.device)
    else:
        model = model.to(args.trainer.device)
    
    # remove the language model from the optimizer
    lm_params = [(k, v) for k, v in model.named_parameters() if k.startswith("lm.lm")]
    # model parameters: dt, encoder, decoder, lang recon
    md_params = [(k, v) for k, v in model.named_parameters() if not "lm." in k]

    params_lst = []
    if args.resume and args.load_options:
        params_lst.append({"params": [v for k, v in md_params if k.startswith("dt")]})
    else:
        enc_params = {"params": [v for k, v in md_params if k.startswith("encoder")],
                      "lr": args.enc_learning_rate}
        dec_params = {"params": [v for k, v in md_params if k.startswith("decoder")],
                      "lr": args.dec_learning_rate}
        other_params = {"params": [v for k, v in md_params if (not k.startswith("encoder") and
                                                               not k.startswith("decoder"))]}
        params_lst.extend([other_params, enc_params, dec_params])
    
    if args.train_lm:
        params_lst.append({"params": [v for k, v in lm_params], "lr": args.lm_learning_rate})
    
    optimizer = torch.optim.AdamW(params_lst, lr=args.learning_rate, weight_decay=args.weight_decay)

    def adjust_lr(steps):
        if steps < args.warmup_steps:
            return min((steps + 1) / args.warmup_steps, 1)
        num_decays = (steps + 1) // args.decay_steps
        return args.lr_decay ** (num_decays)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, adjust_lr)

    trainer_args = dict(args.trainer)
    trainer_args["log_interval"] = args.log_interval
    trainer_args["log_dir"] = args.savepath
    trainer = Trainer(model,
                      optimizer,
                      train_loader,
                      scheduler=scheduler,
                      env=env,
                      env_name=env_name,
                      skip_words=args.env.skip_words,
                      val_loader=val_loader,
                      use_wandb=args.wandb,
                      **trainer_args)
    
    start_iter = 1
    if args.resume:
        args.warmup_steps = 0
        if args.load_options: # load options only
            ckpt_info = trainer.load_options(args.checkpoint_path)
        else:
            ckpt_info = trainer.load(args.checkpoint_path)
            start_iter = ckpt_info['iter_num'] + 1
    
    for iter_num in range(start_iter, args.max_iters + start_iter):
        outputs = trainer.train_iteration(iter_num, args.stdout)

        if args.wandb and (iter_num == start_iter or iter_num % args.log_interval == 0):
            wandb.log(outputs, step=iter_num)
        
        if args.save_interval > 0 and iter_num % args.save_interval == 0:
            ckptpath = os.path.join(args.savepath, "checkpoints")
            if not os.path.isdir(ckptpath):
                os.makedirs(ckptpath, exist_ok=True)
            trainer.save(iter_num, os.path.join(ckptpath, f'model_{iter_num}.ckpt'), args)


def get_args(cfg: DictConfig) -> DictConfig:
    cfg.trainer.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    # cfg.hydra_base_dir = os.getcwd()
    return cfg


@hydra.main(config_path="conf", config_name="config")
def main(cfg: DictConfig):
    args = get_args(cfg)

    # set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.trainer.device)
    if device.type == 'cuda' and torch.cuda.is_available() and args.cuda_deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    print("--> Running in ", os.getcwd())

    if args.eval:
        return
    
    print(OmegaConf.to_yaml(cfg))
    train(args)


if __name__ == "__main__":
    main()