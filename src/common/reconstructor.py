from typing import Any, Sequence

import numpy as np
import torch
from more_itertools import pairwise
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, CLIPTextModelWithProjection

from src.common.encoder import Transformer


class LanguageReconstructor(nn.Module):
    def __init__(
        self,
        input_size: int,
        input_num: int,
        hidden_size: int, 
        loss_type: str = "mse", # "bc_z", "clip"
        latent_dim: int = 64,
        device: str = "cpu"
    ):
        super().__init__()

        self.tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        self.lm = CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-base-patch32")

        proj_option_lst = [
            nn.Linear(input_size * input_num, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        ]

        assert loss_type in ["mse", "bc_z", "clip"]
        self.loss_type = loss_type
        if loss_type == "clip":
            self.proj_option = nn.Sequential(
                *proj_option_lst,
                nn.Linear(hidden_size, latent_dim),
            )

            self.proj_lang = nn.Sequential(
                nn.Linear(self.lm.config.hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, latent_dim),
            )
            self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        else:
            self.proj_option = nn.Sequential(
                *proj_option_lst,
                nn.Linear(hidden_size, self.lm.config.hidden_size),
            )

        self.device = device

    @torch.no_grad()
    def get_lang_embedding(self, lang: Sequence[str]) -> torch.Tensor:
        self.lm.eval()

        inputs = self.tokenizer(lang, return_tensors="pt", padding=True).to(self.device)
        lang_embedding = self.lm(**inputs).text_embeds

        return lang_embedding
    
    def forward(self, options: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        # mask out the padding (TODO: use rnn or transformer to handle variable length)
        options[~masks] = 0
        # options: (B, N, D) -> (B, N*D)
        options = torch.reshape(options, (options.shape[0], -1))
        lang_preds = self.proj_option(options)

        return lang_preds

    def loss(self, lang_preds: torch.Tensor, lang_targets: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "mse":
            return nn.MSELoss()(lang_preds, lang_targets)
        
        if self.loss_type == "bc_z":
            cos_sim = ((lang_preds * lang_targets).sum(dim=-1) / (lang_preds.norm(dim=-1) * lang_targets.norm(dim=-1)))
            cos_dist = 1 - cos_sim
            return cos_dist.mean()
        
        # loss_type == "clip"
        lang_feature_preds = lang_preds
        lang_feature_targets = self.proj_lang(lang_targets)

        lang_feature_preds = lang_feature_preds / lang_feature_preds.norm(dim=-1, keepdim=True)
        lang_feature_targets = lang_feature_targets / lang_feature_targets.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()
        logits_per_pred = logit_scale * lang_feature_preds @ lang_feature_targets.t()
        logits_per_target = logits_per_pred.t()

        labels = torch.arange(len(lang_preds)).to(self.device)
        loss = (F.cross_entropy(logits_per_pred, labels) + 
                F.cross_entropy(logits_per_target, labels)) / 2
        return loss


class TLanguageReconstructor(nn.Module):
    def __init__(
        self,
        input_size: int,
        input_num: int,
        hidden_size: int,
        loss_type: str = "mse", # "bc_z", "clip"
        latent_dim: int = 64,
        device: str = "cpu",
        **kwargs: Any,
    ):
        super().__init__()

        self.tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        self.lm = CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-base-patch32")

        self.transformer = Transformer(input_size, hidden_size, input_num, False, **kwargs)

        assert loss_type in ["mse", "bc_z", "clip"]
        self.loss_type = loss_type
        if loss_type == "clip":
            self.proj_option = nn.Linear(hidden_size, latent_dim)

            self.proj_lang = nn.Sequential(
                nn.Linear(self.lm.config.hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, latent_dim),
            )
            self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        else:
            self.proj_option = nn.Linear(hidden_size, self.lm.config.hidden_size),

        self.device = device

    @torch.no_grad()
    def get_lang_embedding(self, lang: Sequence[str]) -> torch.Tensor:
        self.lm.eval()

        inputs = self.tokenizer(lang, return_tensors="pt", padding=True).to(self.device)
        lang_embedding = self.lm(**inputs).text_embeds

        return lang_embedding

    def forward(self, options: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        return self.proj_option(self.transformer(options, m=masks))
    
    def loss(self, lang_preds: torch.Tensor, lang_targets: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "mse":
            return nn.MSELoss()(lang_preds, lang_targets)
        
        if self.loss_type == "bc_z":
            cos_sim = ((lang_preds * lang_targets).sum(dim=-1) / (lang_preds.norm(dim=-1) * lang_targets.norm(dim=-1)))
            cos_dist = 1 - cos_sim
            return cos_dist.mean()
        
        # loss_type == "clip"
        lang_feature_preds = lang_preds
        lang_feature_targets = self.proj_lang(lang_targets)

        lang_feature_preds = lang_feature_preds / lang_feature_preds.norm(dim=-1, keepdim=True)
        lang_feature_targets = lang_feature_targets / lang_feature_targets.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()
        logits_per_pred = logit_scale * lang_feature_preds @ lang_feature_targets.t()
        logits_per_target = logits_per_pred.t()

        labels = torch.arange(len(lang_preds)).to(self.device)
        loss = (F.cross_entropy(logits_per_pred, labels) + 
                F.cross_entropy(logits_per_target, labels)) / 2
        return loss
