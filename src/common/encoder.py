import os
from typing import Any, Optional, Tuple, Union

import numpy as np
import torch
from torch import nn
from x_transformers import ContinuousTransformerWrapper
from x_transformers.x_transformers import AttentionLayers

from src.common.modules import ImgEncoder
from src.common.networks import RNN
from src.common.vector_quantize_pytorch import VectorQuantize

# make sure reproducibility for recurrent network
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"


class SubSeqEncoder(nn.Module):
    def __init__(
        self,
        env_name: str,
        state_dim: Union[int, Tuple[int]],
        action_dim: int,
        max_seq_len: int,
        hidden_size: int,
        # representation
        use_vq: bool = True,
        option_dim: int = 16,
        codebook_dim: int = 16,
        num_options: int = 20,
        pretrained_vq: bool = False,
        # encoder details
        enc_type: str = "rnn", # rnn, mlp or transformer
        enc_no_act: bool = False,
        enc_causal: bool = False,
        spec_init: bool = False,
        # shared_embed_state: Optional[nn.Module] = None,
        **kwargs: Any,
    ):
        super().__init__()
        self.num_options = num_options
        
        self.enc_no_act = enc_no_act
        if isinstance(state_dim, int):
            if enc_no_act:
                self.embed_state = nn.Identity()
                input_size = state_dim
            
            elif state_dim / action_dim > 10: # large dimension difference
                self.embed_state = nn.Linear(state_dim, hidden_size)
                self.embed_action = nn.Linear(action_dim, hidden_size)
                input_size = hidden_size * 2
            
            else:
                self.embed_state = nn.Identity()
                self.embed_action = nn.Identity()
                input_size = state_dim + action_dim
    
        elif env_name == "LorlEnv-v0": # tuple -> image
            self.embed_state = ImgEncoder(hidden_size, ch=3, robot=False)
            input_size = hidden_size
            
            if not enc_no_act:
                self.embed_action = nn.Linear(action_dim, hidden_size)
                input_size += hidden_size
        
        else:
            raise NotImplementedError

        assert enc_type in ["rnn", "mlp", "transformer"]
        self.enc_type = enc_type
        if enc_type == "rnn":
            self.rnn = RNN(input_size, hidden_size, batch_first=True)
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
            )
        elif enc_type == "mlp":
            self.fc = nn.Sequential(
                nn.Linear(input_size * max_seq_len, hidden_size),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Linear(hidden_size, hidden_size),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Linear(hidden_size, hidden_size),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
            )
        else:
            self.transformer = Transformer(hidden_size, hidden_size, 
                                           max_seq_len if enc_no_act else max_seq_len * 2,
                                           enc_causal, **kwargs)
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
            )
        
        self.final_fc = nn.Linear(hidden_size, option_dim)

        self.use_vq = use_vq
        if use_vq:
            self.vq = VectorQuantize(dim=option_dim, 
                                     codebook_dim=codebook_dim,
                                     codebook_size=num_options,
                                     decay=0.99,
                                     commitment_weight=1.0,
                                     kmeans_init=True)
        else:
            self.vq = nn.Linear(option_dim, codebook_dim * 2)
        self.pretrained_vq = pretrained_vq
        
        if spec_init:
            self._init_weight()

    def _init_weight(self):
        for layer in self.fc:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)
        
        nn.init.orthogonal_(self.final_fc.weight, gain=0.01 * np.sqrt(2))
        nn.init.zeros_(self.final_fc.bias)

    def sample_rep(
        self,
        z: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.use_vq:
            options = torch.zeros_like(z, device=z.device)
            indices = -torch.ones(len(z), dtype=torch.int64, device=z.device)
            options_mask, indices_mask, commitment_loss = self.vq(z[mask], freeze_codebook=self.pretrained_vq)
            options[mask] = options_mask
            indices[mask] = indices_mask

            return options, indices, commitment_loss
        
        # VAE
        mu, logvar = torch.chunk(self.vq(z), 2, dim=-1)
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            rep = mu + eps * std
        else:
            rep = mu
        
        prior_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
        prior_loss = prior_loss[mask].mean(dim=0, keepdim=True)
        return rep, torch.zeros(rep.shape[0], dtype=torch.int64).to(rep.device), prior_loss
    
    def forward(
        self, 
        state: torch.Tensor,
        action: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_s = self.embed_state(state)
        
        if not self.enc_no_act:
            x_a = self.embed_action(action)
            x = torch.cat([x_s, x_a], dim=-1)
        else:
            x_a = None
            x = x_s

        if self.enc_type == "rnn":
            x, _ = self.rnn(x)
            end = torch.sum(mask, dim=1)
            x = x[np.arange(len(x)), end - 1]
        elif self.enc_type == "transformer":
            x = self.transformer(x_s, x_a, mask)

        x = self.fc(x)
        z = self.final_fc(x)
        options, indices, commitment_loss = self.sample_rep(z, mask.sum(dim=-1) > 0)
        return options, indices, commitment_loss, x


class Transformer(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        max_seq_len: int,
        causal: bool,
        # attn kwargs
        n_layer: int = 2,
        n_head: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.model = ContinuousTransformerWrapper(
            max_seq_len=max_seq_len,
            attn_layers=AttentionLayers(dim=hidden_size,
                                        depth=n_layer,
                                        heads=n_head,
                                        causal=causal,
                                        ff_glu=True,
                                        ff_swish=True,
                                        ff_dropout=dropout,
                                        attn_one_kv_head=False,
                                        attn_dropout=dropout,
                                        rel_pos_bias=False),
            # if embed_dim is None, do NOT add an input feature projection layer
            dim_in=input_size,
            dim_out=None,
            emb_dropout=dropout,
        )

    def forward(
        self,
        xs: torch.Tensor,
        xa: Optional[torch.Tensor] = None,
        m: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if m is None:
            m = torch.ones(xs.shape[:2], device=xs.device, dtype=torch.bool)
        
        B, T = xs.shape[:2]

        if xa is not None:
            x = torch.stack((xs, xa), dim=1)
            x = x.permute(0, 2, 1, 3).reshape(B, 2 * T, -1)
            m = torch.stack((m, m), dim=1)
            m = m.permute(0, 2, 1).reshape(B, 2 * T)
        else:
            x = xs
        
        x = self.model(x, mask=m.bool())
        x = (x * m.unsqueeze(-1)).sum(dim=1) / (m.sum(dim=1, keepdim=True) + 1e-6)

        return x
