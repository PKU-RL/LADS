from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import transformers
from torch import nn

from src.common.modules import ImgEncoder
from src.common.networks import RNN
from src.common.trajectory_gpt2 import GPT2Model
from src.common.utils import pad


class HistSubSeqDecoder(nn.Module):
    def __init__(
        self, 
        env_name: str,
        state_dim: Union[int, Tuple[int]],
        option_dim: int,
        output_size: int,
        hidden_size: int,
        dec_hist_len: int = 10,
        dec_no_act: bool = False,
        max_ep_len: int = 4096,
        horizon: int = 10,
        dt_kwargs: Dict = {},
        spec_init: bool = False,
        # shared_embed_state: Optional[nn.Module] = None,
        **kawrgs: Any,
    ):
        super().__init__()

        if isinstance(state_dim, int):
            self.embed_state = nn.Linear(state_dim, hidden_size)
        elif env_name == "LorlEnv-v0":
            self.embed_state = ImgEncoder(hidden_size, ch=3, robot=False)
        else:
            raise NotImplementedError
        
        self.embed_action = nn.Linear(output_size, hidden_size)
        self.embed_option = nn.Linear(option_dim, hidden_size)
        self.embed_timestep = nn.Embedding(max_ep_len, hidden_size)
        self.embed_ln = nn.LayerNorm(hidden_size)
        self.predict_act = nn.Linear(hidden_size, output_size)

        config = transformers.GPT2Config(
            vocab_size=1,  # doesn't matter -- we don't use the vocab
            n_embd=hidden_size,
            **dt_kwargs,
        )
        self.transformer = GPT2Model(config)
        self.hist_length = dec_hist_len
        self.dec_no_act = dec_no_act
        self.horizon = horizon
        self.hidden_size = hidden_size
    
    def _rearrange(self, x: torch.Tensor, length: int) -> torch.Tensor:
        num_samples = x.shape[0] * x.shape[1]
        assert num_samples % length == 0
        B, T = num_samples // length, length
        x = x.reshape(B, T, *x.shape[2:])

        padded_x = pad(x, self.hist_length + T)
        x_unfolded = padded_x.unfold(1, self.hist_length + self.horizon, self.horizon)
        if len(x_unfolded.shape) > 3:
            x_unfolded = x_unfolded.transpose(2, 3)
        x_unfolded = x_unfolded.reshape(-1, self.hist_length + self.horizon, *x.shape[2:])
        return x_unfolded

    def forward(
        self,
        states: torch.Tensor,
        options: torch.Tensor,
        actions: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
        length: Optional[int] = None,
    ) -> torch.Tensor:
        B, T = states.shape[0], states.shape[1]

        time_embeddings = self.embed_timestep(timesteps)
        state_embeddings = self.embed_state(states) + time_embeddings

        if self.training:
            state_embeddings = self._rearrange(state_embeddings, length)
            attention_mask = self._rearrange(attention_mask, length)
            assert state_embeddings.shape[0] == B
            assert state_embeddings.shape[1] == T + self.hist_length

        if self.dec_no_act:
            stacked_inputs = state_embeddings
            stacked_attention_mask = attention_mask
        
        else:
            action_embeddings = self.embed_action(actions) + time_embeddings
            if self.training:
                action_embeddings = self._rearrange(action_embeddings, length)

            stacked_inputs = torch.stack((state_embeddings, action_embeddings), dim=1)
            stacked_inputs = stacked_inputs.permute(0, 2, 1, 3).reshape(B, -1, self.hidden_size)
            
            stacked_attention_mask = torch.stack((attention_mask, attention_mask), dim=1)
            stacked_attention_mask = stacked_attention_mask.permute(0, 2, 1).reshape(B, -1)
        
        option_embeddings = self.embed_option(options[:, :1])
        stacked_inputs = torch.cat((option_embeddings, stacked_inputs), dim=1)
        stacked_attention_mask = pad(stacked_attention_mask, stacked_inputs.shape[1], const=1)

        stacked_inputs = self.embed_ln(stacked_inputs)

        transformer_outputs = self.transformer(
            inputs_embeds=stacked_inputs,
            attention_mask=stacked_attention_mask,
        )
        x = transformer_outputs['last_hidden_state']

        if self.dec_no_act:
            traj_out = x[:, -T:].reshape(B, T, 1, self.hidden_size).permute(0, 2, 1, 3)
        else:
            traj_out = x[:, -T*2:].reshape(B, T, 2, self.hidden_size).permute(0, 2, 1, 3)
        
        return self.predict_act(traj_out[:, 0])