from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import transformers
from torch import nn

from src.common.modules import ImgEncoder
from src.common.networks import RNN
from src.common.trajectory_gpt2 import GPT2Model


class SubSeqDecoder(nn.Module):
    def __init__(
        self,
        env_name: str,
        state_dim: Union[int, Tuple[int]],
        option_dim: int,
        output_size: int,
        hidden_size: int,
        dec_type: str = "rnn", # mlp, rnn or transformer
        dec_concat_option: bool = False,
        dec_bn: bool = True,
        horizon: int = 10,
        dt_kwargs: Dict = {},
        spec_init: bool = False,
        # shared_embed_state: Optional[nn.Module] = None,
        **kwargs: Any,
    ):
        super().__init__()

        if isinstance(state_dim, int):
            if state_dim / option_dim > 10:
                self.embed_state = nn.Linear(state_dim, hidden_size)
                self.embed_option = nn.Linear(option_dim, hidden_size)
                state_dim, option_dim = hidden_size, hidden_size
            else:
                self.embed_state = nn.Identity()
                self.embed_option = nn.Identity()
        elif env_name == "LorlEnv-v0":
            self.embed_state = ImgEncoder(hidden_size, ch=3, robot=False)
            self.embed_option = nn.Linear(option_dim, hidden_size)
            state_dim, option_dim = hidden_size, hidden_size
        else:
            raise NotImplementedError
        
        self.dec_type = dec_type
        self.dec_concat_option = dec_concat_option
        input_size = state_dim + option_dim if dec_concat_option else state_dim
        self.input_size, self.output_size = input_size, output_size

        if dec_type == "mlp":
            if env_name == "Kitchen-v0":
                layers = [
                    nn.Linear(state_dim + option_dim, hidden_size),
                    nn.LeakyReLU(negative_slope=0.2, inplace=True),
                ]
                for _ in range(5):
                    layers.append(nn.Linear(hidden_size, hidden_size))
                    if dec_bn:
                        layers.append(nn.BatchNorm1d(hidden_size))
                    layers.append(nn.LeakyReLU(negative_slope=0.2, inplace=True))
                layers.append(nn.Linear(hidden_size, output_size))
                self.fc = nn.Sequential(*layers)
            else:
                self.fc = nn.Sequential(
                    nn.Linear(state_dim + option_dim, hidden_size),
                    nn.LeakyReLU(negative_slope=0.2, inplace=True),
                    nn.Linear(hidden_size, hidden_size),
                    nn.LeakyReLU(negative_slope=0.2, inplace=True),
                    nn.Linear(hidden_size, hidden_size),
                    nn.LeakyReLU(negative_slope=0.2, inplace=True),
                    nn.Linear(hidden_size, output_size),
                )
        elif dec_type == "rnn":
            if dec_concat_option:
                input_size, fc_input_size = state_dim + option_dim, hidden_size
            else:
                input_size, fc_input_size = state_dim, hidden_size + option_dim

            self.rnn = RNN(input_size, hidden_size, batch_first=True)
            self.fc = nn.Sequential(
                nn.Linear(fc_input_size, hidden_size),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Linear(hidden_size, hidden_size),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Linear(hidden_size, output_size),
            )
        else:
            self.transformer = DecisionTransformer(state_dim, option_dim, output_size, hidden_size, 
                                                   dec_concat_option, max_length=horizon, max_ep_len=horizon, 
                                                   **dt_kwargs)

        if spec_init:
            self._init_weight()

    def _init_weight(self):
        if self.dec_type == "transformer":
            nn.init.orthogonal_(self.transformer.predict_act.weight, gain=np.sqrt(2) * 0.01)
            nn.init.zeros_(self.transformer.predict_act.bias)
        else:
            for layer in self.fc:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                    nn.init.zeros_(layer.bias)
            
            final_layer = self.fc[-1]
            final_layer.weight.data.copy_(0.01 * final_layer.weight.data)
    
    def forward(
        self,
        state: torch.Tensor,
        option: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_s = self.embed_state(state)
        x_o = self.embed_option(option)
        
        if self.dec_type == "rnn":
            x_s, _ = self.rnn(x_s)
        elif self.dec_type == "transformer":
            return self.transformer(x_s, x_o[:, 0])
        
        x = torch.cat([x_s, x_o], dim=-1)

        B, T = x.shape[0], x.shape[1]
        if mask is not None:
            output = torch.zeros(B, T, self.output_size, device=x.device)
            output[mask.bool()] = self.fc(x[mask.bool()])
            return output

        return self.fc(x.reshape(B * T, -1)).reshape(B, T, -1)


class DecisionTransformer(nn.Module):
    def __init__(
        self,
        state_dim: int,
        option_dim: int,
        action_dim: int,
        hidden_size: int,
        concat_option: bool = False,
        max_length: Optional[int] = None,
        max_ep_len: int = 4096,
        **kwargs: Any,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.option_dim = option_dim
        self.action_dim = action_dim

        self.hidden_size = hidden_size
        self.concat_option = concat_option
        self.max_length = max_length
        config = transformers.GPT2Config(
            vocab_size=1,  # doesn't matter -- we don't use the vocab
            n_embd=hidden_size,
            **kwargs
        )

        self.transformer = GPT2Model(config)

        self.embed_state = nn.Linear(state_dim, hidden_size)   
        self.embed_option = nn.Sequential(
            nn.Linear(option_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        
        if concat_option:
            self.embed_concat = nn.Linear(2 * hidden_size, hidden_size)
        
        self.embed_timestep = nn.Embedding(max_ep_len, hidden_size)
        self.embed_ln = nn.LayerNorm(hidden_size)
        self.predict_act = nn.Linear(hidden_size, action_dim)

    def forward(
        self,
        state: torch.Tensor,
        option: torch.Tensor
    ) -> torch.Tensor:
        B, T = state.shape[0], state.shape[1]

        option_embeddings = self.embed_option(option)
        state_embeddings = self.embed_state(state)
        time_embeddings = self.embed_timestep(torch.arange(T, device=state.device))
        
        if self.concat_option:
            option_embeddings = option_embeddings.unsqueeze(1).repeat(1, T, 1)
            state_embeddings = self.embed_concat(torch.cat((
                state_embeddings, option_embeddings), dim=-1))
            
            state_embeddings = state_embeddings + time_embeddings.unsqueeze(0)
            stacked_inputs = state_embeddings

            stacked_inputs = self.embed_ln(stacked_inputs)
            transformer_outputs = self.transformer(inputs_embeds=stacked_inputs)
            x = transformer_outputs.last_hidden_state
        else:
            state_embeddings = state_embeddings + time_embeddings.unsqueeze(0)
            stacked_inputs = torch.cat((option_embeddings.unsqueeze(1), state_embeddings), dim=1)
       
            stacked_inputs = self.embed_ln(stacked_inputs)
            transformer_outputs = self.transformer(inputs_embeds=stacked_inputs)
            x = transformer_outputs.last_hidden_state[:, 1:]

        return self.predict_act(x)
