from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import transformers

from src.common.modules import ImgEncoder
from src.common.trajectory_gpt2 import GPT2Model
from src.common.utils import pad


class DecisionTransformer(nn.Module):
    def __init__(
        self,
        env_name: str,
        state_dim: Union[int, Tuple[int]],
        action_dim: int,
        hidden_size: int,
        # input
        enc_no_act: bool = False,
        # shared_embed_state: Optional[nn.Module] = None,
        # input language
        use_lang: bool = True,
        lang_dim: int = 0,
        lang_attn: bool = False,
        # predict action
        predict_act: bool = True,
        discrete_act: bool = True,
        spec_init: bool = False,
        # predict option
        predict_opt: bool = False,
        discrete_opt: bool = True,
        option_dim: int = 0,
        num_options: int = 20,
        # misc
        max_length: Optional[int] = None,
        max_ep_len: int = 4096,
        # transformer kwargs
        **kwargs: Any,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.enc_no_act = enc_no_act
        self.discrete_act = discrete_act
        self.option_dim = option_dim
        self.num_options = num_options
        self.discrete_opt = discrete_opt

        self.hidden_size = hidden_size
        self.max_length = max_length
        config = transformers.GPT2Config(
            vocab_size=1,  # doesn't matter -- we don't use the vocab
            n_embd=hidden_size,
            **kwargs
        )

        self.transformer = GPT2Model(config)
        
        if isinstance(state_dim, int):
            self.embed_state = nn.Linear(self.state_dim, hidden_size)
        elif env_name == "LorlEnv-v0": # tuple -> image
            self.embed_state = ImgEncoder(hidden_size, ch=3, robot=False)
        else:
            raise NotImplementedError
        
        self.embed_timestep = nn.Embedding(max_ep_len, hidden_size)

        if not enc_no_act:
            self.embed_action = nn.Linear(self.action_dim, hidden_size)

        self.use_lang = use_lang
        self.lang_attn = lang_attn # whether to use correct attention mask for language
        if use_lang:
            self.embed_lang = nn.Linear(lang_dim, hidden_size)
        
        self.embed_ln = nn.LayerNorm(hidden_size)

        assert not (predict_act and predict_opt), "Cannot predict both action and option"
        self.predict_act, self.predict_opt = None, None
        if predict_act:
            self.predict_act = nn.Linear(hidden_size, self.action_dim)
            if spec_init:
                # initialize weights to stable action prediction at the beginning
                nn.init.orthogonal_(self.predict_act.weight, gain=0.01)
                nn.init.zeros_(self.predict_act.bias)
        if predict_opt:
            if self.discrete_opt:
                self.predict_opt = nn.Linear(hidden_size, self.num_options) # predict vq code index
            else:
                self.predict_opt = nn.Linear(hidden_size, self.option_dim)  # predict vq code embed
    
    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
        word_embeddings: Optional[torch.Tensor] = None,
        word_attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, T = states.shape[0], states.shape[1]

        time_embeddings = self.embed_timestep(timesteps)
        state_embeddings = self.embed_state(states) + time_embeddings
        
        if self.enc_no_act:
            stacked_inputs = state_embeddings
            stacked_attention_mask = attention_mask
        
        else:
            action_embeddings = self.embed_action(actions) + time_embeddings
            
            stacked_inputs = torch.stack((state_embeddings, action_embeddings), dim=1)
            stacked_inputs = stacked_inputs.permute(0, 2, 1, 3).reshape(B, 2 * T, self.hidden_size)
            
            stacked_attention_mask = torch.stack((attention_mask, attention_mask), dim=1)
            stacked_attention_mask = stacked_attention_mask.permute(0, 2, 1).reshape(B, 2 * T)

        if self.use_lang:
            assert word_embeddings is not None, "Language embeddings required"
            num_tokens = word_embeddings.shape[1]
            lang_embeddings = self.embed_lang(word_embeddings)
            stacked_inputs = torch.cat([lang_embeddings, stacked_inputs], dim=1)
        else:
            num_tokens = 0
        
        stacked_inputs = self.embed_ln(stacked_inputs)
        
        if self.use_lang:
            if word_attention_mask is None or not self.lang_attn:
                word_attention_mask = torch.ones((B, num_tokens), device=states.device)
            stacked_attention_mask = torch.cat([word_attention_mask, stacked_attention_mask], dim=1)
        
        transformer_outputs = self.transformer(
            inputs_embeds=stacked_inputs,
            attention_mask=stacked_attention_mask,
        )
        x = transformer_outputs['last_hidden_state']
        
        # lang_out = x[:, :num_tokens].reshape(B, num_tokens, 1, self.hidden_size).permute(0, 2, 1, 3)
        if self.enc_no_act:
            traj_out = x[:, num_tokens:].reshape(B, T, 1, self.hidden_size).permute(0, 2, 1, 3)
        else:
            traj_out = x[:, num_tokens:].reshape(B, T, 2, self.hidden_size).permute(0, 2, 1, 3)

        outputs = {
            "hidden_state": traj_out[:, 0],
            "option_preds": self.predict_opt(traj_out[:, 0]) if self.predict_opt is not None else None,
            "action_preds": self.predict_act(traj_out[:, 0]) if self.predict_act is not None else None,
        }

        return outputs
    
    def get_action(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
        word_embeddings: Optional[torch.Tensor] = None,
        word_attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.predict_act is not None, "Action prediction not enabled"

        if self.max_length is not None:
            states = states[:, -self.max_length:]
            actions = actions[:, -self.max_length:]
            timesteps = timesteps[:, -self.max_length:]
        
        preds = self.forward(states, actions, timesteps, attention_mask, word_embeddings, word_attention_mask)
        return preds["action_preds"], preds["hidden_state"]
    
    def get_option(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
        word_embeddings: Optional[torch.Tensor] = None,
        word_attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.predict_opt is not None, "Option prediction not enabled"

        if self.max_length is not None:
            states = states[:, -self.max_length:]
            actions = actions[:, -self.max_length:]
            timesteps = timesteps[:, -self.max_length:]
            attention_mask = attention_mask[:, -self.max_length:]
        
        preds = self.forward(states, actions, timesteps, attention_mask, word_embeddings, word_attention_mask)
        return preds["option_preds"], preds["hidden_state"]
