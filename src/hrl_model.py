import math
from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical
from torch.nn import CrossEntropyLoss, MSELoss

from src.common.decision_transformer import DecisionTransformer
from src.common.decoder import SubSeqDecoder
from src.common.encoder import SubSeqEncoder
from src.common.hist_decoder import HistSubSeqDecoder
from src.common.lm import LMWrapper
from src.common.modules import FocalLoss, ImgEncoder
from src.common.reconstructor import (LanguageReconstructor,
                                      TLanguageReconstructor)
from src.common.utils import pad


class HRLModel(nn.Module):
    def __init__(
        self,
        env_name: str,
        decision_transformer_args: Dict,
        # language encoder
        use_lang: bool = True,
        lang_encoder: str = "distilbert",
        lang_reconstruct: bool = False,
        lang_recon_args: Dict = {},
        lang_recon_warmup_steps: int = 0,
        lang_recon_on_vq: bool = True,
        # method
        method: str = "base", # | "hrl"
        # method - hrl
        horizon: int = 8,
        encoder_args: Dict = {},
        decoder_args: Dict = {},
        prior_disc_opt: bool = False,
        prior_focal_loss: bool = False,
        prior_focal_gamma: float = 2.0,
        prior_gradient: float = 0.0,
        prior_enc_no_act: bool = False,
        shared_embed_state: bool = False,
        # loss coef
        action_loss_coef: float = 1.0,
        option_loss_coef: float = 0.0,
        commitment_loss_coef: float = 0.25,
        lang_recon_loss_coef: float = 0.0,
        # misc
        detached_decoder: bool = False,
        train_lm: bool = False,
        device: str = "cpu",
    ):
        super().__init__()
        self.env_name = env_name

        self.use_lang = use_lang
        if use_lang:
            self.lm = LMWrapper(lang_encoder)
            # self.lm.eval()

            self.train_lm = train_lm
            decision_transformer_args["lang_dim"] = self.lm.dim

        self.state_dim = decision_transformer_args["state_dim"]
        self.action_dim = decision_transformer_args["action_dim"]
        self.discrete_act = decision_transformer_args["discrete_act"]
        self.hidden_size = decision_transformer_args["hidden_size"]

        if shared_embed_state:
            assert isinstance(self.state_dim, tuple), "Shared embedding serves image input"
            self.embed_state = ImgEncoder(self.hidden_size, ch=3, robot=False)
            decision_transformer_args["state_dim"] = self.hidden_size
        else:
            self.embed_state = None
        
        self.prior_disc_opt = prior_disc_opt
        if prior_disc_opt:
            if prior_focal_loss:
                self.prior_loss_fn = FocalLoss(gamma=prior_focal_gamma)
            else:
                self.prior_loss_fn = CrossEntropyLoss()
        else:
            self.prior_loss_fn = MSELoss()

        if prior_disc_opt:
            assert encoder_args.get("use_vq", True), "Continuous option cannot use discrete option prediction"
        decision_transformer_args["discrete_opt"] = prior_disc_opt
        decision_transformer_args["enc_no_act"] = prior_enc_no_act
        decision_transformer_args["env_name"] = env_name
        
        self.method = method
        if method == "base":
            assert decision_transformer_args["predict_act"], "Base model must predict action"

            self.dt = DecisionTransformer(**decision_transformer_args)
            self.option_dim = 0
            self.lang_reconstruct = False
        else:
            assert decision_transformer_args["predict_opt"], "HRL model must predict option"

            self.dt = DecisionTransformer(**decision_transformer_args)
            self.horizon = horizon
            self.option_dim = decision_transformer_args["option_dim"]

            encoder_args.update(env_name=env_name,
                                state_dim=self.hidden_size if shared_embed_state else self.state_dim,
                                action_dim=self.action_dim,
                                max_seq_len=horizon,)
            self.encoder = SubSeqEncoder(**encoder_args)
            
            self.hist_decoder = decoder_args.pop("use_hist", False)

            decoder_args.update(env_name=env_name,
                                state_dim=self.hidden_size if shared_embed_state else self.state_dim,
                                horizon=horizon,)
            if self.hist_decoder:
                self.decoder = HistSubSeqDecoder(**decoder_args)
            else:
                self.decoder = SubSeqDecoder(**decoder_args)
            self.detached_decoder = detached_decoder

            self.lang_reconstruct = lang_reconstruct
            if lang_reconstruct:
                assert use_lang, "Must use language encoder to reconstruct language"

                self.lang_recon_warmup_steps = lang_recon_warmup_steps
                self.lang_recon_on_vq = lang_recon_on_vq

                if not lang_recon_on_vq:
                    lang_recon_args["input_size"] = self.hidden_size

                if (lang_recon_args.get("recon_type", None) and
                    lang_recon_args.pop("recon_type") == "transformer"):
                        self.lang_reconstructor = TLanguageReconstructor(**lang_recon_args)
                else:
                    self.lang_reconstructor = LanguageReconstructor(**lang_recon_args)
        
        self.prior_gradient = prior_gradient
        self.action_loss_coef = action_loss_coef
        self.option_loss_coef = option_loss_coef
        self.commitment_loss_coef = commitment_loss_coef
        self.lang_recon_loss_coef_ = lang_recon_loss_coef
        self.lang_recon_loss_coef = lang_recon_loss_coef
        self.device = device
        self._step = 0

    def step(self):
        self._step += 1

        if self.lang_reconstruct and self.lang_recon_warmup_steps > 0:
            if self._step < self.lang_recon_warmup_steps:
                coef = min(self._step / self.lang_recon_warmup_steps, 1)
                self.lang_recon_loss_coef = coef * self.lang_recon_loss_coef_

    def forward(
        self,
        langs: Sequence[str],
        states: torch.Tensor,
        actions: torch.Tensor,
        timesteps: torch.Tensor,
        attention_masks: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B, T = states.shape[0], states.shape[1]

        lm_embeddings, lm_attn_mask = None, None
        if self.use_lang:
            if self.train_lm:
                lm_embeddings, lm_attn_mask = self.lm(langs)
            else:
                with torch.no_grad():
                    lm_embeddings, lm_attn_mask = self.lm(langs)

        if self.embed_state:
            states = self.embed_state(states)
        
        if self.method == "lcbc" or self.method == "base":
            preds = self.dt(states, actions, timesteps, attention_masks, lm_embeddings, lm_attn_mask)
            return {
                "action_preds": preds["action_preds"],
            }

        # chunk sequence into horizon
        H = self.horizon
        num_subseq = math.ceil(T / H)
        padded_length = num_subseq * H

        states = pad(states, padded_length, mode="post")
        actions = pad(actions, padded_length, mode="post")
        timesteps = pad(timesteps, padded_length, mode="post")
        attention_masks = pad(attention_masks, padded_length, mode="post")

        preds = self.dt(states, actions, timesteps, attention_masks, lm_embeddings, lm_attn_mask)

        # reshape to subsquences
        states = states.reshape(B*num_subseq, H, *states.shape[2:])
        actions = actions.reshape(B*num_subseq, H, -1)
        timesteps = timesteps.reshape(B*num_subseq, H)
        attention_masks = attention_masks.reshape(B*num_subseq, H)

        options, indices, commitment_loss, embed_subseq = self.encoder(states, actions, attention_masks)
        options_repeated = options.unsqueeze(1).repeat(1, H, 1)
        if self.detached_decoder:
            options_repeated = options_repeated.detach() # stop gradient from decoder to encoder
        if self.hist_decoder:
            action_preds = self.decoder(states, options_repeated, actions, timesteps, attention_masks, padded_length)
        else:
            action_preds = self.decoder(states, options_repeated, attention_masks)

        # reshape back to original shape
        action_preds = action_preds.reshape(B, padded_length, -1)[:, :T]
        options = options.reshape(B, num_subseq, -1)
        indices = indices.reshape(B, num_subseq)
        embed_subseq = embed_subseq.reshape(B, num_subseq, -1)
        option_masks = attention_masks.reshape(B, padded_length)[:, ::H]

        with torch.no_grad():
            entropies = self.compute_option_entropy(preds["option_preds"][:, ::H][option_masks.bool()])
        prior_mi = entropies[0] - entropies[1]  # ent - cond_ent

        outputs = {
            "action_preds": action_preds,
            "option_preds": options,
            "option_indices": indices,
            "commitment_loss": commitment_loss.mean(),
            "option_prior": preds["option_preds"][:, ::H],
            "option_masks": option_masks,
            "option_prior_ent": entropies[1],
            "option_prior_mi": prior_mi,
        }

        # compute language reconstruction loss
        if self.lang_reconstruct:
            if self.lang_recon_on_vq:
                lang_recon_preds = self.lang_reconstructor(options, option_masks.bool())
            else: # reconstruct language on embedding before vq
                lang_recon_preds = self.lang_reconstructor(embed_subseq, option_masks.bool())
            
            lang_recon_targets = self.lang_reconstructor.get_lang_embedding(langs).detach()

            outputs["lang_recon_preds"] = lang_recon_preds
            outputs["lang_recon_targets"] = lang_recon_targets

        return outputs
    
    def loss(
        self, 
        outputs: Dict[str, torch.Tensor], 
        action_targets: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        mask = attention_mask.bool()

        if self.discrete_act:
            action_loss = F.cross_entropy(outputs["action_preds"][mask], action_targets[mask])
        else:
            action_loss = F.mse_loss(outputs["action_preds"][mask], action_targets[mask])
        
        loss = action_loss * self.action_loss_coef

        if self.method == "lcbc" or self.method == "base":
            return {
                "loss": loss,
                "action_loss": action_loss,
            }
        
        commitment_loss = outputs["commitment_loss"]
        loss += commitment_loss * self.commitment_loss_coef

        option_mask = outputs["option_masks"].bool()
        if self.prior_disc_opt:
            # predict option index (discrete)
            option_loss = self.prior_loss_fn(outputs["option_prior"][option_mask], 
                                             outputs["option_indices"][option_mask].detach())
        else: 
            # predict option embedding (continuous)
            if self.prior_gradient > 0:
                # allow part of gradient to flow from prior to posterior
                option_loss_prior, option_loss_posterior = (
                    self.prior_loss_fn(outputs["option_preds"][option_mask].detach(), 
                                       outputs["option_prior"][option_mask]),
                    self.prior_loss_fn(outputs["option_preds"][option_mask],
                                       outputs["option_prior"][option_mask].detach())
                )
                option_loss = option_loss_prior * (1 - self.prior_gradient) + option_loss_posterior * self.prior_gradient
            else: 
                # stop gradient from prior to posterior
                option_loss = self.prior_loss_fn(outputs["option_preds"][option_mask].detach(), 
                                                 outputs["option_prior"][option_mask])
        loss += option_loss * self.option_loss_coef

        if self.lang_reconstruct:
            lang_recon_loss = self.lang_reconstructor.loss(outputs["lang_recon_preds"], 
                                                           outputs["lang_recon_targets"])
            loss += lang_recon_loss * self.lang_recon_loss_coef

        losses = {
            "loss": loss,
            "action_loss": action_loss,
            "commitment_loss": commitment_loss,
            "option_loss": option_loss,
        }

        if self.lang_reconstruct:
            losses["lang_recon_loss"] = lang_recon_loss
        
        return losses

    def get_action(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
        langs: Sequence[str] = None,
        lm_embeddings: torch.Tensor = None,
        lm_attn_mask: torch.Tensor = None,
        last_options: torch.Tensor = None,
        last_indices: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """ Predict action for next step. """
        if self.embed_state:
            states = self.embed_state(states)

        if self.method == "lcbc" or self.method == "base":
            if self.use_lang:
                if lm_embeddings is None:
                    with torch.no_grad():
                        lm_embeddings, lm_attn_mask = self.lm(langs)
            else:
                lm_embeddings, lm_attn_mask = None, None
            
            action, hidden_state = self.dt.get_action(states, actions, timesteps, attention_mask, 
                                                      lm_embeddings, lm_attn_mask)
            action = action[:, -1]
            hidden_state = hidden_state[:, -1]
            option, index = None, None
        else:
            option, index, hidden_state = self.get_option(states, actions, timesteps, attention_mask, 
                                                          langs, lm_embeddings, lm_attn_mask, 
                                                          last_options, last_indices)
            breakdown = ((states.shape[1] - 1) // self.horizon) * self.horizon
            
            if self.hist_decoder:
                states_subseq = states[:, breakdown - self.decoder.hist_length:]
                actions_subseq = actions[:, breakdown - self.decoder.hist_length:]
                timesteps_subseq = timesteps[:, breakdown - self.decoder.hist_length:]
                attention_mask_subseq = attention_mask[:, breakdown - self.decoder.hist_length:]
                option_repeated = option.unsqueeze(1)
                action = self.decoder(states_subseq, option_repeated, actions_subseq, timesteps_subseq, attention_mask_subseq)[:, -1]
            else:
                states_subseq = states[:, breakdown:]
                option_repeated = option.unsqueeze(1).repeat(1, states_subseq.shape[1], 1)
                action = self.decoder(states_subseq, option_repeated)[:, -1]
        
        if self.discrete_act:
            action = action.argmax(dim=-1)
        return action, option, index, hidden_state

    def get_option(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
        langs: Sequence[str] = None,
        lm_embeddings: torch.Tensor = None,
        lm_attn_mask: torch.Tensor = None,
        last_options: torch.Tensor = None,
        last_indices: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """ Predict option for next step. """
        assert self.method == "hrl", "Option prediction only available in HRL model"

        read_mask = (timesteps[:, -1] % self.horizon == 0)
        if not read_mask.any():
            return last_options, last_indices, torch.zeros(states.shape[0], self.hidden_size, device=states.device)
        
        if self.use_lang:
            if lm_embeddings is None:
                with torch.no_grad():
                    lm_embeddings, lm_attn_mask = self.lm(langs)
        else:
            lm_embeddings, lm_attn_mask = None, None

        option_preds, hidden_state = self.dt.get_option(states, actions, timesteps, attention_mask,
                                                        lm_embeddings, lm_attn_mask)
        option_preds = option_preds[:, -1]
        hidden_state = hidden_state[:, -1]

        with torch.no_grad():
            if self.prior_disc_opt:
                option_indices = option_preds.argmax(dim=-1)            # deterministic
                option_quantizes = self.encoder.vq.get_output_from_indices(option_indices)
            elif self.encoder.use_vq:
                option_quantizes, option_indices, _ = self.encoder.vq(option_preds, freeze_codebook=True)
            else:
                option_quantizes = option_preds
                option_indices = torch.zeros(states.shape[0], dtype=torch.int64, device=states.device)
        
        hidden_state[~read_mask] = 0.
        option_quantizes[~read_mask] = last_options[~read_mask]
        option_indices[~read_mask] = last_indices[~read_mask]
        last_options[read_mask] = option_quantizes[read_mask]
        last_indices[read_mask] = option_indices[read_mask]
        
        return option_quantizes, option_indices, hidden_state

    def compute_option_entropy(self, options: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.encoder.use_vq:
            return torch.zeros(1, device=options.device), torch.zeros(1, device=options.device)

        if self.prior_disc_opt:
            cond_probs = F.softmax(options, dim=-1)
            cond_probs = cond_probs.reshape(-1, cond_probs.shape[-1])
            probs = cond_probs.mean(dim=0)
        
        else:
            option_embeds = self.encoder.vq.project_in(options)
            option_embeds = option_embeds.reshape(-1, option_embeds.shape[-1])

            embeds = self.encoder.vq.codebook.t()

            distance = -(
                option_embeds.pow(2).sum(1, keepdim=True)
                - 2 * option_embeds @ embeds
                + embeds.pow(2).sum(0, keepdim=True)
            )

            cond_probs = torch.softmax(distance / 2, dim=1)
            probs = cond_probs.mean(dim=0)

        entropy = (-torch.log(probs + 1e-8) * probs).sum()
        cond_entropy = (-torch.log(cond_probs + 1e-8) * cond_probs).sum(1).mean(0)
        return entropy, cond_entropy
    
    def _extend_embed_timestep(self, state_dict: Dict[str, Any]):
        if "dt.embed_timestep.weight" not in state_dict:
            return
        
        loaded_et_weight = state_dict["dt.embed_timestep.weight"]
        model_et_weight = self.dt.embed_timestep.weight
        if len(model_et_weight) > len(loaded_et_weight):
            new_et_weight = torch.zeros_like(model_et_weight)
            new_et_weight[:len(loaded_et_weight)] = loaded_et_weight

            new_et_weight[len(loaded_et_weight):] = model_et_weight[len(loaded_et_weight):]
            state_dict["dt.embed_timestep.weight"] = new_et_weight
    
    def load(self, state_dict: Dict[str, Any]) -> None:
        self._extend_embed_timestep(state_dict)
        self.load_state_dict(state_dict, strict=False)
