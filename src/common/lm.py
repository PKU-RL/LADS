from typing import Optional, Sequence, Tuple, Union

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer


class LMWrapper(nn.Module):
    def __init__(self, name: str):
        super().__init__()
        self.name = name

        self._build_lm()

    def _build_lm(self):
        if self.name == "clip":
            from transformers import CLIPTextModelWithProjection
            self.tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")
            self.lm = CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-base-patch32")
        elif self.name == "distilbert":
            from transformers import DistilBertModel
            self.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
            self.lm = DistilBertModel.from_pretrained("distilbert-base-uncased")
        elif self.name == "gpt2":
            from transformers import GPT2Model
            self.tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.lm = GPT2Model.from_pretrained("openai-community/gpt2")
        else:
            raise NotImplementedError(f"Language model {self.name} not implemented")
    
    def forward(
        self,
        langs: Sequence[str],
        reduce: Optional[str] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        lm_input = self.tokenizer(text=langs, add_special_tokens=True, return_tensors='pt', padding=True).to(self.lm.device)
        if self.name == "clip":
            lm_embeddings = self.lm(lm_input["input_ids"], lm_input["attention_mask"]).text_embeds
            if reduce is not None:
                return lm_embeddings
            return (lm_embeddings.unsqueeze(1), 
                    torch.ones((lm_embeddings.shape[0], 1), device=lm_embeddings.device))

        lm_embeddings = self.lm(input_ids=lm_input["input_ids"], 
                                attention_mask=lm_input["attention_mask"]).last_hidden_state
        
        if self.name == "distilbert":
            if reduce == "cls":
                return lm_embeddings[:, 0]
            if reduce == "mean":
                return lm_embeddings[:, 1:].mean(dim=1)
            return lm_embeddings[:, 1:], lm_input["attention_mask"][:, 1:]
        
        # gpt2
        if reduce is not None:
            return lm_embeddings.mean(dim=1)
        return lm_embeddings, lm_input["attention_mask"]
    
    @property
    def dim(self) -> int:
        if self.name == "clip":
            return self.lm.config.hidden_size
        if self.name == "gpt2":
            return self.lm.config.n_embd
        return self.lm.config.dim
