import torch
from torch import nn
from torch.nn import functional as F


# Image Encoder
# From https://github.com/suraj-nair-1/lorel/blob/main/models.py
class BaseEncoder(nn.Module):
    __constants__ = ['embedding_size']

    def __init__(self):
        super().__init__()


    def preprocess(self, observations):
        """
            Reshape to 4 dimensions so it works for convolutions
            Chunk the time and batch dimensions
        """
        B, T, C, H, W = observations.shape
        return observations.reshape(-1, C, H, W).type(torch.float32).contiguous()
        
    def unpreprocess(self, embeddings, B, T):
        """
            Reshape back to 5 dimensions 
            Unsqueeze the batch and time dimensions
        """
        BT, E = embeddings.shape
        return embeddings.reshape(B, T, E)
        

# Image Encoder
# From https://github.com/suraj-nair-1/lorel/blob/main/models.py
class ImgEncoder(BaseEncoder):
    __constants__ = ['embedding_size']

    def __init__(self, hidden_size, activation_function='relu', ch=3, robot=False):
        super().__init__()
        self.act_fn = getattr(F, activation_function)
        self.softmax = nn.Softmax(dim=2)
        self.sigmoid = nn.Sigmoid()
        self.robot = robot
        if self.robot:
            g = 4
        else:
            g = 1
        self.conv1 = nn.Conv2d(ch, 32, 4, stride=2, padding=1, groups=g)  # 3
        self.conv1_2 = nn.Conv2d(32, 32, 4, stride=1, padding=1, groups=g)
        self.conv2 = nn.Conv2d(32, 64, 4, stride=2, padding=1, groups=g)
        self.conv2_2 = nn.Conv2d(64, 64, 4, stride=1, padding=1, groups=g)
        self.conv3 = nn.Conv2d(64, 128, 4, stride=2, padding=1, groups=g)
        self.conv3_2 = nn.Conv2d(128, 128, 4, stride=1, padding=1, groups=g)
        self.conv4 = nn.Conv2d(128, 256, 4, stride=2, padding=1, groups=g)
        self.conv4_2 = nn.Conv2d(256, 256, 4, stride=1, padding=1, groups=g)

        self.fc1 = nn.Linear(1024, 512)
        self.fc1_2 = nn.Linear(512, 512)
        self.fc1_3 = nn.Linear(512, 512)
        self.fc1_4 = nn.Linear(512, 512)
        self.fc2 = nn.Linear(512, hidden_size)

    def forward(self, observations):
        if self.robot:
            observations = torch.cat([
                observations[:, :3], observations[:, 12:15], observations[:, 3:6], observations[:, 15:18],
                observations[:, 6:9], observations[:, 18:21], observations[:, 9:12], observations[:, 21:],
            ], 1)
        if len(observations.shape) == 5:
            preprocessed_observations = self.preprocess(observations)
        else:
            preprocessed_observations = observations
        hidden = self.act_fn(self.conv1(preprocessed_observations))
        hidden = self.act_fn(self.conv1_2(hidden))
        hidden = self.act_fn(self.conv2(hidden))
        hidden = self.act_fn(self.conv2_2(hidden))
        hidden = self.act_fn(self.conv3(hidden))
        hidden = self.act_fn(self.conv3_2(hidden))
        hidden = self.act_fn(self.conv4(hidden))
        hidden = self.act_fn(self.conv4_2(hidden))
        hidden = hidden.reshape(preprocessed_observations.shape[0], -1)

        hidden = self.act_fn(self.fc1(hidden))
        hidden = self.act_fn(self.fc1_2(hidden))
        hidden = self.act_fn(self.fc1_3(hidden))
        hidden = self.act_fn(self.fc1_4(hidden))
        hidden = self.fc2(hidden)
        
        if len(observations.shape) == 5:
            return self.unpreprocess(hidden, observations.shape[0], observations.shape[1])
        else:
            return hidden


from typing import Optional, Sequence

import torch
from torch import Tensor
from torch import nn
from torch.nn import functional as F

# Reference: https://github.com/pytorch/pytorch/issues/11959
def soft_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Args:
        input: (batch_size, num_classes): tensor of raw logits
        target: (batch_size, num_classes): tensor of class probability; sum(target) == 1

    Returns:
        loss: (batch_size,)
    """
    log_probs = torch.log_softmax(input, dim=-1)
    # target is a distribution
    loss = F.kl_div(log_probs, target, reduction="batchmean")
    return loss


# Focal loss implementation
# Source: https://github.com/AdeelH/pytorch-multi-class-focal-loss/blob/master/focal_loss.py
# MIT License
#
# Copyright (c) 2020 Adeel Hassan
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
class FocalLoss(nn.Module):
    """Focal Loss, as described in https://arxiv.org/abs/1708.02002.
    It is essentially an enhancement to cross entropy loss and is
    useful for classification tasks when there is a large class imbalance.
    x is expected to contain raw, unnormalized scores for each class.
    y is expected to contain class labels.
    Shape:
        - x: (batch_size, C) or (batch_size, C, d1, d2, ..., dK), K > 0.
        - y: (batch_size,) or (batch_size, d1, d2, ..., dK), K > 0.
    """

    def __init__(
        self,
        alpha: Optional[Tensor] = None,
        gamma: float = 0.0,
        reduction: str = "mean",
        ignore_index: int = -100,
    ):
        """Constructor.
        Args:
            alpha (Tensor, optional): Weights for each class. Defaults to None.
            gamma (float, optional): A constant, as described in the paper.
                Defaults to 0.
            reduction (str, optional): 'mean', 'sum' or 'none'.
                Defaults to 'mean'.
            ignore_index (int, optional): class label to ignore.
                Defaults to -100.
        """
        if reduction not in ("mean", "sum", "none"):
            raise ValueError('Reduction must be one of: "mean", "sum", "none".')

        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction

        self.nll_loss = nn.NLLLoss(
            weight=alpha, reduction="none", ignore_index=ignore_index
        )

    def __repr__(self):
        arg_keys = ["alpha", "gamma", "ignore_index", "reduction"]
        arg_vals = [self.__dict__[k] for k in arg_keys]
        arg_strs = [f"{k}={v}" for k, v in zip(arg_keys, arg_vals)]
        arg_str = ", ".join(arg_strs)
        return f"{type(self).__name__}({arg_str})"

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        if x.ndim > 2:
            # (N, C, d1, d2, ..., dK) --> (N * d1 * ... * dK, C)
            c = x.shape[1]
            x = x.permute(0, *range(2, x.ndim), 1).reshape(-1, c)
            # (N, d1, d2, ..., dK) --> (N * d1 * ... * dK,)
            y = y.view(-1)

        unignored_mask = y != self.ignore_index
        y = y[unignored_mask]
        if len(y) == 0:
            return 0.0
        x = x[unignored_mask]

        # compute weighted cross entropy term: -alpha * log(pt)
        # (alpha is already part of self.nll_loss)
        log_p = F.log_softmax(x, dim=-1)
        ce = self.nll_loss(log_p, y)

        # get true class column from each row
        all_rows = torch.arange(len(x))
        log_pt = log_p[all_rows, y]

        # compute focal term: (1 - pt)^gamma
        pt = log_pt.exp()
        focal_term = (1 - pt) ** self.gamma

        # the full loss: -alpha * ((1 - pt)^gamma) * log(pt)
        loss = focal_term * ce

        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()

        return loss


def focal_loss(
    alpha: Optional[Sequence] = None,
    gamma: float = 0.0,
    reduction: str = "mean",
    ignore_index: int = -100,
    device="cpu",
    dtype=torch.float32,
) -> FocalLoss:
    """Factory function for FocalLoss.
    Args:
        alpha (Sequence, optional): Weights for each class. Will be converted
            to a Tensor if not None. Defaults to None.
        gamma (float, optional): A constant, as described in the paper.
            Defaults to 0.
        reduction (str, optional): 'mean', 'sum' or 'none'.
            Defaults to 'mean'.
        ignore_index (int, optional): class label to ignore.
            Defaults to -100.
        device (str, optional): Device to move alpha to. Defaults to 'cpu'.
        dtype (torch.dtype, optional): dtype to cast alpha to.
            Defaults to torch.float32.
    Returns:
        A FocalLoss object
    """
    if alpha is not None:
        if not isinstance(alpha, Tensor):
            alpha = torch.tensor(alpha)
        alpha = alpha.to(device=device, dtype=dtype)

    fl = FocalLoss(
        alpha=alpha, gamma=gamma, reduction=reduction, ignore_index=ignore_index
    )
    return fl
