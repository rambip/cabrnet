import math

import torch
from torch import Tensor, nn

PROTOTYPE_INIT_MODES = ["NORMAL", "SHIFTED_NORMAL", "UNIFORM", "XAVIER"]


def init_prototypes(
    num_prototypes: int,
    num_features: int,
    init_mode: str = "SHIFTED_NORMAL",
) -> Tensor:
    r"""Creates a random tensor to populate prototype weights.

    Args:
        num_prototypes (int): Number of prototypes.
        num_features (int): Size of each prototype.
        init_mode (str, optional): Initialisation mode. Default: SHIFTED_NORMAL = N(0.5, 0.1).

    Returns:
        Trainable tensor with shape ``(num_prototypes, num_features, 1, 1)``.

    """
    if init_mode not in PROTOTYPE_INIT_MODES:
        raise ValueError(f"Unknown prototype initialisation mode {init_mode}.")
    if init_mode == "UNIFORM":
        return torch.rand((num_prototypes, num_features, 1, 1), requires_grad=True)
    if init_mode == "NORMAL":
        return torch.randn((num_prototypes, num_features, 1, 1), requires_grad=True)
    if init_mode == "XAVIER":
        prototypes = torch.randn((num_prototypes, num_features, 1, 1), requires_grad=True)
        torch.nn.init.xavier_normal_(prototypes)
        return prototypes
    # SHIFTED_NORMAL
    prototypes = torch.randn((num_prototypes, num_features, 1, 1), requires_grad=True)
    torch.nn.init.normal_(prototypes, mean=0.5, std=0.1)
    return prototypes


class DisjointLinearClassifier(nn.Module):
    r"""Linear classifier with one disjoint input block per output class.

    This classifier allows to express a stricter relation between prototypes and classes than the linear classifier.
    There are 2 ways to think about it:
        - If the relation between prototypes and classes is seen a bipartite graph, then there is no prototype that is linked to 2 distinct classes.
        - If the relation is seen as a matrix, then the matrix is diagonal by block, and each block has width 1
        ```
        a 0 0 # proto 1
        b 0 0 # proto 2
        0 c 0 # ...
        0 d 0 #
        0 0 e #
        0 0 f # proto 6
        ```

    This has 2 benefits:
    1. the classification is easier to reason about because there is no implicit negative reasonning.
    2. there are a lot less parameters to store.

    Attributes:
        in_features: Total number of input features/prototypes.
        out_features: Number of output classes.
        features_per_class: Number of disjoint input features assigned to each class.
        non_negative: Whether ReLU is applied to the weights before computing logits.
        weight: Learnable per-class weights with shape ``(out_features, features_per_class)``.
        bias: Optional learnable additive bias with one value per class.

    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True, non_negative: bool = True) -> None:
        r"""Initializes a classifier with disjoint class-specific feature blocks.

        Args:
            in_features (int): Total input feature count.
            out_features (int): Output class count.
            bias (bool, optional): Whether to learn an additive class bias. Default: True.
            non_negative (bool, optional): Whether to apply ReLU to weights. Default: True.

        """
        super().__init__()
        if in_features % out_features:
            raise ValueError("in_features must be divisible by out_features for disjoint connections.")
        self.in_features = in_features
        self.out_features = out_features
        self.features_per_class = in_features // out_features
        self.non_negative = non_negative
        self.weight = nn.Parameter(torch.empty(out_features, self.features_per_class))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        r"""Initializes weights and optional biases."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.features_per_class)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, inputs: Tensor) -> Tensor:
        r"""Computes one logit per class from its assigned input block.

        Args:
            inputs (Tensor): Tensor whose trailing dimension is ``in_features``.

        Returns:
            Tensor whose trailing dimension is ``out_features``.

        """
        weights = torch.relu(self.weight) if self.non_negative else self.weight
        outputs = (inputs.reshape(-1, self.out_features, self.features_per_class) * weights).sum(dim=-1)
        return outputs if self.bias is None else outputs + self.bias
