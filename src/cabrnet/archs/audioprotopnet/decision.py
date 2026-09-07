"""AudioProtoPNet classifier head."""

from typing import Any

import numpy as np
from torch import Tensor, nn

from cabrnet.archs.protopnet.decision import ProtoPNetClassifier
from cabrnet.core.utils.prototypes import DisjointLinearClassifier, init_prototypes


class AudioProtoPNetClassifier(ProtoPNetClassifier):
    r"""Same as ProtoPNetClassifier, with fixed disjoint class assignments.

    Attributes:
        num_proto_per_class: Same as ProtoPNetClassifier.
        last_layer: Same as ProtoPNetClassifier, using disjoint class-specific weights.
        _compatibility_mode: Same as ProtoPNetClassifier.
    """

    num_proto_per_class: int
    last_layer: DisjointLinearClassifier
    _compatibility_mode: bool

    def __init__(
        self,
        similarity_config: dict[str, Any],
        num_classes: int,
        num_features: int,
        num_proto_per_class: int,
        proto_init_mode: str = "SHIFTED_NORMAL",
        compatibility_mode: bool = False,
    ) -> None:
        r"""Same as ProtoPNetClassifier.

        Args:
            similarity_config (dict): Same as ProtoPNetClassifier.
            num_classes (int): Same as ProtoPNetClassifier.
            num_features (int): Same as ProtoPNetClassifier.
            num_proto_per_class (int): Same as ProtoPNetClassifier.
            proto_init_mode (str, optional): Same as ProtoPNetClassifier. Default: SHIFTED_NORMAL.
            compatibility_mode (bool, optional): Same as ProtoPNetClassifier. Default: False.
        """
        super().__init__(num_classes=num_classes, num_features=num_features)
        if num_proto_per_class <= 0:
            raise ValueError(f"Invalid number of prototypes per class: {num_proto_per_class}")

        self.num_proto_per_class = num_proto_per_class
        self._compatibility_mode = compatibility_mode
        self.prototypes = nn.Parameter(
            init_prototypes(
                num_prototypes=num_proto_per_class * num_classes,
                num_features=self.num_features,
                init_mode=proto_init_mode,
            )
        )
        self.build_similarity(similarity_config)
        self.last_layer = DisjointLinearClassifier(
            in_features=self.num_prototypes,
            out_features=self.num_classes,
            bias=True,
            non_negative=True,
        )

    def prototype_is_active(self, proto_idx: int) -> bool:
        r"""Same as ProtoPNetClassifier.

        Args:
            proto_idx (int): Same as ProtoPNetClassifier.

        Returns:
            Same as ProtoPNetClassifier.
        """
        if not 0 <= proto_idx < self.num_prototypes:
            raise IndexError(f"Invalid prototype index {proto_idx}.")
        return True

    @property
    def prototype_class_mapping(self) -> np.ndarray:
        r"""Same as ProtoPNetClassifier."""
        prototype_indices = np.arange(self.num_prototypes)
        return prototype_indices[:, None] // self.num_proto_per_class == np.arange(self.num_classes)

    def forward(self, features: Tensor, **kwargs) -> tuple[Tensor, Tensor]:
        r"""Same as AudioProtoPNet.forward.

        Args:
            features (Tensor): Same as AudioProtoPNet.forward.
            **kwargs: Same as AudioProtoPNet.forward.

        Returns:
            Same as AudioProtoPNet.forward.
        """
        similarities = self.similarities(features, **kwargs)
        max_similarities = similarities.flatten(start_dim=2).amax(dim=2)
        return self.last_layer(max_similarities), 1 - max_similarities
