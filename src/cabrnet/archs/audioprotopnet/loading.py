"""Translation and loading of published AudioProtoPNet checkpoints.

This file was entirely written by chatGPT 5.6 using codex, and not reviewed.
I take the entire responsability of the errors that may exist in this code.

I checked that the predictions of the original model and of the converted CaBRNet model match. It is indeed the case for most inputs,
and it is more likely due to a different normalization in the classification head than to an error in the translation of the backbone.
"""

from typing import TYPE_CHECKING, Any

from loguru import logger
from torch import nn

from cabrnet.core.utils.prototypes import DisjointLinearClassifier

if TYPE_CHECKING:
    from .model import AudioProtoPNet

_STAGE_TO_FEATURES = {0: 1, 1: 3, 2: 5, 3: 7}
_DOWNSAMPLE_TO_FEATURES = {1: 2, 2: 4, 3: 6}
_STAGE_SUBKEY_MAP = {
    "layer_scale_parameter": "layer_scale",
    "dwconv.weight": "block.0.weight",
    "dwconv.bias": "block.0.bias",
    "layernorm.weight": "block.2.weight",
    "layernorm.bias": "block.2.bias",
    "pwconv1.weight": "block.3.weight",
    "pwconv1.bias": "block.3.bias",
    "pwconv2.weight": "block.5.weight",
    "pwconv2.bias": "block.5.bias",
}


def translate_hf_convnext_to_torchvision(legacy_state: dict[str, Any]) -> dict[str, Any]:
    r"""Translates Hugging Face ConvNeXt parameter names to torchvision names.

    Args:
        legacy_state (dict[str, Any]): Published checkpoint state dictionary.

    Returns:
        Translated backbone state dictionary.
    """
    translated: dict[str, Any] = {}
    for old_key, value in legacy_state.items():
        if old_key == "model.backbone.embeddings.patch_embeddings.weight":
            translated["extractor.convnet.features.0.0.weight"] = value
        elif old_key == "model.backbone.embeddings.patch_embeddings.bias":
            translated["extractor.convnet.features.0.0.bias"] = value
        elif old_key == "model.backbone.embeddings.layernorm.weight":
            translated["extractor.convnet.features.0.1.weight"] = value
        elif old_key == "model.backbone.embeddings.layernorm.bias":
            translated["extractor.convnet.features.0.1.bias"] = value
        elif old_key in {"model.backbone.layernorm.weight", "model.backbone.layernorm.bias"}:
            continue
        elif old_key.startswith("model.backbone.encoder.stages.") and ".layers." in old_key:
            parts = old_key.split(".")
            stage, layer = int(parts[4]), int(parts[6])
            subkey = ".".join(parts[7:])
            mapped = _STAGE_SUBKEY_MAP.get(subkey)
            if mapped is not None and stage in _STAGE_TO_FEATURES:
                if subkey == "layer_scale_parameter":
                    value = value.view(-1, 1, 1)
                translated[f"extractor.convnet.features.{_STAGE_TO_FEATURES[stage]}.{layer}.{mapped}"] = value
        elif old_key.startswith("model.backbone.encoder.stages.") and ".downsampling_layer." in old_key:
            parts = old_key.split(".")
            stage = int(parts[4])
            if stage in _DOWNSAMPLE_TO_FEATURES:
                translated[f"extractor.convnet.features.{_DOWNSAMPLE_TO_FEATURES[stage]}.{parts[6]}.{parts[7]}"] = value
    return translated


def is_protoaudio_state_dict(state_dict: dict[str, Any]) -> bool:
    r"""Returns whether ``state_dict`` uses published ProtoAudio key names.

    Args:
        state_dict (dict[str, Any]): State dictionary to inspect.

    Returns:
        Whether the dictionary uses published ProtoAudio names.
    """
    return any(key.startswith(("model.backbone.", "head.")) for key in state_dict)


def _configure_last_layer(model: "AudioProtoPNet", legacy_state: dict[str, Any]) -> None:
    r"""Configures the classifier head shape required by a published checkpoint.

    Args:
        model (AudioProtoPNet): Model receiving the checkpoint.
        legacy_state (dict[str, Any]): Published checkpoint state dictionary.
    """
    legacy_weight = legacy_state.get("head.last_layer.weight")
    if legacy_weight is None:
        return
    num_prototypes = model.classifier.num_prototypes
    num_classes = model.classifier.num_classes
    has_bias = "head.last_layer.bias" in legacy_state
    if legacy_weight.shape == (num_classes, num_prototypes // num_classes):
        model.classifier.add_module(
            "last_layer",
            DisjointLinearClassifier(
                in_features=num_prototypes, out_features=num_classes, bias=has_bias, non_negative=True
            ),
        )
    elif legacy_weight.shape == (num_classes, num_prototypes):
        model.classifier.add_module("last_layer", nn.Linear(num_prototypes, num_classes, bias=has_bias))


def _check_one_channel_stem(model: "AudioProtoPNet") -> None:
    r"""Validates that the extractor accepts one spectrogram channel.

    Args:
        model (AudioProtoPNet): Model whose stem is checked.
    """
    for module in model.extractor.modules():
        if isinstance(module, nn.Conv2d):
            if module.in_channels != 1:
                raise ValueError(
                    "AudioProtoPNet requires extractor.backbone.in_channels: 1 to load its single-channel spectrogram stem."
                )
            return
    raise TypeError("AudioProtoPNet's extractor must contain a Conv2d stem.")


def load_protoaudio_state_dict(model: "AudioProtoPNet", legacy_state: dict[str, Any]) -> None:
    r"""Loads a published ProtoAudio state dictionary into ``model``.

    Args:
        model (AudioProtoPNet): Model receiving the checkpoint.
        legacy_state (dict[str, Any]): Published checkpoint state dictionary.
    """
    _configure_last_layer(model, legacy_state)
    _check_one_channel_stem(model)
    translated_state = translate_hf_convnext_to_torchvision(legacy_state)
    for old_key, new_key in {
        "head.prototype_vectors": "classifier.prototypes",
        "head.last_layer.weight": "classifier.last_layer.weight",
        "head.last_layer.bias": "classifier.last_layer.bias",
    }.items():
        if old_key in legacy_state:
            translated_state[new_key] = legacy_state[old_key]
    nn.Module.load_state_dict(model, translated_state, strict=False)
    logger.info("Loaded ProtoAudio state dict")
