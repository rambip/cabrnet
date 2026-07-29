"""Convert the Perch v2 ONNX artifact into a PerchBackbone state dict.

This file has been entirely written by chatGPT 5.6 codex, I did not review every line.
I take the entire responsability of the bugs it may cause.

The test ensures that with a random input, the output matches the onnx version up to 1e-3 in L2 norm, in the last layer.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import torch
from torch import Tensor, nn

from cabrnet.archs.protomelody.perch_v2 import MBConv, PerchBackbone, PerchModel, ResidualMBConv


def _mbconv(model: PerchBackbone, index: int) -> MBConv:
    return cast(ResidualMBConv, model.blocks[index]).mbconv


def _conv_batch_norm_layers(model: PerchBackbone) -> list[tuple[nn.Conv2d, nn.BatchNorm2d]]:
    layers = [(model.stem_conv, model.stem_bn)]
    for index in range(len(model.blocks)):
        block = _mbconv(model, index)
        if block.has_expand:
            layers.append((block.expand_conv, block.expand_bn))
        layers.extend(
            [
                (block.depthwise_conv, block.depthwise_bn),
                (block.project_conv, block.project_bn),
            ]
        )
    return layers + [(model.head_conv, model.head_bn)]


def _se_layers(model: PerchBackbone) -> list[nn.Linear]:
    return [
        layer
        for index in range(len(model.blocks))
        for layer in (_mbconv(model, index).se.reduce, _mbconv(model, index).se.expand)
    ]


def _copy_conv_batch_norm(
    conv: nn.Conv2d, batch_norm: nn.BatchNorm2d, weight: Tensor, mean: Tensor, scale: Tensor, bias: Tensor
) -> None:
    assert batch_norm.running_mean is not None
    assert batch_norm.running_var is not None
    assert batch_norm.weight is not None
    assert batch_norm.bias is not None
    conv.weight.copy_(weight.transpose(-1, -2))
    batch_norm.running_mean.copy_(-mean)
    batch_norm.running_var.fill_(1)
    batch_norm.weight.copy_(scale * (1 + batch_norm.eps) ** 0.5)
    batch_norm.bias.copy_(bias)


def load_backbone_from_onnx(onnx_path: Path) -> PerchBackbone:
    try:
        import onnx
        from onnx import numpy_helper
    except ImportError as error:
        raise ImportError("Install the project dependencies with `uv sync`.") from error

    graph = onnx.load(onnx_path, load_external_data=False).graph
    tensors = {
        initializer.name: torch.from_numpy(numpy_helper.to_array(initializer).copy())
        for initializer in graph.initializer
    }
    conv_nodes = [node for node in graph.node if node.op_type == "Conv"][1:]
    batch_norm_mul = [
        node
        for node in graph.node
        if "/backbone/" in node.name and "BatchNorm" in node.name and node.name.endswith("/mul1")
    ]
    batch_norm_add = [
        node
        for node in graph.node
        if "/backbone/" in node.name and "BatchNorm" in node.name and node.name.endswith("/add1")
    ]
    se_matmul = [
        node
        for node in graph.node
        if "/backbone/MBConv_" in node.name and "/SqueezeAndExcitation_0/" in node.name and node.op_type == "MatMul"
    ]
    se_add = [
        node
        for node in graph.node
        if "/backbone/MBConv_" in node.name
        and "/SqueezeAndExcitation_0/" in node.name
        and ("/Reduce/add" in node.name or "/Expand/add" in node.name)
    ]

    model = PerchBackbone().eval()
    conv_batch_norm_layers = _conv_batch_norm_layers(model)
    se_layers = _se_layers(model)
    if not (
        len(conv_nodes) == len(batch_norm_mul) == len(batch_norm_add) == len(conv_batch_norm_layers)
        and len(se_matmul) == len(se_add) == len(se_layers)
    ):
        raise ValueError(
            "Unexpected Perch v2 ONNX graph layout: "
            f"{len(conv_nodes)=}, {len(batch_norm_mul)=}, {len(batch_norm_add)=}, "
            f"{len(conv_batch_norm_layers)=}, {len(se_matmul)=}, {len(se_add)=}, {len(se_layers)=}."
        )

    with torch.no_grad():
        for (conv, batch_norm), conv_node, mul_node, add_node in zip(
            conv_batch_norm_layers, conv_nodes, batch_norm_mul, batch_norm_add, strict=True
        ):
            _copy_conv_batch_norm(
                conv,
                batch_norm,
                tensors[conv_node.input[1]],
                tensors[conv_node.input[2]],
                tensors[mul_node.input[1]].reshape(-1),
                tensors[add_node.input[1]].reshape(-1),
            )
        for layer, matmul_node, add_node in zip(se_layers, se_matmul, se_add, strict=True):
            layer.weight.copy_(tensors[matmul_node.input[1]].T)
            layer.bias.copy_(tensors[add_node.input[1]].reshape(-1))
    return model


def load_model_from_onnx(onnx_path: Path) -> PerchModel:
    try:
        import onnx
        from onnx import numpy_helper
    except ImportError as error:
        raise ImportError("Install the project dependencies with `uv sync`.") from error

    graph = onnx.load(onnx_path, load_external_data=False).graph
    tensors = {
        initializer.name: torch.from_numpy(numpy_helper.to_array(initializer).copy())
        for initializer in graph.initializer
    }
    prototype_node = next(node for node in graph.node if "heads_protopnet_logits/dot_general7" in node.name)
    kernel_node = next(node for node in graph.node if "heads_protopnet_logits/mul2" in node.name)
    bias_node = next(node for node in graph.node if "label" in node.output)

    model = PerchModel().eval()
    model.backbone.load_state_dict(load_backbone_from_onnx(onnx_path).state_dict())
    with torch.no_grad():
        prototypes = tensors[prototype_node.input[1]]
        model.classifier.prototypes.copy_(prototypes.reshape(1536, 14795, 4).permute(1, 0, 2))
        model.classifier.kernel.copy_(tensors[kernel_node.input[1]].reshape(14795, 4))
        model.classifier.bias.copy_(tensors[bias_node.input[1]].reshape(-1))
    return model


def verify_model(model: PerchModel, onnx_path: Path) -> None:
    """Checks that the converted backbone and the onnx model give the same output.

    The test passes if the L2 error between the activations of the ONNX model and the backbone is less than 1e-3, on a random input.
    """
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError as error:
        raise ImportError("Install the project dependencies with `uv sync`.") from error

    samples = np.random.default_rng(0).normal(size=(1, 160000)).astype(np.float32)
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    spectrogram, expected_embedding, expected_labels = session.run(
        ["spectrogram", "spatial_embedding", "label"], {"inputs": samples}
    )
    with torch.no_grad():
        actual_embedding = model.backbone(torch.from_numpy(spectrogram).unsqueeze(1).transpose(-1, -2))
        actual_labels = model.classifier(actual_embedding)
    embedding_error = np.linalg.vector_norm(actual_embedding.permute(0, 3, 2, 1).numpy() - expected_embedding)
    label_error = np.linalg.vector_norm(actual_labels.numpy() - expected_labels)
    if embedding_error >= 1e-3 or label_error >= 1e-3:
        raise AssertionError(f"L2 errors: {embedding_error=:.6g}, {label_error=:.6g}; expected both below 1e-3.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("--out", type=Path, default=Path("trained_models/perch_v2.pth"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    model = load_model_from_onnx(args.onnx)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print(f"Wrote {args.out}")
    if args.verify:
        verify_model(model, args.onnx)
        print("Verified spatial embeddings and labels against ONNX (L2 errors < 1e-3).")


if __name__ == "__main__":
    main()
