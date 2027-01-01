# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The frozen backbones: DINOv2-S, DINOv2-B, DeiT-Tiny and a pretrained ResNet-18, all from public weights."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class BackboneSpec:
    """``small_input`` is the input size for source images below 100 pixels, ``large_input`` for all others."""

    name: str
    timm_name: str
    small_input: int
    large_input: int
    repository: str | None = None

    def input_size(self, source_size: int) -> int:
        return self.small_input if source_size < 100 else self.large_input


BACKBONES: dict[str, BackboneSpec] = {
    spec.name: spec
    for spec in (
        BackboneSpec("dinov2_s", "vit_small_patch14_dinov2", 112, 224, "facebook/dinov2-small"),
        BackboneSpec("dinov2_b", "vit_base_patch14_dinov2", 112, 224, "facebook/dinov2-base"),
        BackboneSpec("deit_ti", "deit_tiny_patch16_224.fb_in1k", 224, 224),
        BackboneSpec("resnet18", "resnet18.tv_in1k", 224, 224),
    )
}


def _timm_names(state: dict[str, Tensor], depth: int = 12) -> dict[str, Tensor]:
    """Rename the DINOv2 weights of the Hugging Face format to the names of timm."""
    out = {
        "cls_token": state["embeddings.cls_token"],
        "pos_embed": state["embeddings.position_embeddings"],
        "patch_embed.proj.weight": state["embeddings.patch_embeddings.projection.weight"],
        "patch_embed.proj.bias": state["embeddings.patch_embeddings.projection.bias"],
        "norm.weight": state["layernorm.weight"],
        "norm.bias": state["layernorm.bias"],
    }
    for i in range(depth):
        source, target = f"encoder.layer.{i}.", f"blocks.{i}."
        for part in ("weight", "bias"):
            attention = [state[f"{source}attention.attention.{key}.{part}"] for key in ("query", "key", "value")]
            out[f"{target}attn.qkv.{part}"] = torch.cat(attention)
            out[f"{target}attn.proj.{part}"] = state[f"{source}attention.output.dense.{part}"]
            for layer in ("norm1", "norm2", "mlp.fc1", "mlp.fc2"):
                out[f"{target}{layer}.{part}"] = state[f"{source}{layer}.{part}"]
        for j in (1, 2):
            out[f"{target}ls{j}.gamma"] = state[f"{source}layer_scale{j}.lambda1"]
    return out


def create_backbone(name: str) -> nn.Module:
    """A backbone without classification head. The weights are downloaded on first use."""
    import timm

    if name not in BACKBONES:
        raise ValueError(f"unknown backbone {name!r}, choose from {', '.join(BACKBONES)}")
    spec = BACKBONES[name]
    if spec.repository is None:
        return timm.create_model(spec.timm_name, pretrained=True, num_classes=0)
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    model = timm.create_model(spec.timm_name, pretrained=False, num_classes=0, img_size=518, dynamic_img_size=True)
    model.load_state_dict(_timm_names(load_file(hf_hub_download(spec.repository, "model.safetensors"))))
    return model


def standardise(images: Tensor) -> Tensor:
    """Subtract the ImageNet mean and divide by its standard deviation, for images in ``[0, 1]``."""
    mean = images.new_tensor(MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(STD).view(1, 3, 1, 1)
    return (images - mean) / std


def prepare(images: Tensor, size: int) -> Tensor:
    """``uint8`` images ``[B, 3, H, W]`` as network input of ``size`` pixels."""
    images = images.float() / 255
    if images.shape[-1] != size:
        images = F.interpolate(images, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
    return standardise(images)
