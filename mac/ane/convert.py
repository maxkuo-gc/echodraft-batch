"""Convert the audio encoder of an MLX Qwen3-ASR to Core ML for the Neural Engine.

    python convert.py <mlx model folder> <output.mlpackage>

Input: one 8-second window as eight one-second mel chunks (8, 1, 128, 100), and an additive attention mask
(1, 1, 104, 104). Output: (1, width, 1, 104). Needs coremltools 9, safetensors and scipy; the model folder is read as is."""
import json
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from safetensors import safe_open

from gelu import gelu


def dequantize(weight, scales, biases, bits, group):
    """MLX affine quantization, 8 bits: value = scale * q + bias, one scale and bias per group of columns."""
    assert bits == 8, "only 8-bit weights are supported"
    q = weight.view(np.uint8).astype(np.float32).reshape(weight.shape[0], -1, group)
    return (q * scales.astype(np.float32)[..., None] + biases.astype(np.float32)[..., None]).reshape(weight.shape[0], -1)


def load(folder):
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    quant = json.loads((folder / "quantization_config.json").read_text()) if (folder / "quantization_config.json").exists() else {}
    quant = config.get("quantization") or quant.get("quantization") or quant
    raw = {}
    for path in folder.glob("*.safetensors"):
        with safe_open(path, "np") as f:
            for key in f.keys():
                if "audio_tower." in key:
                    raw[key.split("audio_tower.")[1]] = f.get_tensor(key)
    out = {}
    for key, value in raw.items():
        name, kind = key.rsplit(".", 1)
        if kind == "weight":
            if f"{name}.scales" in raw:
                value = dequantize(value, raw[f"{name}.scales"], raw[f"{name}.biases"], quant.get("bits", 8), quant.get("group_size", 64))
            out[key] = value.astype(np.float32)
        elif kind == "bias":
            out[key] = value.astype(np.float32)
    return out


def positions(count, width, longest=10000.0):
    step = np.log(longest) / (width // 2 - 1)
    angle = np.arange(count)[:, None] * np.exp(-step * np.arange(width // 2))[None]
    return np.concatenate([np.sin(angle), np.cos(angle)], axis=1).astype(np.float32)


def build(z):
    width = z["ln_post.weight"].shape[0]
    layers = 1 + max(int(k.split(".")[1]) for k in z if k.startswith("layers."))
    size = 64
    heads, flat = width // size, z["conv_out.weight"].shape[1]
    table = positions(13, width).T[None, :, None]

    def linear(x, name):  # (1, width, 1, length) layout, where a linear layer is a 1x1 convolution
        extra = {"bias": z[f"{name}.bias"]} if f"{name}.bias" in z else {}
        return mb.conv(x=x, weight=z[f"{name}.weight"][:, :, None, None], **extra)

    def conv(x, name):
        weight = z[f"{name}.weight"].transpose(0, 3, 1, 2)
        return gelu(mb, mb.conv(x=x, weight=weight, bias=z[f"{name}.bias"], strides=[2, 2], pad_type="custom", pad=[1, 1, 1, 1]))

    def norm(x, name):
        x = mb.layer_norm(x=x, axes=[1], epsilon=np.float32(1e-5))
        return mb.add(x=mb.mul(x=x, y=z[f"{name}.weight"][None, :, None, None]), y=z[f"{name}.bias"][None, :, None, None])

    @mb.program(input_specs=[mb.TensorSpec(shape=(8, 1, 128, 100), dtype=types.fp32),
                             mb.TensorSpec(shape=(1, 1, 104, 104), dtype=types.fp32)], opset_version=ct.target.macOS15)
    def program(mel, mask):
        parts = [conv(conv(p, "conv2d1"), "conv2d2") for p in mb.split(x=mel, num_splits=4, axis=0)]  # smaller pieces stay on chip
        x = conv(mb.concat(values=parts, axis=0), "conv2d3")
        x = mb.add(x=linear(mb.reshape(x=x, shape=[8, flat, 1, 13]), "conv_out"), y=table)
        x = mb.reshape(x=mb.transpose(x=mb.reshape(x=x, shape=[1, 8, width, 13]), perm=[0, 2, 1, 3]), shape=[1, width, 1, 104])
        for i in range(layers):
            name = f"layers.{i}"
            h = norm(x, f"{name}.self_attn_layer_norm")
            q, k, v = (mb.reshape(x=linear(h, f"{name}.self_attn.{p}_proj"), shape=[1, heads, size, 104]) for p in "qkv")
            scores = mb.mul(x=mb.matmul(x=q, y=k, transpose_x=True), y=np.float32(size ** -0.5))
            weights = mb.softmax(x=mb.add(x=scores, y=mask), axis=-1)
            h = mb.reshape(x=mb.matmul(x=v, y=weights, transpose_y=True), shape=[1, width, 1, 104])
            x = mb.add(x=x, y=linear(h, f"{name}.self_attn.out_proj"))
            h = gelu(mb, linear(norm(x, f"{name}.final_layer_norm"), f"{name}.fc1"))
            x = mb.add(x=x, y=linear(h, f"{name}.fc2"))
        return linear(gelu(mb, linear(norm(x, "ln_post"), "proj1")), "proj2")

    return program


if __name__ == "__main__":
    model = ct.convert(build(load(sys.argv[1])), minimum_deployment_target=ct.target.macOS15,
                       compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    model.save(sys.argv[2])
    print("saved", sys.argv[2])
