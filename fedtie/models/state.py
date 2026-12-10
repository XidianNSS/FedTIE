from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn


def extract_trainable_state_dict(model: nn.Module) -> OrderedDict[str, torch.Tensor]:
    """
    提取模型中“可训练参数（requires_grad=True）”的快照。

    设计意图：
    1. 在联邦学习/参数聚合场景下，通常只需要同步可训练部分参数，
       不希望上传或覆盖冻结参数。
    2. 返回 CPU 上的独立副本，避免后续训练过程对原张量的原地修改影响该快照。

    参数：
    - model: 任意 PyTorch 模型。

    返回：
    - OrderedDict[str, Tensor]
      键为参数名（与 model.named_parameters() 一致），值为参数当前值的深拷贝。
    """
    # 使用 OrderedDict 保持参数遍历顺序稳定，便于后续对齐/调试。
    state = OrderedDict()
    # named_parameters() 会递归遍历子模块并返回 (参数名, 参数对象)。
    for name, param in model.named_parameters():
        # 仅收集可训练参数，冻结参数不参与状态导出。
        if param.requires_grad:
            # detach(): 与计算图断开，避免 autograd 跟踪；
            # cpu(): 统一搬到 CPU，便于跨设备存储/通信；
            # clone(): 复制一份独立数据，防止与原参数共享底层存储。
            state[name] = param.detach().cpu().clone()
    return state


def load_trainable_state_dict(model: nn.Module, trainable_state: dict[str, torch.Tensor]) -> None:
    """
    将外部提供的“可训练参数状态”写回模型中同名参数。

    常见用途：
    - 客户端从服务器接收聚合后的可训练参数后，回填到本地模型。
    - 只更新命中的同名参数；不存在的键会被跳过，保证一定的兼容性。

    参数：
    - model: 目标模型（参数将被原地覆盖）。
    - trainable_state: 参数字典，键为参数名，值为对应 Tensor。
    """
    # 先构建一次名称到参数对象的映射，避免在循环中重复查找。
    param_map = dict(model.named_parameters())
    for name, value in trainable_state.items():
        # 若当前状态项在模型中不存在（例如版本差异/命名变化），直接跳过。
        if name not in param_map:
            continue
        param = param_map[name]
        # 将外部张量转换到目标参数的 device/dtype，再执行原地拷贝。
        # 使用 param.data.copy_ 是“直接写值”，不会引入新的计算图节点。
        param.data.copy_(value.to(device=param.device, dtype=param.dtype))


def _is_classifier_param(name: str) -> bool:
    return "classifier" in name or ".score." in name


def extract_lora_classifier_state_dict(
    model: nn.Module,
    include_lora_a: bool,
    include_lora_b: bool,
    include_classifier: bool,
) -> OrderedDict[str, torch.Tensor]:
    """
    Extract LoRA/classifier parameters regardless of `requires_grad`.

    FedSVD updates frozen LoRA A on the server via SVD re-parameterization, so
    model selection checkpoints must include these frozen parameters.
    """
    state = OrderedDict()
    for name, param in model.named_parameters():
        is_lora_a = "lora_A" in name
        is_lora_b = "lora_B" in name
        is_classifier = _is_classifier_param(name)
        if is_lora_a and include_lora_a:
            state[name] = param.detach().cpu().clone()
        elif is_lora_b and include_lora_b:
            state[name] = param.detach().cpu().clone()
        elif is_classifier and include_classifier:
            state[name] = param.detach().cpu().clone()
    return state


def load_parameter_state_dict(model: nn.Module, param_state: dict[str, torch.Tensor]) -> None:
    """Load parameter values by name regardless of `requires_grad`."""
    param_map = dict(model.named_parameters())
    for name, value in param_state.items():
        if name not in param_map:
            continue
        param = param_map[name]
        param.data.copy_(value.to(device=param.device, dtype=param.dtype))


def average_trainable_states(
    states: list[dict[str, torch.Tensor]],
    weights: list[float],
) -> OrderedDict[str, torch.Tensor]:
    """
    对多个“可训练参数状态”做加权平均，返回聚合后的参数字典。

    典型场景：
    - 联邦学习中的服务器聚合（如 FedAvg 的加权版本）。

    参数：
    - states: 多个客户端/节点上传的参数字典列表。
    - weights: 与 states 一一对应的权重（通常与样本量相关）。

    返回：
    - OrderedDict[str, Tensor]，每个参数键对应加权平均后的张量。

    注意：
    - 该函数默认所有 state 的键集合一致，且每个键对应张量形状可相加；
      若不一致会在访问或运算阶段触发异常。
    """
    # 基本输入校验：不能为空。
    if not states:
        raise ValueError("states is empty")
    # 基本输入校验：状态数与权重数必须一致。
    if len(states) != len(weights):
        raise ValueError("states and weights length mismatch")
    # 权重和必须为正，避免除零或“全零/负权重”导致的非法归一化。
    w_sum = sum(weights)
    if w_sum <= 0:
        raise ValueError("weights sum must be positive")
    # 归一化权重，保证总和为 1，便于做凸组合。
    norm_w = [float(w) / float(w_sum) for w in weights]

    # 聚合输出同样使用 OrderedDict，保持键顺序稳定。
    out = OrderedDict()
    # 以第一个状态的键顺序作为基准顺序。
    keys = list(states[0].keys())
    for k in keys:
        # 使用 None 作为首次累加标记，避免预先创建零张量。
        agg = None
        for st, w in zip(states, norm_w):
            # 统一转为 float 进行加权累加，减少低精度（如 fp16/bf16）累计误差。
            t = st[k].float()
            # 首次赋值，后续执行累加。
            agg = t * w if agg is None else agg + t * w
        # 保存该参数键的聚合结果。
        out[k] = agg
    return out
