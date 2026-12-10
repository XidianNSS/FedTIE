from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AdapterSegment:
    """
    扁平化适配器向量中，一个连续张量切片的元数据。

    该代码库会把所有可训练的适配器张量展平成一个一维向量。
    `start:end` 记录当前张量在全局向量中的区间，`shape` 则保留
    将投影数组还原为原始张量布局所需的信息。
    """

    # 可读的层标识（例如 "blocks.0.attn.q_proj"）。
    layer_name: str
    # 张量在该层中的角色/类型（例如 "lora_A" / "lora_B"）。
    kind: str
    # 展平前的原始张量形状。
    shape: tuple[int, ...]
    # 在全局展平向量中的起始偏移（包含）。
    start: int
    # 在全局展平向量中的结束偏移（不包含）。
    end: int

    @property
    def numel(self) -> int:
        """该切片覆盖的元素数量。"""
        return self.end - self.start


@dataclass
class HSIPProjectionPlan:
    """
    高维更新向量与 theta_d 之间的具体投影映射。

    术语说明：
    - 高维向量：长度为 D 的展平适配器更新。
    - theta_d 向量：长度为 d 的压缩/共享坐标空间。

    该投影由三个对齐数组（长度均为 D）表示：
    - indices[i]：第 i 个高维坐标映射到哪个低维槽位。
    - signs[i]：HSIP 可选的 +/- 符号，用于降低客户端冲突。
    - scales[i]：归一化因子，用于平衡映射后的幅值。
    """

    # 低维目标向量长度（d）。
    theta_d_length: int
    # 用于还原张量形状视图的切片元数据。
    segments: list[AdapterSegment]
    # 槽位分配数组，形状 [D]，取值范围 [0, d)。
    indices: np.ndarray
    # 每个坐标对应的符号（+1/-1），形状 [D]。
    signs: np.ndarray
    # 每个坐标的缩放值，通常为 sign / sqrt(slot_count)，形状 [D]。
    scales: np.ndarray
    # 每个槽位分配到的高维坐标数量，形状 [d]。
    counts: np.ndarray

    @property
    def high_dim_size(self) -> int:
        """返回由分配数组隐含的高维大小 D。"""
        return int(self.indices.shape[0])

    def theta_d_from_high_dim(self, theta_d_high: np.ndarray) -> np.ndarray:
        """
        将高维向量压缩到低维 theta_d。

        多个高维坐标可能映射到同一个 theta_d 槽位。
        `np.add.at` 会执行散点累加，从而把碰撞项累加起来。
        """
        if theta_d_high.shape[0] != self.high_dim_size:
            raise ValueError("Mismatched high-dimensional vector size.")
        out = np.zeros(self.theta_d_length, dtype=np.float32)
        # 对每个 i in [0, D)，执行 out[indices[i]] += scales[i] * theta_d_high[i]。
        np.add.at(out, self.indices, self.scales.astype(np.float32) * theta_d_high.astype(np.float32))
        return out

    def high_dim_from_theta_d(self, theta_d: np.ndarray) -> np.ndarray:
        """
        将低维 theta_d 展开为高维向量。

        该操作通过 `indices` 聚合 theta_d 槽位，并应用逐坐标的
        scale/sign，可视为一种线性解码近似。
        """
        if theta_d.shape[0] != self.theta_d_length:
            raise ValueError("Mismatched low-dimensional vector size.")
        return theta_d[self.indices] * self.scales

    def segment_arrays(self, segment: AdapterSegment) -> tuple[np.ndarray, np.ndarray]:
        """
        返回重塑为单个张量切片形状的投影索引/缩放数组。

        适用于诊断或逐层分析：调用方可查看某个原始张量
        如何被映射到低维槽位中。
        """
        idx = self.indices[segment.start : segment.end].reshape(segment.shape)
        scl = self.scales[segment.start : segment.end].reshape(segment.shape)
        return idx, scl


class HSIPStatsCollector:
    """
    收集预热阶段统计信息，用于构建 HSIP 投影。
    """

    def __init__(self, num_clients: int, high_dim_size: int):
        # 客户端数量 K 与高维坐标数量 D。
        self.num_clients = num_clients
        self.high_dim_size = high_dim_size
        # sum_by_client[k, i] 累积客户端 k 在坐标 i 上的更新。
        self.sum_by_client = np.zeros((num_clients, high_dim_size), dtype=np.float64)
        # sq_sum_by_client 当前在 finalize() 中尚未使用，
        # 但保留用于后续扩展（例如客户端级方差指标）。
        self.sq_sum_by_client = np.zeros((num_clients, high_dim_size), dtype=np.float64)
        # 每个客户端观测到的预热更新次数。
        self.count_by_client = np.zeros(num_clients, dtype=np.int64)
        # 在所有客户端/轮次上聚合的一阶/二阶全局统计量。
        self.total_abs_sum = np.zeros(high_dim_size, dtype=np.float64)
        self.total_sq_sum = np.zeros(high_dim_size, dtype=np.float64)
        self.total_count = 0

    def update(self, client_id: int, delta_high: np.ndarray) -> None:
        """
        为指定客户端输入一次高维本地更新。
        """
        if delta_high.shape[0] != self.high_dim_size:
            raise ValueError("Mismatched update vector shape in HSIPStatsCollector.update().")
        # 客户端级累加器。
        self.sum_by_client[client_id] += delta_high
        self.sq_sum_by_client[client_id] += delta_high * delta_high
        self.count_by_client[client_id] += 1
        # 全局累加器（绝对均值与二阶矩的代理量）。
        self.total_abs_sum += np.abs(delta_high)
        self.total_sq_sum += delta_high * delta_high
        self.total_count += 1

    def finalize(self) -> dict[str, np.ndarray]:
        """
        生成用于分配优化的 HSIP 特征统计量。

        返回字段：
        - u [K, D]：逐客户端平均更新向量。
        - s [D]：平均绝对更新幅值。
        - e [D]：平均平方更新幅值。
        - h [D]：客户端间异质性，即 var(u[:, i])。
        """
        # 对从未贡献更新的客户端，避免除零。
        safe_counts = np.maximum(1, self.count_by_client)[:, None]
        u = self.sum_by_client / safe_counts
        # 当不存在预热样本时，使用 max(1, total_count) 提升鲁棒性。
        s = self.total_abs_sum / max(1, self.total_count)
        e = self.total_sq_sum / max(1, self.total_count)
        # 在逐坐标均值上做客户端方差，得到异质性分数。
        h = np.var(u, axis=0)
        return {
            "u": u.astype(np.float32),  # 形状: [K, D]
            "s": s.astype(np.float32),  # 形状: [D]
            "e": e.astype(np.float32),  # 形状: [D]
            "h": h.astype(np.float32),  # 形状: [D]
        }


def _normalize(x: np.ndarray) -> np.ndarray:
    """
    对一维数组做 z-score 标准化，稳定加权组合。
    """
    mu = float(np.mean(x))
    std = float(np.std(x)) + 1e-8
    return (x - mu) / std


def _balanced_random_indices(high_dim_size: int, theta_d_length: int, seed: int) -> np.ndarray:
    """
    将 D 个坐标近似均匀地随机分配到 d 个槽位。

    每个槽位获得 floor(D/d) 或 ceil(D/d) 个坐标。
    这样既能保证负载均衡，也能在固定 seed 下得到确定性结果。
    """
    # 每个槽位的基础重复次数。
    base_count = high_dim_size // theta_d_length
    # 剩余坐标通过无放回方式分配。
    rem = high_dim_size % theta_d_length
    rng = np.random.default_rng(seed)
    data = np.repeat(np.arange(theta_d_length), base_count)
    if rem > 0:
        extras = rng.choice(theta_d_length, size=rem, replace=False)
        data = np.concatenate([data, extras], axis=0)
    rng.shuffle(data)
    return data.astype(np.int64)


def build_uniform_projection(
    segments: list[AdapterSegment],
    theta_d_length: int,
    seed: int,
) -> HSIPProjectionPlan:
    """
    构建基线投影：采用均衡的随机槽位分配。
    """
    high_dim_size = segments[-1].end if segments else 0
    # 将每个高维坐标分配到一个低维槽位。
    indices = _balanced_random_indices(high_dim_size, theta_d_length, seed)
    # 均匀投影仅保留正号。
    signs = np.ones(high_dim_size, dtype=np.int8)
    # counts[j] 表示映射到槽位 j 的坐标数量。
    counts = np.bincount(indices, minlength=theta_d_length).astype(np.int64)
    # 按 1/sqrt(count) 缩放，使各槽位聚合后的方差量级可比。
    scales = signs.astype(np.float32) / np.sqrt(np.maximum(1, counts[indices]).astype(np.float32))
    return HSIPProjectionPlan(
        theta_d_length=theta_d_length,
        segments=segments,
        indices=indices,
        signs=signs,
        scales=scales.astype(np.float32),
        counts=counts,
    )


def build_hsip_projection(
    segments: list[AdapterSegment],
    theta_d_length: int,
    stats: dict[str, np.ndarray],
    seed: int,
    alpha: float,
    beta: float,
    gamma: float,
    eta: float,
    lam: float,
) -> HSIPProjectionPlan:
    """
    构建 HSIP 投影：分配过程同时感知冲突与统计信息。

    每个候选槽位的代价项包括：
    - 基于客户端画像向量余弦相似度的冲突代价。
    - 槽位在 s/e/h 统计目标总量上的偏差代价。
    - 槽位负载均衡惩罚项。
    """
    if not segments:
        raise ValueError("No adapter segments found for HSIP projection.")
    high_dim_size = segments[-1].end
    if theta_d_length <= 0:
        raise ValueError("theta_d_length must be positive.")
    if theta_d_length > high_dim_size:
        # 最多做到每个槽位一个参数；将 d 截断到 D 以允许空槽位。
        theta_d_length = high_dim_size

    # 由 HSIPStatsCollector.finalize() 计算得到的预热统计量。
    u = stats["u"]  # [K, D]
    s = stats["s"]  # [D]
    e = stats["e"]  # [D]
    h = stats["h"]  # [D]
    if s.shape[0] != high_dim_size:
        raise ValueError("HSIP stats and adapter size mismatch.")

    rng = np.random.default_rng(seed)
    # assignment[i] = 坐标 i 选择的槽位；-1 表示未分配。
    assignment = np.full(high_dim_size, -1, dtype=np.int64)
    # HSIP 可按坐标翻转符号，以降低跨客户端冲突。
    signs = np.ones(high_dim_size, dtype=np.int8)

    # 槽位级目标总量，用于平衡惩罚项。
    target_count = high_dim_size / theta_d_length
    target_s = float(np.sum(s) / theta_d_length)
    target_e = float(np.sum(e) / theta_d_length)
    target_h = float(np.sum(h) / theta_d_length)

    # K：由 u 的形状 [K, D] 得到的客户端数量。
    K = u.shape[0]
    # 逐步维护的槽位计数与统计聚合。
    slot_count = np.zeros(theta_d_length, dtype=np.int64)
    slot_s = np.zeros(theta_d_length, dtype=np.float64)
    slot_e = np.zeros(theta_d_length, dtype=np.float64)
    slot_h = np.zeros(theta_d_length, dtype=np.float64)
    # 每个槽位中带符号客户端画像向量之和，用于余弦冲突计算。
    slot_profile_sum = np.zeros((theta_d_length, K), dtype=np.float64)
    # 每个槽位画像中已贡献坐标的数量。
    slot_profile_count = np.zeros(theta_d_length, dtype=np.int64)

    # 优先处理信息量更高的坐标：
    # - abs_u 反映每个坐标上的整体客户端信号强度。
    # - s/e/h 提供幅值与异质性线索。
    abs_u = np.linalg.norm(u, axis=0)
    priority = (
        0.5 * _normalize(abs_u)
        + 0.2 * _normalize(s.astype(np.float64))
        + 0.2 * _normalize(e.astype(np.float64))
        + 0.1 * _normalize(h.astype(np.float64))
    )
    # 按优先级降序排列。
    order = np.argsort(-priority)

    # 启动阶段：确保每个槽位至少拿到一个高优先级坐标
    # （当 D >= d 时），避免早期评分出现空画像边界情况。
    first = min(theta_d_length, high_dim_size)
    for j in range(first):
        i = int(order[j])
        assignment[i] = j
        signs[i] = 1
        slot_count[j] = 1
        slot_s[j] = float(s[i])
        slot_e[j] = float(e[i])
        slot_h[j] = float(h[i])
        slot_profile_sum[j] = u[:, i]
        slot_profile_count[j] = 1

    # 对剩余坐标执行贪心分配。
    # 为提升效率，仅评估部分候选槽位。
    candidate_size = min(24, theta_d_length)
    for idx in range(first, high_dim_size):
        i = int(order[idx])
        u_i = u[:, i].astype(np.float64)
        u_i_norm = float(np.linalg.norm(u_i)) + 1e-12

        # 通过优先最轻载槽位促进负载均衡。
        least_loaded = np.argsort(slot_count)[: min(8, theta_d_length)]
        # 加入随机探索，避免较差的局部最优。
        random_slots = rng.choice(theta_d_length, size=candidate_size, replace=False)
        # 去重后的候选池用于打分。
        candidates = np.unique(np.concatenate([least_loaded, random_slots], axis=0))

        best_cost = float("inf")
        best_slot = int(candidates[0])
        best_sign = 1
        for j in candidates:
            profile_cnt = slot_profile_count[j]
            profile = slot_profile_sum[j]
            profile_norm = float(np.linalg.norm(profile)) + 1e-12
            # 若槽位已有画像历史，分别评估两种符号下的余弦冲突。
            # 代价越低，表示方向对齐越好。
            cos_cost_pos = 0.0
            cos_cost_neg = 0.0
            if profile_cnt > 0:
                cos_sim_pos = float(np.dot(u_i, profile) / (u_i_norm * profile_norm))
                cos_sim_neg = float(np.dot(-u_i, profile) / (u_i_norm * profile_norm))
                cos_cost_pos = 1.0 - cos_sim_pos
                cos_cost_neg = 1.0 - cos_sim_neg

            if cos_cost_neg < cos_cost_pos:
                sign_choice = -1
                conflict_cost = cos_cost_neg
            else:
                sign_choice = 1
                conflict_cost = cos_cost_pos

            count_cost = (slot_count[j] + 1 - target_count) ** 2
            s_cost = (slot_s[j] + float(s[i]) - target_s) ** 2
            e_cost = (slot_e[j] + float(e[i]) - target_e) ** 2
            h_cost = (slot_h[j] + float(h[i]) - target_h) ** 2
            total_cost = (
                alpha * conflict_cost
                + beta * s_cost
                + gamma * e_cost
                + eta * h_cost
                + lam * count_cost
            )
            # 在加权目标下保留最优候选。
            if total_cost < best_cost:
                best_cost = float(total_cost)
                best_slot = int(j)
                best_sign = int(sign_choice)

        # 提交分配并更新槽位聚合量。
        assignment[i] = best_slot
        signs[i] = best_sign
        slot_count[best_slot] += 1
        slot_s[best_slot] += float(s[i])
        slot_e[best_slot] += float(e[i])
        slot_h[best_slot] += float(h[i])
        slot_profile_sum[best_slot] += best_sign * u_i
        slot_profile_count[best_slot] += 1

    if np.any(assignment < 0):
        raise RuntimeError("HSIP assignment failed: unassigned coordinates found.")

    # 计算最终的逐槽位计数与逐坐标归一化缩放。
    counts = np.bincount(assignment, minlength=theta_d_length).astype(np.int64)
    scales = signs.astype(np.float32) / np.sqrt(np.maximum(1, counts[assignment]).astype(np.float32))
    return HSIPProjectionPlan(
        theta_d_length=theta_d_length,
        segments=segments,
        indices=assignment,
        signs=signs,
        scales=scales.astype(np.float32),
        counts=counts,
    )
