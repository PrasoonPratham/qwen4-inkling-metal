#!/usr/bin/env python3
"""
FP64 CPU reference implementations and self-tests for every Qwen4-35B-A3B
building block defined in docs/architecture_spec.md.

Uses pure Python standard library (FP64 floats + exact IEEE-754 BF16 RNE)
so it has zero third-party dependencies.
"""

import json
import math
import random
import struct
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"


# =============================================================================
# Exact IEEE-754 BF16 <-> FP64 Helpers
# =============================================================================

def f64_to_bf16_bits(x: float) -> int:
    """Convert Python float (FP64) -> FP32 -> BF16 uint16 (round-to-nearest-even)."""
    f32_bytes = struct.pack("<f", float(x))
    u32 = struct.unpack("<I", f32_bytes)[0]
    if (u32 & 0x7FFFFFFF) > 0x7F800000:
        # Quiet NaN preserve
        return ((u32 >> 16) | 0x0040) & 0xFFFF
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16) & 0xFFFF


def bf16_bits_to_f64(bits: int) -> float:
    u32 = (bits & 0xFFFF) << 16
    return float(struct.unpack("<f", struct.pack("<I", u32))[0])


def q_bf16(x: float) -> float:
    return bf16_bits_to_f64(f64_to_bf16_bits(x))


def q_bf16_vec(xs: List[float]) -> List[float]:
    return [q_bf16(x) for x in xs]


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def silu(x: float) -> float:
    return x * sigmoid(x)


def softplus(x: float) -> float:
    if x > 20.0:
        return x
    return math.log1p(math.exp(x))


def matvec_f64(W: List[List[float]], x: List[float]) -> List[float]:
    """W: [N, K], x: [K] -> [N]"""
    return [sum(w_j * x_j for w_j, x_j in zip(row, x)) for row in W]


def max_abs_diff(a: List[float], b: List[float]) -> float:
    assert len(a) == len(b), f"Length mismatch: {len(a)} vs {len(b)}"
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


# =============================================================================
# 1. RMSNorm Variants: (1 + w) vs Gated (w)
# =============================================================================

def rmsnorm_1pw(x: List[float], w: List[float], group_size: int, eps: float = 1e-6) -> List[float]:
    D = len(x)
    assert len(w) == D
    assert D % group_size == 0
    out = [0.0] * D
    for g0 in range(0, D, group_size):
        seg = x[g0:g0 + group_size]
        mean_sq = sum(v * v for v in seg) / float(group_size)
        inv_rms = 1.0 / math.sqrt(mean_sq + eps)
        for i in range(group_size):
            out[g0 + i] = (seg[i] * inv_rms) * (1.0 + w[g0 + i])
    return out


def rmsnorm_gated(x: List[float], w: List[float], z: List[float], eps: float = 1e-6) -> List[float]:
    D = len(x)
    assert len(w) == D and len(z) == D
    mean_sq = sum(v * v for v in x) / float(D)
    inv_rms = 1.0 / math.sqrt(mean_sq + eps)
    return [(x[i] * inv_rms) * w[i] * sigmoid(z[i]) for i in range(D)]


# =============================================================================
# 2. Hyper-Connections (hc_count=4, hc_lowrank=256)
# =============================================================================

def hyper_connection_pre(
    X: List[float],            # [8192] = 4 * 2048
    w_hc_norm: List[float],    # [8192]
    W_down: List[List[float]], # [256, 8192]
    W_up: List[List[float]],   # [8192, 256]
    W_inject: List[List[float]] = None,  # [4, 8192] if use_combine
    hc_count: int = 4,
    D: int = 2048,
    eps: float = 1e-6,
) -> Tuple[List[float], List[float]]:
    X_hat = rmsnorm_1pw(X, w_hc_norm, group_size=D, eps=eps)
    scaled_x = [v * (1.0 / hc_count) for v in X_hat]
    u = [silu(v) for v in matvec_f64(W_down, scaled_x)]
    alpha_flat = [sigmoid(v) for v in matvec_f64(W_up, u)]
    h_in = [0.0] * D
    for c in range(hc_count):
        base = c * D
        for d in range(D):
            h_in[d] += alpha_flat[base + d] * X_hat[base + d]
    h_in = [v * (1.0 / hc_count) for v in h_in]

    beta_inj = []
    if W_inject is not None:
        beta_inj = [2.0 * sigmoid(v) for v in matvec_f64(W_inject, scaled_x)]
    return h_in, beta_inj


def hyper_connection_inject(
    X: List[float],
    y: List[float],
    beta_inj: List[float],
    hc_count: int = 4,
    D: int = 2048,
) -> List[float]:
    out = list(X)
    for c in range(hc_count):
        b = beta_inj[c]
        base = c * D
        for d in range(D):
            out[base + d] += b * y[d]
    return out


# =============================================================================
# 3. Partial RoPE (NeoX half-rotation for text-only interleaved M-RoPE)
# =============================================================================

def apply_partial_rope_neox(
    x: List[float],  # [n_heads * head_dim]
    n_heads: int,
    head_dim: int,
    rotary_dim: int,
    pos: int,
    theta: float = 10000000.0,
) -> List[float]:
    out = list(x)
    half = rotary_dim // 2
    for h in range(n_heads):
        base = h * head_dim
        for k in range(half):
            inv_freq = 1.0 / (theta ** ((2.0 * k) / float(rotary_dim)))
            angle = float(pos) * inv_freq
            c = math.cos(angle)
            s = math.sin(angle)
            x0 = out[base + k]
            x1 = out[base + k + half]
            out[base + k] = x0 * c - x1 * s
            out[base + k + half] = x0 * s + x1 * c
    return out


# =============================================================================
# 4. Gated DeltaNet: Stepwise Decode vs Chunkwise Prefill (chunk_size = 64)
# =============================================================================

def l2_norm(x: List[float], eps: float = 1e-6) -> List[float]:
    norm = math.sqrt(sum(v * v for v in x) + eps)
    return [v / norm for v in x]


def deltanet_decode_sequence(
    q_seq: List[List[List[float]]],   # [T, 16, dk]
    k_seq: List[List[List[float]]],   # [T, 16, dk]
    v_seq: List[List[List[float]]],   # [T, 32, dv]
    z_seq: List[List[List[float]]],   # [T, 32, dv]
    a_seq: List[List[float]],         # [T, 32]
    b_seq: List[List[float]],         # [T, 32]
    A_log: List[float],               # [32]
    dt_bias: List[float],             # [32]
    norm_w: List[float],              # [dv]
    eps: float = 1e-6,
) -> Tuple[List[List[List[float]]], List[List[List[float]]]]:
    T = len(q_seq)
    n_v_heads = len(v_seq[0])
    dk = len(q_seq[0][0])
    dv = len(v_seq[0][0])
    inv_sqrt_dk = 1.0 / math.sqrt(float(dk))

    S = [[[0.0] * dv for _ in range(dk)] for _ in range(n_v_heads)]
    outputs = []
    for t in range(T):
        t_out = []
        for h in range(n_v_heads):
            kh = h // 2
            q = [val * inv_sqrt_dk for val in l2_norm(q_seq[t][kh], eps=eps)]
            k = l2_norm(k_seq[t][kh], eps=eps)
            v = v_seq[t][h]

            beta = sigmoid(b_seq[t][h])
            g = -math.exp(A_log[h]) * softplus(a_seq[t][h] + dt_bias[h])
            decay = math.exp(g)

            # S = decay * S
            Sh = S[h]
            for i in range(dk):
                row = Sh[i]
                for j in range(dv):
                    row[j] *= decay

            # m = S^T k
            m = [0.0] * dv
            for i in range(dk):
                ki = k[i]
                row = Sh[i]
                for j in range(dv):
                    m[j] += row[j] * ki

            # delta = beta * (v - m)
            delta = [beta * (v[j] - m[j]) for j in range(dv)]

            # S += k outer delta
            for i in range(dk):
                ki = k[i]
                row = Sh[i]
                for j in range(dv):
                    row[j] += ki * delta[j]

            # o = S^T q
            o = [0.0] * dv
            for i in range(dk):
                qi = q[i]
                row = Sh[i]
                for j in range(dv):
                    o[j] += row[j] * qi

            y = rmsnorm_gated(o, norm_w, z_seq[t][h], eps=eps)
            t_out.append(y)
        outputs.append(t_out)
    return outputs, S


def deltanet_chunked_prefill(
    q_seq: List[List[List[float]]],
    k_seq: List[List[List[float]]],
    v_seq: List[List[List[float]]],
    z_seq: List[List[List[float]]],
    a_seq: List[List[float]],
    b_seq: List[List[float]],
    A_log: List[float],
    dt_bias: List[float],
    norm_w: List[float],
    chunk_size: int = 64,
    eps: float = 1e-6,
) -> Tuple[List[List[List[float]]], List[List[List[float]]]]:
    T = len(q_seq)
    n_v_heads = len(v_seq[0])
    dk = len(q_seq[0][0])
    dv = len(v_seq[0][0])
    inv_sqrt_dk = 1.0 / math.sqrt(float(dk))

    S = [[[0.0] * dv for _ in range(dk)] for _ in range(n_v_heads)]
    outputs = [[[0.0] * dv for _ in range(n_v_heads)] for _ in range(T)]

    for c0 in range(0, T, chunk_size):
        C = min(chunk_size, T - c0)
        for h in range(n_v_heads):
            kh = h // 2
            Sh = S[h]

            q_c = []
            k_c = []
            v_beta = []
            k_beta = []
            gamma = []
            acc_g = 0.0
            for idx in range(C):
                t = c0 + idx
                q = [val * inv_sqrt_dk for val in l2_norm(q_seq[t][kh], eps=eps)]
                k = l2_norm(k_seq[t][kh], eps=eps)
                beta = sigmoid(b_seq[t][h])
                g = -math.exp(A_log[h]) * softplus(a_seq[t][h] + dt_bias[h])
                acc_g += g
                gamma.append(acc_g)
                q_c.append(q)
                k_c.append(k)
                v_beta.append([beta * val for val in v_seq[t][h]])
                k_beta.append([beta * val for val in k])

            # M = I + strict_tril((k_beta @ k^T) * exp(gamma_i - gamma_j))
            # Forward substitution for U = M^{-1} v_beta and W = M^{-1} (k_beta * exp(gamma))
            U = [[0.0] * dv for _ in range(C)]
            W = [[0.0] * dk for _ in range(C)]
            for i in range(C):
                rhs_u = list(v_beta[i])
                eg = math.exp(gamma[i])
                rhs_w = [val * eg for val in k_beta[i]]
                for j in range(i):
                    m_ij = sum(k_beta[i][d] * k_c[j][d] for d in range(dk)) * math.exp(gamma[i] - gamma[j])
                    for d in range(dv):
                        rhs_u[d] -= m_ij * U[j][d]
                    for d in range(dk):
                        rhs_w[d] -= m_ij * W[j][d]
                U[i] = rhs_u
                W[i] = rhs_w

            # v_new = U - W @ S_prev
            v_new = [[0.0] * dv for _ in range(C)]
            for i in range(C):
                for j in range(dv):
                    ws = sum(W[i][d] * Sh[d][j] for d in range(dk))
                    v_new[i][j] = U[i][j] - ws

            # o = (q * exp(gamma)) @ S_prev + causal((q @ k^T) * exp(gamma_i - gamma_j)) @ v_new
            for i in range(C):
                t = c0 + i
                eg = math.exp(gamma[i])
                o = [0.0] * dv
                for d in range(dk):
                    qg = q_c[i][d] * eg
                    for j in range(dv):
                        o[j] += qg * Sh[d][j]
                for l in range(i + 1):
                    attn_il = sum(q_c[i][d] * k_c[l][d] for d in range(dk)) * math.exp(gamma[i] - gamma[l])
                    for j in range(dv):
                        o[j] += attn_il * v_new[l][j]
                outputs[t][h] = rmsnorm_gated(o, norm_w, z_seq[t][h], eps=eps)

            # S_next = exp(gamma_{C-1}) * S_prev + sum_{i} (k_i * exp(gamma_{C-1} - gamma_i)) outer v_new[i]
            gamma_end = gamma[C - 1]
            decay_end = math.exp(gamma_end)
            for d in range(dk):
                for j in range(dv):
                    Sh[d][j] *= decay_end
            for i in range(C):
                w_decay = math.exp(gamma_end - gamma[i])
                for d in range(dk):
                    kd = k_c[i][d] * w_decay
                    for j in range(dv):
                        Sh[d][j] += kd * v_new[i][j]

    return outputs, S


# =============================================================================
# 5. QSA (MQA Indexer + Block Pooling + Top-K + Unfinished Tail + Sparse Attn)
# =============================================================================

def qsa_indexer_selected_positions(
    q_idx_t: List[List[float]],    # [4, 128] already normed & partial-RoPE'd
    k_raw_all: List[List[float]],  # [t+1, 128] un-normed, un-rotated raw indexer keys
    k_layernorm_w: List[float],    # [128]
    t: int,
    block_size: int = 4,
    block_budget: int = 512,
    theta: float = 10000000.0,
    eps: float = 1e-6,
) -> List[int]:
    n_valid = t + 1
    complete_blocks = n_valid // block_size
    scale = 1.0 / math.sqrt(128.0)

    scores = []
    for b in range(complete_blocks):
        b_start = b * block_size
        k_mean = [
            sum(k_raw_all[b_start + j][d] for j in range(block_size)) / float(block_size)
            for d in range(128)
        ]
        k_normed = rmsnorm_1pw(k_mean, k_layernorm_w, group_size=128, eps=eps)
        k_pool = apply_partial_rope_neox(k_normed, n_heads=1, head_dim=128, rotary_dim=64, pos=b_start, theta=theta)

        s = 0.0
        for h in range(4):
            dot_val = sum(q_idx_t[h][d] * k_pool[d] for d in range(128))
            if dot_val > 0.0:
                s += dot_val
        scores.append((s * scale, -b, b))  # break ties deterministically by smaller block index

    scores.sort(reverse=True)
    selected_blocks = sorted(item[2] for item in scores[:min(block_budget, complete_blocks)])
    sel_positions = []
    for b in selected_blocks:
        base = b * block_size
        sel_positions.extend([base, base + 1, base + 2, base + 3])

    # Unfinished tail [complete_blocks * block_size .. t]
    for p in range(complete_blocks * block_size, n_valid):
        sel_positions.append(p)
    return sel_positions


def qsa_sparse_attention_step(
    Q: List[List[float]],          # [16, 256]
    gate: List[List[float]],       # [16, 256]
    K_cache: List[List[List[float]]],  # [T, 2, 256]
    V_cache: List[List[List[float]]],  # [T, 2, 256]
    sel_positions: List[int],
    W_o: List[List[float]],        # [2048, 4096]
) -> List[float]:
    scale = 1.0 / math.sqrt(256.0)
    flat_gated = [0.0] * (16 * 256)
    for h in range(16):
        kvh = h // 8
        qh = Q[h]
        logits = [
            sum(qh[d] * K_cache[p][kvh][d] for d in range(256)) * scale
            for p in sel_positions
        ]
        m = max(logits)
        exps = [math.exp(l - m) for l in logits]
        denom = sum(exps)
        probs = [e / denom for e in exps]
        for d in range(256):
            val = sum(probs[idx] * V_cache[p][kvh][d] for idx, p in enumerate(sel_positions))
            flat_gated[h * 256 + d] = val * sigmoid(gate[h][d])
    return matvec_f64(W_o, flat_gated)


# =============================================================================
# 6. MoE (256 experts, top-8 softmax renorm + sigmoid-gated shared expert)
# =============================================================================

def moe_step(
    x: List[float],                   # [D]
    W_router: List[List[float]],      # [E, D]
    W_gate_up: List[List[List[float]]],  # [E, 2*inter, D]
    W_down: List[List[List[float]]],     # [E, D, inter]
    W_sh_gate: List[List[float]],     # [inter, D]
    W_sh_up: List[List[float]],       # [inter, D]
    W_sh_down: List[List[float]],     # [D, inter]
    W_sh_gate_scalar: List[float],    # [D]
    top_k: int = 8,
) -> List[float]:
    D = len(x)
    E = len(W_router)
    inter = len(W_sh_gate)

    router_logits = matvec_f64(W_router, x)
    m = max(router_logits)
    exps = [math.exp(v - m) for v in router_logits]
    denom = sum(exps)
    probs = [e / denom for e in exps]

    ranked = sorted(((probs[e], -e, e) for e in range(E)), reverse=True)[:top_k]
    top_sum = sum(item[0] for item in ranked)

    y_moe = [0.0] * D
    for prob, _, e in ranked:
        w_e = prob / top_sum
        gu = matvec_f64(W_gate_up[e], x)
        act = [silu(gu[i]) * gu[inter + i] for i in range(inter)]
        down = matvec_f64(W_down[e], act)
        for d in range(D):
            y_moe[d] += w_e * down[d]

    sh_g = matvec_f64(W_sh_gate, x)
    sh_u = matvec_f64(W_sh_up, x)
    sh_act = [silu(sh_g[i]) * sh_u[i] for i in range(inter)]
    sh_out = matvec_f64(W_sh_down, sh_act)
    sh_scalar = sigmoid(sum(W_sh_gate_scalar[d] * x[d] for d in range(D)))

    return [y_moe[d] + sh_scalar * sh_out[d] for d in range(D)]


# =============================================================================
# 7. Layer-2 Engram / PLE Hash, Shard Mapping & Gate/Conv
# =============================================================================

PLE_PRIMES = [
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
]
PLE_OFFSETS = [
    0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
]
PLE_MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071]
PLE_EOS_ID = 248044
PLE_SHARD_ROWS = 1250028


def ple_hash_rows(tokens: List[int], t: int) -> List[Tuple[int, int, int]]:
    """
    Returns list of 16 tuples (global_row, shard_idx, local_row) for position t.
    Enforces EOS clamping: predecessors before sequence start or at/before any prior
    eos_id in [t-2, t-1] are replaced by eos_id.
    """
    c0 = tokens[t]
    if t - 1 >= 0 and tokens[t - 1] != PLE_EOS_ID:
        c1 = tokens[t - 1]
        if t - 2 >= 0 and tokens[t - 2] != PLE_EOS_ID:
            c2 = tokens[t - 2]
        else:
            c2 = PLE_EOS_ID
    else:
        c1 = PLE_EOS_ID
        c2 = PLE_EOS_ID

    m0, m1, m2 = PLE_MULTIPLIERS
    mix2 = ((c0 * m0) ^ (c1 * m1)) & 0xFFFFFFFFFFFFFFFF
    mix3 = ((c0 * m0) ^ (c1 * m1) ^ (c2 * m2)) & 0xFFFFFFFFFFFFFFFF

    out = []
    for h in range(16):
        mix = mix2 if h < 8 else mix3
        global_row = (mix % PLE_PRIMES[h]) + PLE_OFFSETS[h]
        shard_idx = global_row // PLE_SHARD_ROWS
        local_row = global_row % PLE_SHARD_ROWS
        out.append((global_row, shard_idx, local_row))
    return out


def ple_signed_sqrt_gate(
    K: List[float],  # [8192] already GroupedRMSNorm'd
    Q: List[float],  # [8192] already GroupedRMSNorm'd
    V: List[float],  # [2048]
    hc_count: int = 4,
    D: int = 2048,
) -> List[float]:
    inv_sqrt_d = 1.0 / math.sqrt(float(D))
    G = [0.0] * (hc_count * D)
    for c in range(hc_count):
        base = c * D
        s_c = sum(K[base + d] * Q[base + d] for d in range(D)) * inv_sqrt_d
        sign_s = 1.0 if s_c > 0.0 else (-1.0 if s_c < 0.0 else 0.0)
        g_tilde = sign_s * math.sqrt(max(abs(s_c), 1e-6))
        g_c = sigmoid(g_tilde)
        for d in range(D):
            G[base + d] = g_c * V[d]
    return G


def ple_dilated_conv1d_sequence(
    G_norm_seq: List[List[float]],  # [T, 8192]
    W_conv: List[List[float]],      # [8192, 4]
) -> List[List[float]]:
    T = len(G_norm_seq)
    dim = len(W_conv)
    out = []
    for t in range(T):
        row = [0.0] * dim
        for d in range(dim):
            acc = 0.0
            for k in range(4):
                src_t = t - (3 - k) * 3  # dilation = 3
                if src_t >= 0:
                    acc += W_conv[d][k] * G_norm_seq[src_t][d]
            row[d] = silu(acc)
        out.append(row)
    return out


# =============================================================================
# 8. Self-Tests & Model Metadata Verification
# =============================================================================

def run_unit_tests() -> None:
    rng = random.Random(12345)

    # 1. BF16 rounding edge cases (RNE)
    assert f64_to_bf16_bits(1.0) == 0x3F80
    assert f64_to_bf16_bits(-2.0) == 0xC000
    assert abs(q_bf16(3.14159265) - 3.140625) < 1e-6
    # Halfway tie to even:
    # 0x3F800000 = 1.0 (even LSB 0), +0x8000 = halfway -> should round to 0x3F80
    half_even = struct.unpack("<f", struct.pack("<I", 0x3F808000))[0]
    assert f64_to_bf16_bits(half_even) == 0x3F80
    # 0x3F810000 (odd LSB 1), +0x8000 = halfway -> should round up to 0x3F82
    half_odd = struct.unpack("<f", struct.pack("<I", 0x3F818000))[0]
    assert f64_to_bf16_bits(half_odd) == 0x3F82
    print("[PASS] BF16 round-to-nearest-even")

    # 2. RMSNorm (1+w) grouped vs global, and RMSNormGated (w)
    x8 = [rng.gauss(0.0, 1.0) for _ in range(16)]
    w0 = [0.0] * 16
    y_g = rmsnorm_1pw(x8, w0, group_size=4)
    y_glob = rmsnorm_1pw(x8, w0, group_size=16)
    assert abs(sum(v * v for v in y_g[:4]) / 4.0 - 1.0) < 1e-5
    assert abs(sum(v * v for v in y_glob) / 16.0 - 1.0) < 1e-5
    assert max_abs_diff(y_g, y_glob) > 1e-3  # distinct!
    z8 = [rng.gauss(0.0, 1.0) for _ in range(16)]
    yg = rmsnorm_gated(x8, [1.0] * 16, z8)
    for i in range(16):
        assert abs(yg[i] - y_glob[i] * sigmoid(z8[i])) < 1e-12
    print("[PASS] RMSNorm (1+w) grouped/global & RMSNormGated (w)")

    # 3. Hyper-Connections
    D_hc = 8
    hc = 4
    X = [rng.gauss(0, 1) for _ in range(hc * D_hc)]
    w_norm = [rng.gauss(0, 0.1) for _ in range(hc * D_hc)]
    W_down = [[rng.gauss(0, 0.1) for _ in range(hc * D_hc)] for _ in range(4)]
    W_up = [[rng.gauss(0, 0.1) for _ in range(4)] for _ in range(hc * D_hc)]
    W_inj = [[rng.gauss(0, 0.1) for _ in range(hc * D_hc)] for _ in range(hc)]
    h_in, beta = hyper_connection_pre(X, w_norm, W_down, W_up, W_inj, hc_count=hc, D=D_hc)
    assert len(h_in) == D_hc and len(beta) == hc
    assert all(0.0 < b < 2.0 for b in beta)
    X_next = hyper_connection_inject(X, [1.0] * D_hc, beta, hc_count=hc, D=D_hc)
    assert abs((X_next[0] - X[0]) - beta[0]) < 1e-12
    print("[PASS] Hyper-Connections pre-mix & post-inject")

    # 4. Partial M-RoPE text-only equivalence
    x_rope = [rng.gauss(0, 1) for _ in range(256)]
    y_rope = apply_partial_rope_neox(x_rope, n_heads=1, head_dim=256, rotary_dim=64, pos=17)
    assert max_abs_diff(x_rope[64:], y_rope[64:]) == 0.0  # unrotated tail untouched
    n_before = sum(v * v for v in x_rope[:64])
    n_after = sum(v * v for v in y_rope[:64])
    assert abs(n_before - n_after) < 1e-12
    print("[PASS] Partial RoPE (rotary_dim=64 on head_dim=256)")

    # 5. Gated DeltaNet: Stepwise decode vs Chunkwise parallel prefill (T=135, chunk=64)
    T, nk, nv, dk, dv = 135, 4, 8, 16, 16
    q_seq = [[[rng.gauss(0, 1) for _ in range(dk)] for _ in range(nk)] for _ in range(T)]
    k_seq = [[[rng.gauss(0, 1) for _ in range(dk)] for _ in range(nk)] for _ in range(T)]
    v_seq = [[[rng.gauss(0, 1) for _ in range(dv)] for _ in range(nv)] for _ in range(T)]
    z_seq = [[[rng.gauss(0, 1) for _ in range(dv)] for _ in range(nv)] for _ in range(T)]
    a_seq = [[rng.gauss(0, 0.5) for _ in range(nv)] for _ in range(T)]
    b_seq = [[rng.gauss(0, 0.5) for _ in range(nv)] for _ in range(T)]
    A_log = [rng.uniform(-2.0, 0.5) for _ in range(nv)]
    dt_bias = [rng.gauss(0, 0.2) for _ in range(nv)]
    norm_w = [1.0 + rng.gauss(0, 0.1) for _ in range(dv)]

    out_dec, S_dec = deltanet_decode_sequence(q_seq, k_seq, v_seq, z_seq, a_seq, b_seq, A_log, dt_bias, norm_w)
    out_chk, S_chk = deltanet_chunked_prefill(q_seq, k_seq, v_seq, z_seq, a_seq, b_seq, A_log, dt_bias, norm_w, chunk_size=64)

    max_out_err = max(max_abs_diff(out_dec[t][h], out_chk[t][h]) for t in range(T) for h in range(nv))
    max_S_err = max(max_abs_diff(S_dec[h][i], S_chk[h][i]) for h in range(nv) for i in range(dk))
    assert max_out_err < 1e-12, f"DeltaNet chunked vs decode out err: {max_out_err}"
    assert max_S_err < 1e-12, f"DeltaNet chunked vs decode state err: {max_S_err}"
    print(f"[PASS] Gated DeltaNet decode vs chunkwise prefill (max_out_err={max_out_err:.2e}, max_S_err={max_S_err:.2e})")

    # 6. QSA indexer + unfinished tail + sparse attention
    T_qsa = 11  # 2 complete blocks [0..3], [4..7], unfinished tail [8, 9, 10]
    k_raw_all = [[rng.gauss(0, 1) for _ in range(128)] for _ in range(T_qsa)]
    q_idx_t = [apply_partial_rope_neox([rng.gauss(0, 1) for _ in range(128)], 1, 128, 64, T_qsa - 1) for _ in range(4)]
    k_ln_w = [0.0] * 128
    sel = qsa_indexer_selected_positions(q_idx_t, k_raw_all, k_ln_w, t=T_qsa - 1, block_size=4, block_budget=1)
    assert len(sel) == 4 + 3  # 1 block of 4 + 3 unfinished tail tokens
    assert sel[-3:] == [8, 9, 10]
    print("[PASS] QSA MQA indexer + unfinished tail [8, 9, 10]")

    # 7. MoE router + top-k + shared expert
    D_m, E_m, inter_m = 8, 16, 4
    x_m = [rng.gauss(0, 1) for _ in range(D_m)]
    W_r = [[rng.gauss(0, 0.2) for _ in range(D_m)] for _ in range(E_m)]
    W_gu = [[[rng.gauss(0, 0.2) for _ in range(D_m)] for _ in range(2 * inter_m)] for _ in range(E_m)]
    W_dn = [[[rng.gauss(0, 0.2) for _ in range(inter_m)] for _ in range(D_m)] for _ in range(E_m)]
    W_sg = [[rng.gauss(0, 0.2) for _ in range(D_m)] for _ in range(inter_m)]
    W_su = [[rng.gauss(0, 0.2) for _ in range(D_m)] for _ in range(inter_m)]
    W_sd = [[rng.gauss(0, 0.2) for _ in range(inter_m)] for _ in range(D_m)]
    W_sgs = [rng.gauss(0, 0.2) for _ in range(D_m)]
    y_moe = moe_step(x_m, W_r, W_gu, W_dn, W_sg, W_su, W_sd, W_sgs, top_k=4)
    assert len(y_moe) == D_m and all(math.isfinite(v) for v in y_moe)
    print("[PASS] MoE top-k softmax renorm + sigmoid shared expert")

    # 8. Layer-2 Engram/PLE hash & EOS clamping & dilated conv1d
    toks = [100, 200, PLE_EOS_ID, 300, 400]
    # At t=3 (tok=300), t-1 is EOS -> both c1 and c2 clamp to EOS; at t=4 (tok=400), c1=300, c2=EOS
    h0 = ple_hash_rows(toks, 0)
    h3 = ple_hash_rows(toks, 3)
    h3_alt = ple_hash_rows([999, 888, PLE_EOS_ID, 300, 400], 3)
    assert h3 == h3_alt, "EOS clamping failed to isolate pre-EOS context!"
    for global_row, s_idx, l_row in h0 + h3:
        assert 0 <= global_row < 160003086
        assert 0 <= s_idx < 128
        assert 0 <= l_row < PLE_SHARD_ROWS
    # Dilated conv1d (dilation=3) check: t=0..2 only see self; t=3 sees t=0 at k=2!
    G_seq = [[float(t + 1)] * 4 for t in range(5)]
    W_conv = [[1.0, 2.0, 3.0, 4.0] for _ in range(4)]
    c_out = ple_dilated_conv1d_sequence(G_seq, W_conv)
    # At t=0: k=3 -> src=0 => silu(4 * 1)
    assert abs(c_out[0][0] - silu(4.0)) < 1e-12
    # At t=3: k=2 -> src=0 (val=1), k=3 -> src=3 (val=4) => silu(3*1 + 4*4 = 19)
    assert abs(c_out[3][0] - silu(19.0)) < 1e-12
    print("[PASS] Layer-2 Engram hash, EOS clamping, shard mapping, dilation=3 conv1d")


def verify_model_metadata() -> None:
    cfg_path = MODEL_DIR / "config.json"
    idx_path = MODEL_DIR / "model.safetensors.index.json"
    if not cfg_path.exists() or not idx_path.exists():
        print("[SKIP] model/config.json or model.safetensors.index.json missing")
        return

    with cfg_path.open() as f:
        cfg = json.load(f)
    tcfg = cfg.get("text_config", cfg)

    assert tcfg["hidden_size"] == 2048
    assert tcfg["num_hidden_layers"] == 40
    assert tcfg["vocab_size"] == 248320
    assert tcfg["hc_count"] == 4
    assert tcfg["hc_lowrank"] == 256
    assert tcfg["num_attention_heads"] == 16
    assert tcfg["num_key_value_heads"] == 2
    assert tcfg["head_dim"] == 256
    assert tcfg["linear_num_key_heads"] == 16
    assert tcfg["linear_num_value_heads"] == 32
    assert tcfg["linear_key_head_dim"] == 128
    assert tcfg["linear_value_head_dim"] == 128
    assert tcfg["num_experts"] == 256
    assert tcfg["num_experts_per_tok"] == 8
    assert tcfg["moe_intermediate_size"] == 512
    assert tcfg["shared_expert_intermediate_size"] == 512
    assert tcfg["max_position_embeddings"] == 1048576

    with idx_path.open() as f:
        idx = json.load(f)
    wmap = idx["weight_map"]
    assert len(wmap) == 1466, f"Expected 1466 tensors, got {len(wmap)}"
    engram_shards = [k for k in wmap if ".ple.ple_embedding.ngram_embedding.shard_" in k]
    mtp_tensors = [k for k in wmap if k.startswith("mtp.")]
    vision_tensors = [k for k in wmap if k.startswith("model.visual.")]
    assert len(engram_shards) == 128
    assert len(mtp_tensors) == 31
    assert len(vision_tensors) == 333
    print(f"[PASS] Model metadata verified: 1,466 tensors (128 Engram shards, 31 MTP, 333 skipped Vision)")


if __name__ == "__main__":
    run_unit_tests()
    verify_model_metadata()
    print("ALL REFERENCE TESTS PASSED")
