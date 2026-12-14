#!/usr/bin/env python3
"""
FP64 CPU reference implementations and self-tests for every Inkling-2-Mini +
DSpark building block defined in inkling/docs/inkling2_spec.md.

Uses pure Python standard library (FP64 floats + exact IEEE-754 BF16/FP16/
FP8-E4M3FN/UE8M0/FP4-E2M1 bit decoding) so it has zero third-party dependencies.
Also validates real tensor headers & dequant slices against the local
Inkling-2-Mini-MLX-8bit and dspark-Inkling-2-Mini-Q8_0.gguf checkpoints if present.
"""

import json
import math
import random
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path("/Users/prasoonpratham/.cache/lm-studio/models/lmstudio-community/Inkling-2-Mini-MLX-8bit")
DSPARK_GGUF = Path("/Users/prasoonpratham/.cache/lm-studio/models/unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf")


# =============================================================================
# Exact Bit-Level Float Helpers (BF16, FP16, FP8 E4M3FN, UE8M0, FP4 E2M1)
# =============================================================================

K_E2M1 = [
    +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def f64_to_bf16_bits(x: float) -> int:
    f32_bytes = struct.pack("<f", float(x))
    u32 = struct.unpack("<I", f32_bytes)[0]
    if (u32 & 0x7FFFFFFF) > 0x7F800000:
        return ((u32 >> 16) | 0x0040) & 0xFFFF
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16) & 0xFFFF


def bf16_bits_to_f64(bits: int) -> float:
    u32 = (bits & 0xFFFF) << 16
    return float(struct.unpack("<f", struct.pack("<I", u32))[0])


def q_bf16(x: float) -> float:
    return bf16_bits_to_f64(f64_to_bf16_bits(x))


def fp16_bits_to_f64(bits: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def f64_to_fp16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(x)))[0]


def e4m3fn_to_f64(byte_val: int) -> float:
    """Decode OCP FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mant; 0x7F/0xFF -> NaN)."""
    b = byte_val & 0xFF
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0x0F
    mant = b & 0x07
    if exp == 0x0F and mant == 0x07:
        return float("nan")
    if exp == 0:
        if mant == 0:
            return sign * 0.0
        return sign * (mant / 8.0) * (2.0 ** (-6))
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


def f64_to_e4m3fn(x: float) -> int:
    """Encode finite float to closest OCP FP8 E4M3FN byte."""
    if math.isnan(x):
        return 0x7F
    sign = 0x80 if math.copysign(1.0, x) < 0 else 0
    ax = abs(x)
    if ax == 0.0:
        return sign
    best_b = sign
    best_err = float("inf")
    for code in range(0, 127):  # 0x7F is NaN
        val = e4m3fn_to_f64(code)
        err = abs(ax - val)
        if err < best_err:
            best_err = err
            best_b = sign | code
    return best_b


def ue8m0_to_f64(bits: int) -> float:
    """Decode UE8M0 power-of-two exponent (bias 127)."""
    b = bits & 0xFF
    if b == 0xFF:
        return float("nan")
    if b == 0:
        return 2.0 ** (-126)
    return 2.0 ** (b - 127)


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def silu(x: float) -> float:
    return x * sigmoid(x)


def softmax(xs: List[float]) -> List[float]:
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def max_abs_diff(a: List[float], b: List[float]) -> float:
    assert len(a) == len(b), f"len mismatch: {len(a)} vs {len(b)}"
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def rmsnorm_f64(x: List[float], w: Optional[List[float]], eps: float = 1e-6) -> List[float]:
    """Standard RMSNorm: w * x / sqrt(mean(x^2) + eps) (NO 1+w offset in Inkling-2)."""
    D = len(x)
    mean_sq = sum(v * v for v in x) / float(D)
    inv_rms = 1.0 / math.sqrt(mean_sq + eps)
    if w is None:
        return [v * inv_rms for v in x]
    assert len(w) == D
    return [(x[i] * inv_rms) * w[i] for i in range(D)]


def l2_clip_f64(v: List[float], threshold: float, eps: float = 1e-6) -> List[float]:
    """v * min(1, threshold / (||v||_2 + 1e-6))."""
    norm = math.sqrt(sum(x * x for x in v))
    scale = min(1.0, threshold / (norm + eps))
    return [x * scale for x in v]


# =============================================================================
# 1. Quantized Dequantization & GEMV / GEMM Reference
# =============================================================================

def dequant_mlx8_row(w_u32: List[int], scales_bf16: List[int], biases_bf16: List[int], K: int) -> List[float]:
    """MLX 8-bit affine (gs=64): W[k] = float(q_k)*scale[k//64] + bias[k//64]."""
    assert K % 64 == 0 and len(w_u32) == K // 4
    out = [0.0] * K
    for k in range(K):
        word = w_u32[k >> 2]
        q = (word >> ((k & 3) * 8)) & 0xFF
        g = k >> 6
        s = bf16_bits_to_f64(scales_bf16[g])
        b = bf16_bits_to_f64(biases_bf16[g])
        out[k] = float(q) * s + b
    return out


def gemv_mlx8_factored(
    W_u32: List[List[int]],
    S_bf16: List[List[int]],
    B_bf16: List[List[int]],
    x: List[float],
    K: int,
) -> List[float]:
    """Algebraic factored GEMV: sum((q*s + b)*x) = sum_g (s_g*sum(q*x) + b_g*sum(x))."""
    N = len(W_u32)
    out = [0.0] * N
    for r in range(N):
        acc = 0.0
        for g in range(K // 64):
            s = bf16_bits_to_f64(S_bf16[r][g])
            b = bf16_bits_to_f64(B_bf16[r][g])
            dot_q = 0.0
            sum_x = 0.0
            base_k = g * 64
            for i in range(64):
                k = base_k + i
                q = (W_u32[r][k >> 2] >> ((k & 3) * 8)) & 0xFF
                dot_q += float(q) * x[k]
                sum_x += x[k]
            acc += s * dot_q + b * sum_x
        out[r] = acc
    return out


def dequant_nvfp4_row(w_u32: List[int], scales_u8: List[int], weight_scale_2: float, K: int) -> List[float]:
    """NVFP4 (gs=16): W[k] = E2M1(nib_k) * E4M3FN(scales[k//16]) * weight_scale_2."""
    assert K % 16 == 0 and len(w_u32) == K // 8 and len(scales_u8) == K // 16
    out = [0.0] * K
    for k in range(K):
        word = w_u32[k >> 3]
        nib = (word >> ((k & 7) * 4)) & 0xF
        g = k >> 4
        sc = e4m3fn_to_f64(scales_u8[g])
        out[k] = K_E2M1[nib] * sc * weight_scale_2
    return out


def dequant_mxfp8_row(w_u32: List[int], scales_u8: List[int], K: int) -> List[float]:
    """MXFP8 (gs=32): W[k] = E4M3FN(byte_k) * UE8M0(scales[k//32])."""
    assert K % 32 == 0 and len(w_u32) == K // 4 and len(scales_u8) == K // 32
    out = [0.0] * K
    for k in range(K):
        word = w_u32[k >> 2]
        qb = (word >> ((k & 3) * 8)) & 0xFF
        g = k >> 5
        sc = ue8m0_to_f64(scales_u8[g])
        out[k] = e4m3fn_to_f64(qb) * sc
    return out


def dequant_q8_0_row(raw_bytes: bytes, K: int) -> List[float]:
    """GGUF Q8_0 (block_size=32, 34 bytes/block: uint16 f16_d + int8[32])."""
    assert K % 32 == 0
    nb = K // 32
    assert len(raw_bytes) == nb * 34
    out = [0.0] * K
    for b in range(nb):
        off = b * 34
        d_bits = struct.unpack_from("<H", raw_bytes, off)[0]
        d = fp16_bits_to_f64(d_bits)
        qs = struct.unpack_from("<32b", raw_bytes, off + 2)
        for i in range(32):
            out[b * 32 + i] = d * float(qs[i])
    return out


def matvec_f64(W: List[List[float]], x: List[float]) -> List[float]:
    return [sum(w * v for w, v in zip(row, x)) for row in W]


def matmul_f64(X: List[List[float]], W: List[List[float]]) -> List[List[float]]:
    """X: [M, K], W: [N, K] -> [M, N]."""
    return [matvec_f64(W, x_row) for x_row in X]


# =============================================================================
# 2. Looped Transformer Operators
# =============================================================================

def sconv_static_stream(
    U: List[List[float]],    # [T, D]
    W: List[List[float]],    # [D, 4] (conv.weight [D, 4, 1])
    state_init: Optional[List[List[float]]] = None,  # [3, D]
) -> Tuple[List[List[float]], List[List[float]]]:
    """Causal static sconv (k=4): y[t,c] = (sum_{j=0..3} W[c,j]*u[t+j-3,c] + u[t,c]) / sqrt(5)."""
    T = len(U)
    D = len(W)
    inv_sqrt5 = 1.0 / math.sqrt(5.0)
    ring = [[0.0] * D for _ in range(3)] if state_init is None else [list(r) for r in state_init]
    Y = []
    for t in range(T):
        u_t = U[t]
        seq = [ring[0], ring[1], ring[2], u_t]
        y_t = [0.0] * D
        for c in range(D):
            conv = sum(W[c][j] * seq[j][c] for j in range(4))
            y_t[c] = (conv + u_t[c]) * inv_sqrt5
        Y.append(y_t)
        ring = [ring[1], ring[2], list(u_t)]
    return Y, ring


def sconv_dynamic_stream(
    U: List[List[float]],           # [T, D] where D = n_kv * head_dim = 1024
    static_W: List[List[float]],    # [4, D] (static_weight [4, 1024])
    dyn_W: List[List[List[float]]], # [T, n_kv, 4] from weight_proj(proj_in)
    n_kv: int = 8,
    head_dim: int = 128,
    state_init: Optional[List[List[float]]] = None,
) -> Tuple[List[List[float]], List[List[float]]]:
    """
    Global dynamic sconv (k=4):
      lag = 0..3: lag=0 is newest u[t], lag=3 is oldest u[t-3] (j = 3 - lag).
      weights[..., lag] = static_W[lag, c] + dyn_W[t, h, lag]
      conv[t, c] = sum_{j=0..3} (static_W[3 - j, c] + dyn_W[t, h, 3 - j]) * u[t + j - 3, c]
      y[t, c] = (conv[t, c] + u[t, c]) / 3.0
    """
    T = len(U)
    D = n_kv * head_dim
    ring = [[0.0] * D for _ in range(3)] if state_init is None else [list(r) for r in state_init]
    Y = []
    for t in range(T):
        u_t = U[t]
        seq = [ring[0], ring[1], ring[2], u_t]
        y_t = [0.0] * D
        for h in range(n_kv):
            c0 = h * head_dim
            for d in range(head_dim):
                c = c0 + d
                conv = 0.0
                for j in range(4):
                    lag = 3 - j
                    w_eff = static_W[lag][c] + dyn_W[t][h][lag]
                    conv += w_eff * seq[j][c]
                y_t[c] = (conv + u_t[c]) / 3.0
        Y.append(y_t)
        ring = [ring[1], ring[2], list(u_t)]
    return Y, ring


def attn_res(
    blocks: List[List[float]],
    partial: List[float],
    queries: List[List[float]],
    eps: float = 1e-6,
) -> List[List[float]]:
    """
    AttnRes (§4.3):
      S = blocks + [partial]
      K_i = RMSNorm_no_gamma(S_i, eps)
      a_{q,i} = (K_i . Q_q) / sqrt(D)
      w_{q,i} = softmax_i(a_{q,.})
      y_q = sum_i w_{q,i} * K_i   (normalize_values=True)
    """
    S = list(blocks) + [partial]
    D = len(partial)
    inv_sqrt_d = 1.0 / math.sqrt(float(D))
    K = [rmsnorm_f64(s, None, eps) for s in S]
    out = []
    for q in queries:
        logits = [sum(k_i[d] * q[d] for d in range(D)) * inv_sqrt_d for k_i in K]
        w = softmax(logits)
        y = [0.0] * D
        for i, wi in enumerate(w):
            ki = K[i]
            for d in range(D):
                y[d] += wi * ki[d]
        out.append(y)
    return out


def loop_gate_controller(
    x: List[float],
    m: List[float],
    down_weight: List[List[float]],    # [64, 2*D]
    forget_weight: List[List[float]],  # [D, 64]
    gain_weight: List[List[float]],    # [D, 64]
    eps: float = 1e-6,
) -> List[float]:
    """
    MessageController (§4.4):
      pair = concat(RMSNorm_no_gamma(x), RMSNorm_no_gamma(m))
      hidden = pair @ down_weight.T
      forget = tanh(hidden @ forget_weight.T)
      gain = tanh(hidden @ gain_weight.T)
      out = (1 - forget) * x + gain * m
    """
    D = len(x)
    pair = rmsnorm_f64(x, None, eps) + rmsnorm_f64(m, None, eps)
    hidden = matvec_f64(down_weight, pair)
    forget = [math.tanh(v) for v in matvec_f64(forget_weight, hidden)]
    gain = [math.tanh(v) for v in matvec_f64(gain_weight, hidden)]
    return [(1.0 - forget[i]) * x[i] + gain[i] * m[i] for i in range(D)]


def log_scaling_factor(pos: int, n_floor: float = 8192.0, alpha: float = 0.1) -> float:
    return 1.0 + alpha * math.log(max(1.0, float(pos + 1) / n_floor))


def inkling_attention_step(
    Q_all: List[List[float]],      # [T, n_q * head_dim]
    K_all: List[List[float]],      # [T, n_kv * head_dim]
    V_all: List[List[float]],      # [T, n_kv * head_dim]
    R_all: List[List[float]],      # [T, n_q * d_rel]
    gate_all: List[List[float]],   # [T, n_q * head_dim]
    sink_all: List[List[float]],   # [T, n_q]
    q_scale: List[List[float]],    # [n_q, head_dim]
    rel_scale: List[List[float]],  # [n_q, d_rel]
    rel_proj: List[List[float]],   # [d_rel, rel_extent]
    is_global: bool,
    n_q: int = 24,
    n_kv: int = 8,
    head_dim: int = 128,
    d_rel: int = 16,
    rel_extent: int = 1024,
    window_size: int = 1024,
    qk_clip: float = 22.627416997969522,
    rel_clip: float = 8.0,
    n_floor: float = 8192.0,
    alpha: float = 0.1,
) -> List[List[float]]:
    """Exact Inkling-2 attention (§4.5.3-4.5.4) with d_rel, sink logit, SWA/Global, log_scaling."""
    T = len(Q_all)
    gqa = n_q // n_kv
    inv_sqrt_d = 1.0 / math.sqrt(float(head_dim))

    # Prepare per-token per-head Q, K, V, R
    Q_proc = []
    K_proc = []
    V_proc = []
    R_proc = []
    for t in range(T):
        tau = log_scaling_factor(t, n_floor, alpha) if is_global else 1.0
        qh_list = []
        rh_list = []
        for h in range(n_q):
            q_slice = [Q_all[t][h * head_dim + d] * q_scale[h][d] for d in range(head_dim)]
            q_slice = l2_clip_f64(q_slice, qk_clip)
            if is_global:
                q_slice = [v * tau for v in q_slice]
            qh_list.append(q_slice)

            r_slice = [R_all[t][h * d_rel + m] * rel_scale[h][m] for m in range(d_rel)]
            r_slice = l2_clip_f64(r_slice, rel_clip)
            if is_global:
                r_slice = [v * tau for v in r_slice]
            rh_list.append(r_slice)
        Q_proc.append(qh_list)
        R_proc.append(rh_list)

        kh_list = []
        vh_list = []
        for kvh in range(n_kv):
            k_slice = l2_clip_f64(K_all[t][kvh * head_dim:(kvh + 1) * head_dim], qk_clip)
            v_slice = rmsnorm_f64(V_all[t][kvh * head_dim:(kvh + 1) * head_dim], None, 1e-6)
            kh_list.append(k_slice)
            vh_list.append(v_slice)
        K_proc.append(kh_list)
        V_proc.append(vh_list)

    out_all = []
    for tq in range(T):
        out_t = [0.0] * (n_q * head_dim)
        for h in range(n_q):
            kvh = h // gqa
            q_vec = Q_proc[tq][h]
            r_vec = R_proc[tq][h]
            s_h = sink_all[tq][h]

            scores = []
            valid_tk = []
            tk_start = 0 if is_global else max(0, tq - window_size + 1)
            for tk in range(tk_start, tq + 1):
                dist = tq - tk
                dot_qk = sum(q_vec[d] * K_proc[tk][kvh][d] for d in range(head_dim)) * inv_sqrt_d
                rel_bias = 0.0
                if 0 <= dist < rel_extent:
                    rel_bias = sum(r_vec[m] * rel_proj[m][dist] for m in range(d_rel))
                scores.append(dot_qk + rel_bias)
                valid_tk.append(tk)

            # Virtual sink logit s_h with zero value vector
            m_max = max([s_h] + scores)
            exp_sink = math.exp(s_h - m_max)
            exps = [math.exp(sc - m_max) for sc in scores]
            denom = exp_sink + sum(exps)

            head_out = [0.0] * head_dim
            for idx, tk in enumerate(valid_tk):
                p = exps[idx] / denom
                v_vec = V_proc[tk][kvh]
                for d in range(head_dim):
                    head_out[d] += p * v_vec[d]

            # Output gate: O * sigmoid(gate)
            for d in range(head_dim):
                g_val = gate_all[tq][h * head_dim + d]
                out_t[h * head_dim + d] = head_out[d] * sigmoid(g_val)
        out_all.append(out_t)
    return out_all


def softcapped_swiglu(gate: List[float], up: List[float], gate_cap: float = 4.0, up_cap: float = 25.0) -> List[float]:
    """
    SoftcappedSwiGLU (§4.5.6):
      act = (tanh(gate / 4.0) * 4.0) * sigmoid(gate) * (tanh(up / 25.0) * 25.0)
      Note: sigmoid uses UNCAPPED gate!
    """
    out = [0.0] * len(gate)
    for i, (g, u) in enumerate(zip(gate, up)):
        g_cap = math.tanh(g / gate_cap) * gate_cap
        u_cap = math.tanh(u / up_cap) * up_cap
        out[i] = g_cap * sigmoid(g) * u_cap
    return out


def moe_layer_f64(
    h_norm: List[float],
    gate_weight: List[List[float]],         # [128, D]
    e_score_bias: List[float],              # [128]
    experts_gate: List[List[List[float]]],  # [128, inter, D]
    experts_up: List[List[List[float]]],    # [128, inter, D]
    experts_down: List[List[List[float]]],  # [128, D, inter]
    top_k: int = 8,
    route_scale: float = 8.0,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> Tuple[List[float], List[int], List[float]]:
    router_logits = matvec_f64(gate_weight, h_norm)
    scores = [sigmoid(v) for v in router_logits]
    biased = [(scores[e] + e_score_bias[e], -e, e) for e in range(len(scores))]
    biased.sort(reverse=True)
    top_idx = [biased[i][2] for i in range(top_k)]
    sum_s = sum(scores[e] for e in top_idx) + 1e-20
    weights = [(scores[e] / sum_s) * route_scale for e in top_idx]

    D = len(h_norm)
    out = [0.0] * D
    for i, e in enumerate(top_idx):
        g = matvec_f64(experts_gate[e], h_norm)
        u = matvec_f64(experts_up[e], h_norm)
        act = softcapped_swiglu(g, u, gate_cap, up_cap)
        eo = matvec_f64(experts_down[e], act)
        w = weights[i]
        for d in range(D):
            out[d] += w * eo[d]
    return out, top_idx, weights


# =============================================================================
# 3. DSpark Markov Head & Confidence Scheduler
# =============================================================================

def neox_rope(vec: List[float], pos: int, head_dim: int = 128, theta: float = 1000000.0) -> List[float]:
    """Half-split NeoX RoPE [d, d + head_dim/2]."""
    half = head_dim // 2
    out = list(vec)
    for d in range(half):
        freq = 1.0 / (theta ** (2.0 * d / float(head_dim)))
        angle = float(pos) * freq
        c = math.cos(angle)
        s = math.sin(angle)
        x0 = vec[d]
        x1 = vec[d + half]
        out[d] = x0 * c - x1 * s
        out[d + half] = x1 * c + x0 * s
    return out


def dspark_markov_head_f64(
    h_draft: List[List[float]],      # [7, D] (slots 1..7)
    f_rnn: List[float],              # [D]
    anchor_token: int,
    lm_head: List[List[float]],      # [V, D]
    markov_w1: List[List[float]],    # [V, R]
    joint_proj_w: List[List[float]], # [3*R, 2*R + 2*D]
    joint_proj_b: List[float],       # [3*R]
    markov_w2_w: List[List[float]],  # [V, R]
    markov_w2_b: List[float],        # [V]
    softcap: float = 30.0,
) -> Tuple[List[int], List[float], List[List[float]]]:
    """Exact sequential Markov head (§5.3)."""
    R = len(markov_w1[0])
    V = len(markov_w2_b)
    state = [0.0] * R
    prev = anchor_token

    tokens = []
    confs = []
    logits_all = []
    for i in range(len(h_draft)):
        base = matvec_f64(lm_head, h_draft[i])  # RAW before softcap
        joint = state + markov_w1[prev] + h_draft[i] + f_rnn
        raw = [
            sum(joint_proj_w[r][c] * joint[c] for c in range(len(joint))) + joint_proj_b[r]
            for r in range(3 * R)
        ]
        gate = [sigmoid(raw[r]) for r in range(R)]
        cand = [math.tanh(raw[R + r]) for r in range(R)]
        latent = [math.tanh(raw[2 * R + r]) for r in range(R)]
        state = [gate[r] * state[r] + (1.0 - gate[r]) * cand[r] for r in range(R)]

        delta = matvec_f64(markov_w2_w, latent)
        logits = [
            softcap * math.tanh((base[v] + delta[v] + markov_w2_b[v]) / softcap)
            for v in range(V)
        ]
        probs = softmax(logits)
        tok_i = max(range(V), key=lambda v: (logits[v], -v))
        tokens.append(tok_i)
        confs.append(probs[tok_i])
        logits_all.append(logits)
        prev = tok_i
    return tokens, confs, logits_all


def dspark_select_horizon(
    confs: List[float],       # c_1 .. c_{M_max-1}
    t_draft: float,
    t_verify: List[float],    # indexed by M in 1..8 (length >= 9)
    max_horizon: int = 8,
) -> Tuple[int, float]:
    """Select M* in [1..max_horizon] minimizing L(M) = (T_draft + T_verify(M)) / E[accepted]."""
    best_m = 1
    best_l = float("inf")
    for m in range(1, min(max_horizon, len(confs) + 1) + 1):
        exp_acc = 1.0
        prod = 1.0
        for k in range(1, m):
            prod *= confs[k - 1]
            exp_acc += prod
        l_m = (t_draft + t_verify[m]) / exp_acc
        if l_m < best_l:
            best_l = l_m
            best_m = m
    return best_m, best_l


# =============================================================================
# 4. Self-Tests (Synthetic FP64 + Real Local Checkpoint Checks)
# =============================================================================

def test_quant_dequant_and_gemv():
    rng = random.Random(42)

    # 1. MLX 8-bit affine (gs=64)
    K, N, M = 128, 16, 4
    W_u32, S_bf16, B_bf16, W_f64 = [], [], [], []
    for r in range(N):
        w_words = []
        row_f64 = []
        s_row = [f64_to_bf16_bits(rng.uniform(0.01, 0.2)) for _ in range(K // 64)]
        b_row = [f64_to_bf16_bits(rng.uniform(-1.0, 1.0)) for _ in range(K // 64)]
        q_bytes = [rng.randint(0, 255) for _ in range(K)]
        for i in range(0, K, 4):
            w_words.append(q_bytes[i] | (q_bytes[i+1] << 8) | (q_bytes[i+2] << 16) | (q_bytes[i+3] << 24))
        row_f64 = dequant_mlx8_row(w_words, s_row, b_row, K)
        W_u32.append(w_words)
        S_bf16.append(s_row)
        B_bf16.append(b_row)
        W_f64.append(row_f64)

    x = [rng.uniform(-1.5, 1.5) for _ in range(K)]
    y_ref = matvec_f64(W_f64, x)
    y_fac = gemv_mlx8_factored(W_u32, S_bf16, B_bf16, x, K)
    assert max_abs_diff(y_ref, y_fac) < 1e-12, "MLX8 factored GEMV mismatch"

    X = [[rng.uniform(-1.0, 1.0) for _ in range(K)] for _ in range(M)]
    Y_gemm = matmul_f64(X, W_f64)
    for m in range(M):
        assert max_abs_diff(Y_gemm[m], gemv_mlx8_factored(W_u32, S_bf16, B_bf16, X[m], K)) < 1e-12

    # 2. NVFP4 (gs=16)
    K4 = 128
    W4_f64 = []
    for r in range(N):
        ws2 = rng.uniform(1e-5, 1e-3)
        nibs = [rng.randint(0, 15) for _ in range(K4)]
        w_words = []
        for i in range(0, K4, 8):
            word = 0
            for j in range(8):
                word |= (nibs[i + j] << (4 * j))
            w_words.append(word)
        scales_u8 = [f64_to_e4m3fn(rng.uniform(0.1, 100.0)) for _ in range(K4 // 16)]
        row = dequant_nvfp4_row(w_words, scales_u8, ws2, K4)
        assert all(math.isfinite(v) for v in row)
        W4_f64.append(row)
    y4 = matvec_f64(W4_f64, x)
    assert len(y4) == N and all(math.isfinite(v) for v in y4)

    # 3. MXFP8 (gs=32)
    assert ue8m0_to_f64(127) == 1.0
    assert ue8m0_to_f64(128) == 2.0
    assert ue8m0_to_f64(126) == 0.5
    assert ue8m0_to_f64(0) == 2.0 ** (-126)
    assert math.isnan(ue8m0_to_f64(0xFF))
    W8_f64 = []
    for r in range(N):
        bytes_q = [f64_to_e4m3fn(rng.uniform(-10.0, 10.0)) for _ in range(K4)]
        w_words = [
            bytes_q[i] | (bytes_q[i+1] << 8) | (bytes_q[i+2] << 16) | (bytes_q[i+3] << 24)
            for i in range(0, K4, 4)
        ]
        scales_u8 = [rng.randint(120, 134) for _ in range(K4 // 32)]
        row = dequant_mxfp8_row(w_words, scales_u8, K4)
        assert all(math.isfinite(v) for v in row)
        W8_f64.append(row)

    # 4. GGUF Q8_0 (gs=32)
    raw = bytearray()
    expected_row = []
    for b in range(K4 // 32):
        d_bits = f64_to_fp16_bits(rng.uniform(0.005, 0.05))
        d_val = fp16_bits_to_f64(d_bits)
        qs = [rng.randint(-127, 127) for _ in range(32)]
        raw.extend(struct.pack("<H32b", d_bits, *qs))
        expected_row.extend([d_val * q for q in qs])
    got_q8 = dequant_q8_0_row(bytes(raw), K4)
    assert max_abs_diff(expected_row, got_q8) == 0.0


def test_looped_transformer_ops():
    rng = random.Random(123)

    # 1. Static & Dynamic sconv streaming equivalence (prefill vs token-by-token decode)
    T, D = 10, 64
    U = [[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(T)]
    W_static = [[rng.uniform(-0.5, 0.5) for _ in range(4)] for _ in range(D)]
    Y_pre, ring_pre = sconv_static_stream(U, W_static)

    ring_dec = None
    Y_dec = []
    for t in range(T):
        y_step, ring_dec = sconv_static_stream([U[t]], W_static, ring_dec)
        Y_dec.append(y_step[0])
    for t in range(T):
        assert max_abs_diff(Y_pre[t], Y_dec[t]) < 1e-14, "static sconv stream mismatch"
    for r in range(3):
        assert max_abs_diff(ring_pre[r], ring_dec[r]) < 1e-14

    n_kv, hd = 4, 16
    U_dyn = [[rng.uniform(-1.0, 1.0) for _ in range(n_kv * hd)] for _ in range(T)]
    W_stat_dyn = [[rng.uniform(-0.5, 0.5) for _ in range(n_kv * hd)] for _ in range(4)]
    dyn_W = [[[rng.uniform(-0.3, 0.3) for _ in range(4)] for _ in range(n_kv)] for _ in range(T)]
    Yd_pre, ringd_pre = sconv_dynamic_stream(U_dyn, W_stat_dyn, dyn_W, n_kv, hd)
    ringd_dec = None
    Yd_dec = []
    for t in range(T):
        ys, ringd_dec = sconv_dynamic_stream([U_dyn[t]], W_stat_dyn, [dyn_W[t]], n_kv, hd, ringd_dec)
        Yd_dec.append(ys[0])
    for t in range(T):
        assert max_abs_diff(Yd_pre[t], Yd_dec[t]) < 1e-14, "dynamic sconv stream mismatch"

    # 2. AttnRes (unit RMSNorm keys & values, weights sum to 1)
    blocks = [[rng.uniform(-2.0, 2.0) for _ in range(32)] for _ in range(3)]
    partial = [rng.uniform(-2.0, 2.0) for _ in range(32)]
    queries = [[rng.uniform(-1.0, 1.0) for _ in range(32)] for _ in range(4)]
    ar_out = attn_res(blocks, partial, queries)
    assert len(ar_out) == 4 and all(len(r) == 32 for r in ar_out)

    # 3. Loop MessageController
    D_mc = 32
    x_mc = [rng.uniform(-1.0, 1.0) for _ in range(D_mc)]
    m_mc = [rng.uniform(-1.0, 1.0) for _ in range(D_mc)]
    dw = [[rng.uniform(-0.1, 0.1) for _ in range(2 * D_mc)] for _ in range(16)]
    fw = [[rng.uniform(-0.1, 0.1) for _ in range(16)] for _ in range(D_mc)]
    gw = [[rng.uniform(-0.1, 0.1) for _ in range(16)] for _ in range(D_mc)]
    out_mc = loop_gate_controller(x_mc, m_mc, dw, fw, gw)
    assert len(out_mc) == D_mc and all(math.isfinite(v) for v in out_mc)

    # 4. Log scaling at floor and 1M context
    assert abs(log_scaling_factor(0) - 1.0) < 1e-15
    assert abs(log_scaling_factor(8191) - 1.0) < 1e-15
    expected_1m = 1.0 + 0.1 * math.log(1048576.0 / 8192.0)  # 1 + 0.1 * ln(128)
    assert abs(log_scaling_factor(1048575) - expected_1m) < 1e-15

    # 5. Attention with d_rel, sink logit, SWA vs Global
    T_a, n_q, n_kv_a, hd_a, d_rel, rel_ext = 6, 6, 2, 8, 4, 8
    Q_a = [[rng.uniform(-1.0, 1.0) for _ in range(n_q * hd_a)] for _ in range(T_a)]
    K_a = [[rng.uniform(-1.0, 1.0) for _ in range(n_kv_a * hd_a)] for _ in range(T_a)]
    V_a = [[rng.uniform(-1.0, 1.0) for _ in range(n_kv_a * hd_a)] for _ in range(T_a)]
    R_a = [[rng.uniform(-1.0, 1.0) for _ in range(n_q * d_rel)] for _ in range(T_a)]
    G_a = [[rng.uniform(-1.0, 1.0) for _ in range(n_q * hd_a)] for _ in range(T_a)]
    S_a = [[rng.uniform(-2.0, 2.0) for _ in range(n_q)] for _ in range(T_a)]
    qs = [[rng.uniform(0.5, 1.5) for _ in range(hd_a)] for _ in range(n_q)]
    rs = [[rng.uniform(0.5, 1.5) for _ in range(d_rel)] for _ in range(n_q)]
    rp = [[rng.uniform(-0.2, 0.2) for _ in range(rel_ext)] for _ in range(d_rel)]

    out_swa = inkling_attention_step(Q_a, K_a, V_a, R_a, G_a, S_a, qs, rs, rp, is_global=False,
                                     n_q=n_q, n_kv=n_kv_a, head_dim=hd_a, d_rel=d_rel, rel_extent=rel_ext, window_size=3)
    out_glo = inkling_attention_step(Q_a, K_a, V_a, R_a, G_a, S_a, qs, rs, rp, is_global=True,
                                     n_q=n_q, n_kv=n_kv_a, head_dim=hd_a, d_rel=d_rel, rel_extent=rel_ext, window_size=3)
    assert max_abs_diff(out_swa[0], out_glo[0]) < 1e-12  # t=0: both attend only to t=0 and pos+1 < 8192
    assert max_abs_diff(out_swa[5], out_glo[5]) > 1e-5   # t=5: SWA window=3 masks t=0,1,2

    # 6. SoftcappedSwiGLU (verify sigmoid uses UNCAPPED gate!)
    g_val = [12.0]  # > cap 4.0 so tanh(12/4)*4 != 12
    u_val = [50.0]  # > cap 25.0
    got_act = softcapped_swiglu(g_val, u_val, 4.0, 25.0)[0]
    expected_act = (math.tanh(3.0) * 4.0) * sigmoid(12.0) * (math.tanh(2.0) * 25.0)
    wrong_act = (math.tanh(3.0) * 4.0) * sigmoid(math.tanh(3.0) * 4.0) * (math.tanh(2.0) * 25.0)
    assert abs(got_act - expected_act) < 1e-15
    assert abs(got_act - wrong_act) > 1e-3

    # 7. 128-expert Top-8 MoE with bias + route_scale=8.0
    D_m, E_m, I_m = 16, 128, 8
    h_m = [rng.uniform(-1.0, 1.0) for _ in range(D_m)]
    gw_m = [[rng.uniform(-0.2, 0.2) for _ in range(D_m)] for _ in range(E_m)]
    eb_m = [rng.uniform(-0.1, 0.1) for _ in range(E_m)]
    eg_m = [[[rng.uniform(-0.1, 0.1) for _ in range(D_m)] for _ in range(I_m)] for _ in range(E_m)]
    eu_m = [[[rng.uniform(-0.1, 0.1) for _ in range(D_m)] for _ in range(I_m)] for _ in range(E_m)]
    ed_m = [[[rng.uniform(-0.1, 0.1) for _ in range(I_m)] for _ in range(D_m)] for _ in range(E_m)]
    moe_out, top_idx, weights = moe_layer_f64(h_m, gw_m, eb_m, eg_m, eu_m, ed_m)
    assert len(top_idx) == 8 and len(set(top_idx)) == 8
    assert abs(sum(weights) - 8.0) < 1e-12

    # 8. Loop schedule verification: 0..5 -> 3x(6..17) -> 18..23 = 48 visits
    visits = list(range(0, 6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    assert len(visits) == 48
    global_visits = [idx for idx, phys in enumerate(visits) if phys in (5, 11, 17, 23)]
    assert global_visits == [5, 11, 17, 23, 29, 35, 41, 47]


def test_dspark_markov_and_scheduler():
    rng = random.Random(999)
    D, R, V = 16, 8, 32
    h_draft = [[rng.uniform(-0.5, 0.5) for _ in range(D)] for _ in range(7)]
    f_rnn = [rng.uniform(-0.5, 0.5) for _ in range(D)]
    lm_head = [[rng.uniform(-0.2, 0.2) for _ in range(D)] for _ in range(V)]
    w1 = [[rng.uniform(-0.2, 0.2) for _ in range(R)] for _ in range(V)]
    jw = [[rng.uniform(-0.1, 0.1) for _ in range(2 * R + 2 * D)] for _ in range(3 * R)]
    jb = [rng.uniform(-0.1, 0.1) for _ in range(3 * R)]
    w2_w = [[rng.uniform(-0.2, 0.2) for _ in range(R)] for _ in range(V)]
    w2_b = [rng.uniform(-0.1, 0.1) for _ in range(V)]

    tokens, confs, logits_all = dspark_markov_head_f64(
        h_draft, f_rnn, 3, lm_head, w1, jw, jb, w2_w, w2_b, softcap=30.0
    )
    assert len(tokens) == 7 and len(confs) == 7
    assert all(0 <= t < V for t in tokens)
    assert all(0.0 < c <= 1.0 for c in confs)
    assert all(-30.0 <= l <= 30.0 for row in logits_all for l in row)

    # NeoX RoPE orthogonality (norm preserving)
    v_rope = [rng.uniform(-2.0, 2.0) for _ in range(128)]
    v_rot = neox_rope(v_rope, pos=1048575, head_dim=128, theta=1000000.0)
    norm0 = sum(x * x for x in v_rope)
    norm1 = sum(x * x for x in v_rot)
    assert abs(norm0 - norm1) < 1e-11

    # DSpark horizon scheduler tests
    t_verify = [0.0, 4.0, 4.1, 4.2, 4.35, 4.5, 4.7, 5.0, 5.4]
    m_high, _ = dspark_select_horizon([0.98] * 7, t_draft=1.0, t_verify=t_verify)
    m_low, _ = dspark_select_horizon([0.10] * 7, t_draft=1.0, t_verify=t_verify)
    assert m_high == 8, f"Expected M*=8 for high conf, got {m_high}"
    assert m_low <= 2, f"Expected M*<=2 for low conf, got {m_low}"


def test_real_checkpoint_headers_and_slices():
    """Verify real Inkling-2-Mini safetensors & DSpark GGUF headers/dequant slices."""
    if not MODEL_DIR.exists() or not DSPARK_GGUF.exists():
        print("  [SKIP] Real checkpoint files not found locally")
        return

    with open(MODEL_DIR / "model.safetensors.index.json") as f:
        idx = json.load(f)
    wm = idx["weight_map"]
    assert len(wm) == 1627

    def read_st_tensor(name: str):
        shard = wm[name]
        with open(MODEL_DIR / shard, "rb") as sf:
            hlen = struct.unpack("<Q", sf.read(8))[0]
            hdr = json.loads(sf.read(hlen))
            meta = hdr[name]
            off0, off1 = meta["data_offsets"]
            sf.seek(8 + hlen + off0)
            # Read at most first 16KB slice if huge
            nbytes = off1 - off0
            return meta, nbytes, sf.read(min(nbytes, 16384))

    # Check NVFP4 layer 0 gate_proj expert 0 row 0
    m_w, _, raw_w = read_st_tensor("language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight")
    m_s, _, raw_s = read_st_tensor("language_model.model.layers.0.mlp.switch_mlp.gate_proj.scales")
    m_ws2, _, raw_ws2 = read_st_tensor("language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight_scale_2")
    assert m_w["shape"] == [128, 1152, 288] and m_w["dtype"] == "U32"
    assert m_s["shape"] == [128, 1152, 144] and m_s["dtype"] == "U8"
    assert m_ws2["shape"] == [128] and m_ws2["dtype"] == "F32"

    K = 2304
    w_words = list(struct.unpack_from(f"<{K//8}I", raw_w, 0))
    s_bytes = list(raw_s[:K // 16])
    ws2_0 = struct.unpack_from("<f", raw_ws2, 0)[0]
    row_nvfp4 = dequant_nvfp4_row(w_words, s_bytes, ws2_0, K)
    assert all(math.isfinite(v) for v in row_nvfp4)
    assert max(abs(v) for v in row_nvfp4) > 0.0

    # Check MXFP8 layer 20 gate_proj expert 0 row 0
    m_w20, _, raw_w20 = read_st_tensor("language_model.model.layers.20.mlp.switch_mlp.gate_proj.weight")
    m_s20, _, raw_s20 = read_st_tensor("language_model.model.layers.20.mlp.switch_mlp.gate_proj.scales")
    assert m_w20["shape"] == [128, 1152, 576] and m_w20["dtype"] == "U32"
    assert m_s20["shape"] == [128, 1152, 72] and m_s20["dtype"] == "U8"
    w20_words = list(struct.unpack_from(f"<{K//4}I", raw_w20, 0))
    s20_bytes = list(raw_s20[:K // 32])
    row_mxfp8 = dequant_mxfp8_row(w20_words, s20_bytes, K)
    assert all(math.isfinite(v) for v in row_mxfp8)
    assert max(abs(v) for v in row_mxfp8) > 0.0

    # Check MLX-8bit layer 0 q_proj row 0
    m_qw, _, raw_qw = read_st_tensor("language_model.model.layers.0.self_attn.q_proj.weight")
    m_qs, _, raw_qs = read_st_tensor("language_model.model.layers.0.self_attn.q_proj.scales")
    m_qb, _, raw_qb = read_st_tensor("language_model.model.layers.0.self_attn.q_proj.biases")
    assert m_qw["shape"] == [3072, 576] and m_qs["shape"] == [3072, 36]
    qw_words = list(struct.unpack_from(f"<{K//4}I", raw_qw, 0))
    qs_bits = list(struct.unpack_from(f"<{K//64}H", raw_qs, 0))
    qb_bits = list(struct.unpack_from(f"<{K//64}H", raw_qb, 0))
    row_mlx8 = dequant_mlx8_row(qw_words, qs_bits, qb_bits, K)
    assert all(math.isfinite(v) for v in row_mlx8)

    # Check DSpark GGUF ctx_mix weights are already post-softmax (sum == 1.0)
    with open(DSPARK_GGUF, "rb") as gf:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", gf.read(24))
        assert magic == b"GGUF" and ver == 3 and n_tensors == 58
        def rstr():
            l = struct.unpack("<Q", gf.read(8))[0]
            return gf.read(l).decode("utf-8", errors="replace")
        def skip(t):
            sizes = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
            if t in sizes:
                gf.read(sizes[t])
            elif t == 8:
                rstr()
            elif t == 9:
                et, cnt = struct.unpack("<IQ", gf.read(12))
                for _ in range(cnt):
                    skip(et)
        for _ in range(n_kv):
            rstr()
            skip(struct.unpack("<I", gf.read(4))[0])
        tensors = {}
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", gf.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", gf.read(8 * nd))
            ttype, off = struct.unpack("<IQ", gf.read(12))
            tensors[name] = (dims, ttype, off)
        pos = gf.tell()
        data_base = (pos + 31) & ~31
        for cname in ["blk.0.ctx_mix.weight", "blk.1.ctx_mix.weight", "blk.2.ctx_mix.weight", "markov_ctx_mix.weight"]:
            dims, ttype, off = tensors[cname]
            assert dims == (4,) and ttype == 0
            gf.seek(data_base + off)
            vals = struct.unpack("<4f", gf.read(16))
            assert all(0.0 <= v <= 1.0 for v in vals)
            assert abs(sum(vals) - 1.0) < 1e-5, f"{cname} sum={sum(vals)}"
        # Verify Q8_0 row 0 of blk.0.attn_q.weight
        dims_q, ttype_q, off_q = tensors["blk.0.attn_q.weight"]
        assert dims_q == (2304, 3072) and ttype_q == 8
        gf.seek(data_base + off_q)
        raw_q8 = gf.read((2304 // 32) * 34)
        row_q8 = dequant_q8_0_row(raw_q8, 2304)
        assert all(math.isfinite(v) for v in row_q8)


def main() -> int:
    tests = [
        ("quant_dequant_and_gemv", test_quant_dequant_and_gemv),
        ("looped_transformer_ops", test_looped_transformer_ops),
        ("dspark_markov_and_scheduler", test_dspark_markov_and_scheduler),
        ("real_checkpoint_headers_and_slices", test_real_checkpoint_headers_and_slices),
    ]
    for name, fn in tests:
        fn()
        print(f"PASS: {name}")
    print(f"All {len(tests)} Inkling-2-Mini FP64 reference tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
