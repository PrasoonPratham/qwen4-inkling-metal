#include "common.metal"

// =============================================================================
// MTP Input Stream Combination:
//   X_mtp[m, c, d] = e_proj[m, d] + h_proj[m, c, d]
//   where e_proj = RMSNorm_{1+w}(embed(y)) @ fc_embedding^T  ([M, 2048])
//         h_proj = RMSNorm_{1+w, G=8192}(H) @ fc_hidden^T    ([M, 4, 2048])
// Grid: (hidden_dim / 4, hc_count, M), 1 thread per bfloat4
// =============================================================================

kernel void mtp_add_embed_to_streams_bf16(
    device const bfloat* e_proj [[buffer(0)]], // [M, hidden_dim]
    device const bfloat* h_proj [[buffer(1)]], // [M, hc_count, hidden_dim]
    device bfloat* x_mtp [[buffer(2)]],        // [M, hc_count, hidden_dim]
    constant MtpCombineParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]      // (d4, c, m)
) {
    const uint d = gid.x * 4;
    const uint c = gid.y;
    const uint m = gid.z;
    if (m >= p.M || c >= p.hc_count || d >= p.hidden_dim) return;

    const uint64_t e_base = (uint64_t)m * p.hidden_dim;
    const uint64_t h_base = ((uint64_t)m * p.hc_count + c) * p.hidden_dim;

    if (d + 3 < p.hidden_dim &&
        (((ulong)(e_proj + e_base + d) & 7ULL) == 0ULL) &&
        (((ulong)(h_proj + h_base + d) & 7ULL) == 0ULL) &&
        (((ulong)(x_mtp  + h_base + d) & 7ULL) == 0ULL)) {
        float4 ev = float4(*(device const bfloat4*)(e_proj + e_base + d));
        float4 hv = float4(*(device const bfloat4*)(h_proj + h_base + d));
        *(device bfloat4*)(x_mtp + h_base + d) = bfloat4(ev + hv);
    } else {
        for (uint i = d; i < p.hidden_dim && i < d + 4; ++i) {
            x_mtp[h_base + i] = bfloat(float(e_proj[e_base + i]) + float(h_proj[h_base + i]));
        }
    }
}
