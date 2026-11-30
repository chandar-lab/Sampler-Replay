// INT4 cache write/decode for int4_kv.py. QPK <= 8 query heads per KV head; HKV is the KV head count.
// Each (sequence, KV head) program splits 16-token blocks among warps, then merges online-softmax states.
// Lane = 4*g + t. QK uses code bytes as bf16-pair lookup indices; PV recombines adjacent tokens' nibbles.
// Fragment mappings are documented at load_block and block_step. Operands bypass shared memory; no loop barrier.

typedef unsigned int u32;
typedef unsigned long long u64;
struct alignas(16) U4 { u32 x, y, z, w; };

#define D 128
#define BS 16         // tokens per block
// -DSLOT: bytes from a token's slot to the next token's, of one head; -DV_OFF: where the V half starts in a slot (K
// codes 64 + word, then V the same); -DK_ALIGN: 16 if every slot starts on a 16-byte boundary, else 8.
#define WORD_OFF (V_OFF - 4)  // FP16 scale (low half) and FP16 offset (high half): a half's last 4 bytes
#define LOG2E 1.4426950408889634f
#define RSQRT_D 0.08838834764831845f  // 1 / sqrt(128)
#define FULL 0xffffffffu
#define FI __device__ __attribute__((always_inline)) inline

static FI u32 f2u(float f) { union { float f; u32 u; } x; x.f = f; return x.u; }
static FI float u2f(u32 u) { union { float f; u32 u; } x; x.u = u; return x.f; }
#define NEG_INF u2f(0xff800000u)

static FI void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%10,%11,%12,%13};\n"
                 : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
static FI float ex2(float x) {
    float y;
    asm volatile("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
static FI float div_full(float a, float b) {
    float y;
    asm volatile("div.full.f32 %0, %1, %2;\n" : "=f"(y) : "f"(a), "f"(b));
    return y;
}
static FI u32 to_f16(float x) {  // round to nearest even
    u32 y;
    asm volatile("cvt.rn.f16.f32 %0, %1;\n" : "=r"(y) : "f"(x));
    return y & 0xffff;
}
static FI float f16(u32 bits) {
    float y;
    asm volatile("cvt.f32.f16 %0, %1;\n" : "=f"(y) : "r"(bits));
    return y;
}
static FI u32 bf16x2(float hi, float lo) {  // round to nearest even, hi in the upper half
    u32 y;
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(y) : "f"(hi), "f"(lo));
    return y;
}
static FI float bf16_lo(u32 pair) { return u2f(pair << 16); }
static FI float bf16_hi(u32 pair) { return u2f(pair & 0xffff0000u); }
// Table entry of byte i (0..3) of w, from this lane's interleaved copy of the 256 entries: its own shared-memory bank.
#define LUT(w, i) (*(const u32*)((const char*)lut + ((((i) == 0 ? (w) << 7 : (w) >> (8 * (i) - 7)) & 0x7f80) | lane4)))

// What thread (g, t) reads of a block (16 slots of one head): K code bytes [16 t, 16 t + 16) of tokens g and 8 + g,
// the K words of its tokens 2t, 2t+1, 2t+8, 2t+9 and their V code bytes [8 g, 8 g + 8), the V word of token lane & 15.
// V_LATE loads V in the current block: 128 vs 153 registers, four vs three resident 4-warp programs on Hopper.
struct Block {
#ifdef V_LATE
    const unsigned char* base;
    u32 k[8], kword[4], vword;
#else
    u32 k[8], kword[4], vword, v[2][4];
#endif
};
static FI Block load_block(const unsigned char* base, int g, int t, int lane) {
    Block r;
#ifdef V_LATE
    r.base = base;
#endif
    const u32* ka = (const u32*)(base + g * SLOT + 16 * t);
    const u32* kb = (const u32*)(base + (8 + g) * SLOT + 16 * t);
#if K_ALIGN == 16
    const U4 a = *(const U4*)ka, b = *(const U4*)kb;
    r.k[0] = a.x, r.k[1] = a.y, r.k[2] = a.z, r.k[3] = a.w, r.k[4] = b.x, r.k[5] = b.y, r.k[6] = b.z, r.k[7] = b.w;
#else  // 8-byte aligned
    for (int i = 0; i < 2; ++i) {
        const u64 a = ((const u64*)ka)[i], b = ((const u64*)kb)[i];
        r.k[2 * i] = (u32)a, r.k[2 * i + 1] = (u32)(a >> 32);
        r.k[4 + 2 * i] = (u32)b, r.k[4 + 2 * i + 1] = (u32)(b >> 32);
    }
#endif
    r.vword = *(const u32*)(base + (lane & 15) * SLOT + V_OFF + WORD_OFF);
    for (int i = 0; i < 4; ++i) {
        const unsigned char* slot = base + (2 * t + (i & 1) + 8 * (i >> 1)) * SLOT;
        r.kword[i] = *(const u32*)(slot + WORD_OFF);
#ifndef V_LATE
        r.v[0][i] = *(const u32*)(slot + V_OFF + 8 * g);
        r.v[1][i] = *(const u32*)(slot + V_OFF + 8 * g + 4);
#endif
    }
    return r;
}

// Online-softmax max/sum/V-offset per query g; PV accumulators hold queries 2t,2t+1 and dims 16g+4m+o (+2 at row g+8).
struct State {
    float M, Lw, poff, acc[2][4][4];
};

// One 16-token block, of which the first nvalid belong to the sequence.
static FI void block_step(const Block& cur, int nvalid, const u32* lut, int lane, const u32* qb0, const u32* qb1,
                          float qsum, float scale, State& st) {
    const int g = lane >> 2, t = lane & 3, lane4 = 4 * lane;
    const bool live = g < QPK;
    const int tau[4] = {2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9};  // this thread's tokens in the block
#ifdef V_LATE
    u32 v[2][4];
    for (int i = 0; i < 4; ++i) {
        v[0][i] = *(const u32*)(cur.base + tau[i] * SLOT + V_OFF + 8 * g);
        v[1][i] = *(const u32*)(cur.base + tau[i] * SLOT + V_OFF + 8 * g + 4);
    }
#else
    const u32 (*v)[4] = cur.v;
#endif

    // QK as K[16 tokens, 16 dims] x Q^T[16 dims, 8 queries]: slice s takes the chunk's bytes 2 s and 2 s + 1 of
    // token g (rows g) and of token 8 + g (rows g + 8). c = (token g | g + 8) x (query 2t | 2t + 1).
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < 4; ++j) {
        const u32 ka = cur.k[j], kb = cur.k[4 + j];
        mma(c, LUT(ka, 0), LUT(kb, 0), LUT(ka, 1), LUT(kb, 1), qb0[2 * j], qb1[2 * j]);
        mma(c, LUT(ka, 2), LUT(kb, 2), LUT(ka, 3), LUT(kb, 3), qb0[2 * j + 1], qb1[2 * j + 1]);
    }
    // Transposed for PV: query g x this thread's tokens. Token 2t (+8) sits in lane 8 t + g / 2, 2t + 1 (+8) four
    // lanes on, as element g & 1 (+2).
    const int la = 8 * t + (g >> 1), lb = la + 4;
    const float a0 = __shfl_sync(FULL, c[0], la), a1 = __shfl_sync(FULL, c[1], la);
    const float a2 = __shfl_sync(FULL, c[2], la), a3 = __shfl_sync(FULL, c[3], la);
    const float b0 = __shfl_sync(FULL, c[0], lb), b1 = __shfl_sync(FULL, c[1], lb);
    const float b2 = __shfl_sync(FULL, c[2], lb), b3 = __shfl_sync(FULL, c[3], lb);
    float S[4] = {g & 1 ? a1 : a0, g & 1 ? b1 : b0, g & 1 ? a3 : a2, g & 1 ? b3 : b2};

    // scores, online softmax. Lane u & 15 decodes token u's V word once; the others fetch what they need.
    const bool tail = nvalid < BS;  // the sequence's last block: slots past its end are unwritten
    u32 vword = cur.vword;
    if (tail && (lane & 15) >= nvalid) vword = 0;
    const float vs_own = f16(vword & 0xffff);
    const float ratio_own = vs_own > 0.f ? div_full(f16(vword >> 16), vs_own) : 0.f;
    float vs[4], ratio[4];
    for (int i = 0; i < 4; ++i) {
        u32 kword = cur.kword[i];
        if (tail && tau[i] >= nvalid) kword = 0;
        S[i] = (S[i] * f16(kword & 0xffff) + qsum * f16(kword >> 16)) * scale;
        if (tail && tau[i] >= nvalid) S[i] = NEG_INF;
        vs[i] = __shfl_sync(FULL, vs_own, tau[i]);
        ratio[i] = __shfl_sync(FULL, ratio_own, tau[i]);
    }
    float m = fmaxf(fmaxf(S[0], S[1]), fmaxf(S[2], S[3]));
    m = fmaxf(m, __shfl_xor_sync(FULL, m, 1));
    m = fmaxf(m, __shfl_xor_sync(FULL, m, 2));
    m = fmaxf(m, st.M);
    float P[4], l = 0.f;
    for (int i = 0; i < 4; ++i) {
        P[i] = ex2((S[i] - m) * LOG2E);
        l += P[i];
    }
    l += __shfl_xor_sync(FULL, l, 1);
    l += __shfl_xor_sync(FULL, l, 2);
    const float alpha = ex2((st.M - m) * LOG2E);
    st.Lw = st.Lw * alpha + l;
    st.M = m;

    // P * v_scale rounded to bf16 once: the PV operand (tokens 2t, 2t+1 | 2t+8, 2t+9 of query g) and the offset term
    u32 pb0 = bf16x2(P[1] * vs[1], P[0] * vs[0]), pb1 = bf16x2(P[3] * vs[3], P[2] * vs[2]);
    if (!live) pb0 = pb1 = 0;
    float po = bf16_lo(pb0) * ratio[0] + bf16_hi(pb0) * ratio[1] + bf16_lo(pb1) * ratio[2] + bf16_hi(pb1) * ratio[3];
    po += __shfl_xor_sync(FULL, po, 1);
    po += __shfl_xor_sync(FULL, po, 2);
    st.poff = st.poff * alpha + po;

    if (__any_sync(FULL, live && alpha != 1.f)) {  // the running max moved: rescale the accumulators
        const float al0 = __shfl_sync(FULL, alpha, 8 * t), al1 = __shfl_sync(FULL, alpha, 8 * t + 4);
        for (int i = 0; i < 8; ++i) {
            float* x = &st.acc[0][0][0] + 4 * i;
            x[0] *= al0;
            x[1] *= al1;
            x[2] *= al0;
            x[3] *= al1;
        }
    }

    // PV as V^T[16 dims, 16 tokens] x P^T[16 tokens, 8 queries]: (even | odd) dims of a token pair share a table index
    const u32 M4 = 0x0f0f0f0fu;
    for (int h = 0; h < 2; ++h) {  // bytes 4 h .. 4 h + 3 of the 8: byte 2 m is row g, byte 2 m + 1 row g + 8, of MMA m
        const u32 va0 = v[h][0], va1 = v[h][1], vb0 = v[h][2], vb1 = v[h][3];
        const u32 xa[2] = {(va0 & M4) | ((va1 & M4) << 4), ((va0 >> 4) & M4) | (va1 & ~M4)};
        const u32 xb[2] = {(vb0 & M4) | ((vb1 & M4) << 4), ((vb0 >> 4) & M4) | (vb1 & ~M4)};
        for (int o = 0; o < 2; ++o) {
            mma(st.acc[o][2 * h], LUT(xa[o], 0), LUT(xa[o], 1), LUT(xb[o], 0), LUT(xb[o], 1), pb0, pb1);
            mma(st.acc[o][2 * h + 1], LUT(xa[o], 2), LUT(xa[o], 3), LUT(xb[o], 2), LUT(xb[o], 3), pb0, pb1);
        }
    }
}

extern "C" __global__ void int4_kv_decode(
    u64 q_addr, u64 out_addr, u64 kv_addr, u64 bt_addr, u64 seq_lens_addr, u64 cu_q_addr,
    long long q_stride, long long out_stride,  // bytes per token
    long long bt_stride,                       // block table entries per sequence
    long long stride_blk, long long stride_head, float scale) {
    __shared__ u32 lut[256 * 32];
    extern __shared__ float s_dyn[];  // per warp: QPK x D accumulators; then per warp: QPK x 3 softmax statistics
    const int nw = blockDim.x >> 5;   // warps = split-KV segments of this program, the launch's choice
    float* s_acc = s_dyn;
    float* s_stat = s_dyn + nw * QPK * D;

    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int seq = blockIdx.x / HKV, head = blockIdx.x % HKV;
    const int* cu_q = (const int*)cu_q_addr;
    const int q_tok = cu_q[seq];
    if (cu_q[seq + 1] - q_tok != 1) return;  // a padded sequence, or a prefill (BF16 attention, int4_kv.py)
    const int L = ((const int*)seq_lens_addr)[seq];

    for (int i = threadIdx.x; i < 256 * 32; i += blockDim.x) {  // codes 0..15 are exact in bf16: the top half of
        const int v = i / 32;                                    // their fp32
        lut[i] = (f2u((float)(v & 15)) >> 16) | (f2u((float)(v >> 4)) & 0xffff0000u);
    }
    __syncthreads();

    // The query row g, rotated here (x H / sqrt(128), the butterflies in fp32, then one rounding to bf16), as B
    // fragments: thread (g, t) holds dims [32 t, 32 t + 32); slice s takes dim pairs 16 t + 2 s (b0) and
    // 16 t + 2 s + 1 (b1).
    const bool live = g < QPK;  // columns g >= QPK of the 8 are zero
    const u32* qp = (const u32*)(q_addr + q_tok * q_stride + (head * QPK + (live ? g : 0)) * (2 * D) + 64 * t);
    float x[32];
    for (int i = 0; i < 16; ++i) {
        const u32 pair = live ? qp[i] : 0;
        x[2 * i] = bf16_lo(pair);
        x[2 * i + 1] = bf16_hi(pair);
    }
    for (int h = 1; h < 32; h *= 2)
        for (int i = 0; i < 32; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
    for (int bit = 0; bit < 2; ++bit)  // strides 32 and 64: the partner is lane t ^ 1, t ^ 2
        for (int j = 0; j < 32; ++j) {
            const float o = __shfl_xor_sync(FULL, x[j], 1 << bit);
            x[j] = (t >> bit) & 1 ? o - x[j] : x[j] + o;
        }
    u32 qb0[8], qb1[8];
    float qsum = 0.f;
    for (int s = 0; s < 8; ++s) {
        qb0[s] = bf16x2(x[4 * s + 1] * RSQRT_D, x[4 * s] * RSQRT_D);
        qb1[s] = bf16x2(x[4 * s + 3] * RSQRT_D, x[4 * s + 2] * RSQRT_D);
        qsum += bf16_lo(qb0[s]) + bf16_hi(qb0[s]) + bf16_lo(qb1[s]) + bf16_hi(qb1[s]);
    }
    qsum += __shfl_xor_sync(FULL, qsum, 1);
    qsum += __shfl_xor_sync(FULL, qsum, 2);

    // Alternate staging sets to overlap the next block's loads with the current block's computation.
    const int nb = (L + BS - 1) / BS, per = (nb + nw - 1) / nw;
    const int b_end = min((w + 1) * per, nb);
    const int* bt = (const int*)bt_addr + seq * bt_stride;
    const unsigned char* kv = (const unsigned char*)kv_addr + head * stride_head;
    State st;
    st.M = NEG_INF, st.Lw = 0.f, st.poff = 0.f;
    for (int i = 0; i < 32; ++i) (&st.acc[0][0][0])[i] = 0.f;
    int b = w * per;
    if (b < b_end) {
        Block even = load_block(kv + (long long)bt[b] * stride_blk, g, t, lane), odd;
        for (; b + 1 < b_end; b += 2) {
            odd = load_block(kv + (long long)bt[b + 1] * stride_blk, g, t, lane);
            block_step(even, BS, lut, lane, qb0, qb1, qsum, scale, st);
            even = load_block(kv + (long long)bt[min(b + 2, b_end - 1)] * stride_blk, g, t, lane);
            block_step(odd, min(BS, L - (b + 1) * BS), lut, lane, qb0, qb1, qsum, scale, st);
        }
        if (b < b_end) block_step(even, min(BS, L - b * BS), lut, lane, qb0, qb1, qsum, scale, st);
    }

    // Merge the warps' segments.
    if (live && t == 0) {
        s_stat[(w * QPK + g) * 3] = st.M;
        s_stat[(w * QPK + g) * 3 + 1] = st.Lw;
        s_stat[(w * QPK + g) * 3 + 2] = st.poff;
    }
    for (int o = 0; o < 2; ++o)
        for (int m = 0; m < 4; ++m)
            for (int c = 0; c < 4; ++c) {
                const int q = 2 * t + (c & 1), d = 16 * g + 4 * m + o + (c & 2);
                if (q < QPK) s_acc[(w * QPK + q) * D + d] = st.acc[o][m][c];
            }
    __syncthreads();
    for (int i = threadIdx.x; i < QPK * (D / 2); i += blockDim.x) {
        const int q = i / (D / 2), d = 2 * (i % (D / 2));
        float mx = NEG_INF;
        for (int v = 0; v < nw; ++v) mx = fmaxf(mx, s_stat[(v * QPK + q) * 3]);
        float den = 0.f, n0 = 0.f, n1 = 0.f;
        for (int v = 0; v < nw; ++v) {
            const float* stat = s_stat + (v * QPK + q) * 3;
            const float* a = s_acc + (v * QPK + q) * D + d;
            const float e = ex2((stat[0] - mx) * LOG2E);
            den += stat[1] * e;
            n0 += (a[0] + stat[2]) * e;
            n1 += (a[1] + stat[2]) * e;
        }
        *(u32*)(out_addr + q_tok * out_stride + (head * QPK + q) * (2 * D) + 2 * d) =
            bf16x2(div_full(n1, den), div_full(n0, den));
    }
}

// One 128-element vector (4 dims per lane) as affine INT4: s = max((max - min) / 15, 2^-24) and m = min rounded to
// FP16 first, c = clamp(floor((x - m) / s + 1/2), 0, 15); 64 code bytes (even dim in the low nibble), then the word.
static FI void quantize(const float* x, unsigned char* dst, int lane) {
    float lo = fminf(fminf(x[0], x[1]), fminf(x[2], x[3])), hi = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
    for (int bit = 0; bit < 5; ++bit) {
        lo = fminf(lo, __shfl_xor_sync(FULL, lo, 1 << bit));
        hi = fmaxf(hi, __shfl_xor_sync(FULL, hi, 1 << bit));
    }
    const u32 scale = to_f16(fmaxf(div_full(hi - lo, 15.f), 5.9604645e-08f)), offset = to_f16(lo);
    const float s = f16(scale), m = f16(offset);
    u32 c[4];
    for (int j = 0; j < 4; ++j) c[j] = (u32)fminf(fmaxf(floorf(div_full(x[j] - m, s) + 0.5f), 0.f), 15.f);
    *(unsigned short*)(dst + 2 * lane) = (unsigned short)(c[0] | c[1] << 4 | c[2] << 8 | c[3] << 12);
    if (lane == 0) *(u32*)(dst + WORD_OFF) = scale | offset << 16;
}

// The cache write: one warp per (token, KV head). K after RoPE is rotated here (x H / sqrt(128) in fp32), V is not.
extern "C" __global__ void int4_kv_write(
    u64 k_addr, u64 v_addr, u64 kv_addr, u64 slot_addr, long long k_stride, long long v_stride,  // bytes per token
    long long stride_blk, long long stride_head) {
    const int lane = threadIdx.x, tok = blockIdx.x / HKV, head = blockIdx.x % HKV;
    const long long slot = ((const long long*)slot_addr)[tok];
    if (slot < 0) return;  // padding tokens
    unsigned char* dst = (unsigned char*)kv_addr + (slot / BS) * stride_blk + head * stride_head + (slot % BS) * SLOT;
    const u32* kp = (const u32*)(k_addr + tok * k_stride + head * (2 * D) + 8 * lane);
    const u32* vp = (const u32*)(v_addr + tok * v_stride + head * (2 * D) + 8 * lane);
    float x[4] = {bf16_lo(kp[0]), bf16_hi(kp[0]), bf16_lo(kp[1]), bf16_hi(kp[1])};
    const float v[4] = {bf16_lo(vp[0]), bf16_hi(vp[0]), bf16_lo(vp[1]), bf16_hi(vp[1])};
    for (int h = 1; h < 4; h *= 2)
        for (int i = 0; i < 4; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
    for (int bit = 0; bit < 5; ++bit)  // strides 4 .. 64: the partner is lane ^ (1 << bit)
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(FULL, x[j], 1 << bit);
            x[j] = (lane >> bit) & 1 ? o - x[j] : x[j] + o;
        }
    for (int j = 0; j < 4; ++j) x[j] *= RSQRT_D;
    quantize(x, dst, lane);
    quantize(v, dst + V_OFF, lane);
}
