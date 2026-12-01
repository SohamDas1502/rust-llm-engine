//! The hand-written numeric kernels: matmul, RMSNorm, RoPE, SiLU, softmax.
//!
//! Conventions used everywhere in this crate:
//! - Activations are f32, row-major, one row per token: `x[token * dim + i]`.
//! - Weights are bf16 in PyTorch `nn.Linear` layout, shape (out_features,
//!   in_features), so `y = x · Wᵀ` (From Tin to Tokens, ch. 21).
//! - Every reduction accumulates in f32 (ch. 21: "Accumulate in FP32 regardless").

use crate::weights::Bf16Tensor;
use rayon::prelude::*;

/// bf16 is the top 16 bits of an f32 (same sign and 8-bit exponent, mantissa
/// cut from 23 to 7 bits). Widening is therefore exact: shift into place.
#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Dot product of two equal-length f32 slices.
///
/// Floating-point addition is not associative, so the compiler will not
/// vectorise a plain `sum += a*b` loop by itself. Keeping 8 independent
/// partial sums gives it permission to use SIMD (NEON on the M1) lanes.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let chunks_a = a.chunks_exact(8);
    let chunks_b = b.chunks_exact(8);
    let (rem_a, rem_b) = (chunks_a.remainder(), chunks_b.remainder());
    for (ca, cb) in chunks_a.zip(chunks_b) {
        for i in 0..8 {
            acc[i] += ca[i] * cb[i];
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for (x, y) in rem_a.iter().zip(rem_b) {
        sum += x * y;
    }
    sum
}

/// `out = x · Wᵀ` for `n` token rows.
///
/// - `x`:   [n, k] f32
/// - `w`:   [m, k] bf16 (m output features, k input features)
/// - `out`: [n, m] f32
///
/// Parallelised over output features with rayon: each task widens one weight
/// row to f32 once, then reuses it for all `n` tokens. During decode n == 1 and
/// this is a matrix-vector product that is limited by memory bandwidth (every
/// weight byte is read once per token); during prefill n > 1 and the converted
/// row is reused n times, so it becomes compute-bound (ch. 1).
pub fn matmul(out: &mut [f32], x: &[f32], w: &Bf16Tensor, n: usize) {
    let (m, k) = (w.rows, w.cols);
    assert_eq!(x.len(), n * k, "matmul: x has wrong length");
    assert_eq!(out.len(), n * m, "matmul: out has wrong length");

    if n == 1 {
        // Matrix-vector: each output element is one weight row · x.
        out.par_iter_mut().enumerate().for_each_init(
            || vec![0.0f32; k],
            |row_f32, (j, o)| {
                widen_row(row_f32, w.row(j));
                *o = dot(x, row_f32);
            },
        );
        return;
    }

    // Matrix-matrix: compute the transposed result [m, n] so that each task
    // owns one contiguous chunk (all tokens for one output feature), then
    // transpose back into [n, m].
    let mut out_t = vec![0.0f32; m * n];
    out_t.par_chunks_mut(n).enumerate().for_each_init(
        || vec![0.0f32; k],
        |row_f32, (j, col)| {
            widen_row(row_f32, w.row(j));
            for (t, o) in col.iter_mut().enumerate() {
                *o = dot(&x[t * k..(t + 1) * k], row_f32);
            }
        },
    );
    for j in 0..m {
        for t in 0..n {
            out[t * m + j] = out_t[j * n + t];
        }
    }
}

fn widen_row(dst: &mut [f32], src: &[u16]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = bf16_to_f32(s);
    }
}

/// RMSNorm over each `dim`-sized row of `x`, in place:
///     y = x / sqrt(mean(x²) + eps) * weight
/// eps goes *inside* the square root, as the model was trained (ch. 22).
pub fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
    let dim = weight.len();
    assert_eq!(x.len() % dim, 0);
    for row in x.chunks_exact_mut(dim) {
        let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        for (v, w) in row.iter_mut().zip(weight) {
            *v = *v * inv_rms * w;
        }
    }
}

/// Precomputed cos/sin for every (position, frequency) pair.
pub struct RopeTable {
    half: usize,
    cos: Vec<f32>, // [max_pos, half]
    sin: Vec<f32>, // [max_pos, half]
}

impl RopeTable {
    /// θ_i(p) = p · base^(-2i/d), for i in 0..d/2.
    /// Angles are computed in f64 and then rounded to f32, because f32 cannot
    /// hold large positions × small frequencies precisely (ch. 22, "Precision").
    pub fn new(head_dim: usize, max_pos: usize, base: f64) -> Self {
        let half = head_dim / 2;
        let mut cos = vec![0.0f32; max_pos * half];
        let mut sin = vec![0.0f32; max_pos * half];
        for p in 0..max_pos {
            for i in 0..half {
                let inv_freq = base.powf(-((2 * i) as f64) / head_dim as f64);
                let angle = p as f64 * inv_freq;
                cos[p * half + i] = angle.cos() as f32;
                sin[p * half + i] = angle.sin() as f32;
            }
        }
        Self { half, cos, sin }
    }

    pub fn max_positions(&self) -> usize {
        self.cos.len() / self.half
    }

    /// Rotate one head vector in place for position `pos`.
    ///
    /// Maincoder pairs *adjacent* elements (2i, 2i+1). Its reference code views
    /// each pair as a complex number and multiplies by e^{iθ}, which expands to:
    ///     x'[2i]   = x[2i]·cos θ − x[2i+1]·sin θ
    ///     x'[2i+1] = x[2i]·sin θ + x[2i+1]·cos θ
    /// (The other common convention pairs i with i + d/2, "rotate_half", as in
    /// HF's Llama. Using the wrong one gives fluent nonsense, ch. 22.)
    pub fn apply(&self, head: &mut [f32], pos: usize) {
        debug_assert_eq!(head.len(), 2 * self.half);
        let cos = &self.cos[pos * self.half..(pos + 1) * self.half];
        let sin = &self.sin[pos * self.half..(pos + 1) * self.half];
        for i in 0..self.half {
            let (a, b) = (head[2 * i], head[2 * i + 1]);
            head[2 * i] = a * cos[i] - b * sin[i];
            head[2 * i + 1] = a * sin[i] + b * cos[i];
        }
    }
}

/// SiLU (a.k.a. swish): x · sigmoid(x).
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Numerically stable softmax in place: subtract the max before exp so the
/// largest exponent is e^0 = 1 and nothing overflows.
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_bf16(x: f32) -> u16 {
        // Truncation is fine for building exact test values below.
        (x.to_bits() >> 16) as u16
    }

    #[test]
    fn bf16_widening_is_exact_for_representable_values() {
        for v in [0.0f32, 1.0, -2.5, 0.15625, 65536.0, -1.0e-3] {
            let b = to_bf16(v);
            let back = bf16_to_f32(b);
            // Values with <=7 mantissa bits round-trip exactly.
            assert_eq!(to_bf16(back), b);
        }
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xC020), -2.5);
    }

    #[test]
    fn dot_matches_naive_including_remainder() {
        let a: Vec<f32> = (0..13).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..13).map(|i| 1.0 - i as f32 * 0.25).collect();
        let naive: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot(&a, &b) - naive).abs() < 1e-4);
    }

    #[test]
    fn matmul_matches_naive_for_vector_and_matrix() {
        // W is 3x4, x is 2 tokens of 4 features.
        let w_f32 = [1.0f32, 2.0, 0.5, -1.0, 0.0, 1.0, 1.0, 1.0, -2.0, 0.25, 4.0, 0.0];
        let w_bits: Vec<u16> = w_f32.iter().map(|&v| to_bf16(v)).collect();
        let w = Bf16Tensor { data: &w_bits, rows: 3, cols: 4 };
        let x = [1.0f32, 2.0, 3.0, 4.0, -1.0, 0.0, 0.5, 2.0];

        let mut expected = [0.0f32; 6];
        for t in 0..2 {
            for j in 0..3 {
                expected[t * 3 + j] = (0..4).map(|i| x[t * 4 + i] * w_f32[j * 4 + i]).sum();
            }
        }
        let mut out = [0.0f32; 6];
        matmul(&mut out, &x, &w, 2);
        assert_eq!(out, expected);

        let mut out1 = [0.0f32; 3];
        matmul(&mut out1, &x[..4], &w, 1);
        assert_eq!(out1, expected[..3]);
    }

    #[test]
    fn rms_norm_gives_unit_rms_with_unit_weight() {
        let mut x = vec![3.0f32, -4.0, 0.0, 5.0];
        rms_norm(&mut x, &[1.0; 4], 0.0);
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rope_is_identity_at_position_zero_and_preserves_length() {
        let rope = RopeTable::new(8, 16, 10_000.0);
        let orig = vec![0.3f32, -1.2, 0.7, 2.0, -0.1, 0.4, 1.1, -0.9];
        let mut h = orig.clone();
        rope.apply(&mut h, 0);
        assert_eq!(h, orig);

        rope.apply(&mut h, 7);
        let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm(&h) - norm(&orig)).abs() < 1e-5, "rotation must not change length");
    }

    #[test]
    fn rope_dot_product_depends_only_on_relative_position() {
        // The property that makes RoPE a *relative* position encoding:
        // <rope(q, m), rope(k, n)> depends only on m - n.
        let rope = RopeTable::new(8, 64, 10_000.0);
        let q = [0.5f32, -0.3, 1.0, 0.2, -0.7, 0.9, 0.1, 0.4];
        let k = [0.2f32, 0.8, -0.5, 0.3, 0.6, -0.1, 0.7, -0.2];
        let score = |m: usize, n: usize| {
            let (mut qq, mut kk) = (q, k);
            rope.apply(&mut qq, m);
            rope.apply(&mut kk, n);
            dot(&qq, &kk)
        };
        assert!((score(10, 3) - score(40, 33)).abs() < 1e-4);
    }

    #[test]
    fn softmax_sums_to_one_and_survives_large_inputs() {
        let mut x = vec![1000.0f32, 1001.0, 999.0];
        softmax(&mut x);
        assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(x[1] > x[0] && x[0] > x[2]);
    }
}
