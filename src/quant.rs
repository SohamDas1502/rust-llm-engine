//! int8 weight-only quantisation (stage 5).
//!
//! Decode at batch 1 reads every weight once per token, so its speed is set by
//! bytes moved, not arithmetic (From Tin to Tokens ch. 1, ch. 31). Storing
//! weights in 8 bits instead of bf16's 16 halves the bytes per token.
//!
//! Scheme: symmetric, per output row ("per-channel" in ch. 31's terms),
//! round-to-nearest, no calibration data:
//!     scale_r = max_i |W[r, i]| / 127
//!     q[r, i] = round(W[r, i] / scale_r)        in [-127, 127]
//!     y_r     = scale_r · Σ_i x_i · q[r, i]     (dequantise once per row, not per weight)
//! Activations, norms, attention and the KV cache stay f32. Only the large
//! matrices (q/k/v/o, gate/up/down, LM head) are quantised.
//!
//! The quantised bytes live in an anonymous memory mapping that is mlocked,
//! for the same reason the bf16 file is: under memory pressure the OS would
//! otherwise page them out between tokens.

use crate::ops::bf16_to_f32;
use crate::weights::Bf16Tensor;
use memmap2::MmapMut;
use rayon::prelude::*;

pub struct Int8Tensor {
    data: MmapMut, // rows * cols bytes, each an i8
    pub scales: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl Int8Tensor {
    pub fn quantize(w: &Bf16Tensor, lock: bool) -> std::io::Result<Self> {
        let (rows, cols) = (w.rows, w.cols);
        let mut data = MmapMut::map_anon(rows * cols)?;
        let mut scales = vec![0.0f32; rows];
        data.par_chunks_mut(cols).zip(scales.par_iter_mut()).enumerate().for_each(|(r, (q_row, scale))| {
            let src = w.row(r);
            let max_abs = src.iter().map(|&b| bf16_to_f32(b).abs()).fold(0.0f32, f32::max);
            *scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            let inv = 1.0 / *scale;
            for (q, &b) in q_row.iter_mut().zip(src) {
                *q = (bf16_to_f32(b) * inv).round().clamp(-127.0, 127.0) as i8 as u8;
            }
        });
        if lock {
            let _ = data.lock();
        }
        Ok(Self { data, scales, rows, cols })
    }

    pub fn row(&self, r: usize) -> &[i8] {
        let bytes = &self.data[r * self.cols..(r + 1) * self.cols];
        // SAFETY: i8 and u8 have the same size and alignment, and every bit
        // pattern is valid for both.
        unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, bytes.len()) }
    }

    pub fn bytes(&self) -> usize {
        self.data.len() + 4 * self.scales.len()
    }
}

/// Σ x_i · q_i with 8 accumulators (see `ops::dot` for why 8).
#[inline]
pub fn dot_i8(x: &[f32], q: &[i8]) -> f32 {
    debug_assert_eq!(x.len(), q.len());
    let mut acc = [0.0f32; 8];
    let xc = x.chunks_exact(8);
    let qc = q.chunks_exact(8);
    let (xr, qr) = (xc.remainder(), qc.remainder());
    for (a, b) in xc.zip(qc) {
        for i in 0..8 {
            acc[i] += a[i] * b[i] as f32;
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for (a, &b) in xr.iter().zip(qr) {
        sum += a * b as f32;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantisation_error_is_bounded_by_half_a_step() {
        // One row with a known max of 2.0 → step = 2/127.
        let vals = [2.0f32, -1.0, 0.5, 0.0, 0.015625, -2.0, 1.25, 0.75];
        let bits: Vec<u16> = vals.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let w = Bf16Tensor { data: &bits, rows: 1, cols: 8 };
        let q = Int8Tensor::quantize(&w, false).unwrap();
        let step = 2.0 / 127.0;
        assert!((q.scales[0] - step).abs() < 1e-7);
        for (v, &qi) in vals.iter().zip(q.row(0)) {
            assert!((qi as f32 * q.scales[0] - v).abs() <= step / 2.0 + 1e-6);
        }
        // Dot product against x = all ones equals the dequantised row sum.
        let x = [1.0f32; 8];
        let exact: f32 = vals.iter().sum();
        assert!((dot_i8(&x, q.row(0)) * q.scales[0] - exact).abs() < 8.0 * step / 2.0);
    }
}
