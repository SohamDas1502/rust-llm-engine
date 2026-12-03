//! Zero-copy weight loading: mmap the safetensors file and hand out typed views.
//!
//! The 1B checkpoint is ~2 GB of bf16. On an 8 GB machine we cannot afford a
//! second copy, and converting everything to f32 up front would need ~4 GB.
//! So the weights stay as bf16 inside the memory-mapped file and are widened to
//! f32 one row at a time inside the matmul (see `ops::matmul`).
//!
//! From Tin to Tokens, ch. 21: validate once, in one place, and fail loudly on a
//! missing tensor, a shape mismatch or a dtype surprise.

use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::fs::File;
use std::path::Path;

// bf16 bits are read straight out of the file as native u16s, which is only
// correct on a little-endian machine (safetensors is little-endian on disk).
#[cfg(not(target_endian = "little"))]
compile_error!("this loader assumes a little-endian host");

/// A read-only bf16 matrix or vector living inside the mmap.
/// `data` holds raw bf16 bit patterns; shape is row-major.
#[derive(Clone, Copy)]
pub struct Bf16Tensor<'a> {
    pub data: &'a [u16],
    pub rows: usize,
    pub cols: usize,
}

impl<'a> Bf16Tensor<'a> {
    pub fn row(&self, i: usize) -> &'a [u16] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }
}

/// Map the file into memory. The OS pages it in lazily, so "loading" is fast
/// and the bytes are shared with the page cache rather than copied.
///
/// With `lock = true` the pages are also `mlock`ed: read in once and pinned in
/// RAM. Without it, on a memory-starved machine the OS evicts the weights
/// first (clean file-backed pages are the cheapest thing to drop) and every
/// forward pass re-reads them from SSD. Measured in stage 2: ~4 s per decode
/// token unlocked vs tens of ms locked.
pub fn mmap_file(path: &Path, lock: bool) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: the file must not be modified while mapped. We open it read-only
    // and treat the weights directory as immutable for the life of the process.
    let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))?;
    if lock {
        if let Err(e) = mmap.lock() {
            eprintln!("warning: could not mlock weights ({e}); they may be paged out under memory pressure");
        }
    }
    Ok(mmap)
}

pub struct Weights<'a> {
    st: SafeTensors<'a>,
}

impl<'a> Weights<'a> {
    /// Parse the safetensors header. The `safetensors` crate checks that every
    /// tensor's byte range is in bounds and matches dtype x shape.
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let st = SafeTensors::deserialize(bytes).context("parsing safetensors header")?;
        Ok(Self { st })
    }

    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.st.names().into_iter().map(String::from).collect();
        names.sort();
        names
    }

    /// Fetch a bf16 tensor and check its shape against what the config implies.
    /// A 1-D tensor is returned as a single row.
    pub fn bf16(&self, name: &str, expected_shape: &[usize]) -> Result<Bf16Tensor<'a>> {
        let view = self.st.tensor(name).with_context(|| format!("missing tensor {name}"))?;
        ensure!(view.dtype() == Dtype::BF16, "{name}: expected BF16, found {:?}", view.dtype());
        ensure!(
            view.shape() == expected_shape,
            "{name}: expected shape {expected_shape:?}, found {:?}",
            view.shape()
        );
        let data = bytes_as_u16(view.data()).with_context(|| format!("{name}: bad alignment"))?;
        let (rows, cols) = match *expected_shape {
            [n] => (1, n),
            [r, c] => (r, c),
            _ => anyhow::bail!("{name}: only 1-D and 2-D tensors are supported"),
        };
        Ok(Bf16Tensor { data, rows, cols })
    }

    /// Small vectors (norm weights) are copied out and widened to f32 once.
    pub fn f32_vec(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let t = self.bf16(name, &[len])?;
        Ok(t.data.iter().map(|&b| crate::ops::bf16_to_f32(b)).collect())
    }
}

/// Reinterpret a byte slice as u16s without copying.
fn bytes_as_u16(bytes: &[u8]) -> Result<&[u16]> {
    // SAFETY: every bit pattern is a valid u16, and `align_to` only puts bytes
    // in the middle slice if they are correctly aligned. We then insist that
    // nothing was left over, so the whole tensor is covered.
    let (prefix, words, suffix) = unsafe { bytes.align_to::<u16>() };
    ensure!(
        prefix.is_empty() && suffix.is_empty(),
        "tensor data is not 2-byte aligned (prefix {}, suffix {})",
        prefix.len(),
        suffix.len()
    );
    Ok(words)
}
