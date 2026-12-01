//! Turning logits into the next token: greedy, temperature, and top-p.
//!
//! Order of operations (matches Hugging Face's default logits processors, so
//! outputs are comparable; From Tin to Tokens ch. 20 notes that order is a
//! real source of cross-engine mismatch):
//!   1. divide logits by temperature
//!   2. softmax
//!   3. top-p: keep the smallest set of most-likely tokens whose probabilities
//!      add up to at least p, renormalise
//!   4. draw one token at random from what is left

pub struct SamplerConfig {
    /// 0.0 means greedy (always take the most likely token).
    pub temperature: f32,
    /// 1.0 disables top-p filtering.
    pub top_p: f32,
    pub seed: u64,
}

pub struct Sampler {
    cfg: SamplerConfig,
    rng: SplitMix64,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let rng = SplitMix64(cfg.seed);
        Self { cfg, rng }
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.cfg.temperature <= 0.0 {
            return argmax(logits);
        }

        // 1-2. Temperature then softmax. T < 1 sharpens the distribution,
        // T > 1 flattens it.
        let mut probs: Vec<f32> = logits.iter().map(|&l| l / self.cfg.temperature).collect();
        crate::ops::softmax(&mut probs);

        // 3. Top-p (nucleus). Sort token ids by probability, highest first, and
        // keep tokens until the running total reaches p. The token that crosses
        // the threshold is kept, so at least one token always survives.
        let mut candidates: Vec<(u32, f32)> = probs.iter().enumerate().map(|(i, &p)| (i as u32, p)).collect();
        if self.cfg.top_p < 1.0 {
            candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let mut cumulative = 0.0f32;
            let mut keep = candidates.len();
            for (i, &(_, p)) in candidates.iter().enumerate() {
                cumulative += p;
                if cumulative >= self.cfg.top_p {
                    keep = i + 1;
                    break;
                }
            }
            candidates.truncate(keep);
        }

        // 4. Draw: pick a point in [0, total) and walk the candidates until the
        // running sum passes it. Dividing by `total` is the renormalisation.
        let total: f32 = candidates.iter().map(|c| c.1).sum();
        let mut r = self.rng.next_f32() * total;
        for &(id, p) in &candidates {
            r -= p;
            if r < 0.0 {
                return id;
            }
        }
        candidates.last().unwrap().0 // only reachable through rounding
    }
}

pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}

/// A tiny, well-known 64-bit PRNG (SplitMix64). Good enough for sampling and
/// fully reproducible from the seed, which is what we need here.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1): use the top 24 bits, which is exactly f32's precision.
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_takes_argmax() {
        let mut s = Sampler::new(SamplerConfig { temperature: 0.0, top_p: 1.0, seed: 0 });
        assert_eq!(s.sample(&[0.1, 3.0, -1.0, 2.9]), 1);
    }

    #[test]
    fn top_p_restricts_to_nucleus() {
        // Probabilities ~ [0.64, 0.24, 0.09, 0.03]. With p = 0.7 only tokens 0
        // and 1 are in the nucleus, so 2 and 3 must never be drawn.
        let logits = [3.0f32, 2.0, 1.0, 0.0];
        let mut s = Sampler::new(SamplerConfig { temperature: 1.0, top_p: 0.7, seed: 42 });
        let mut seen = [0usize; 4];
        for _ in 0..2000 {
            seen[s.sample(&logits) as usize] += 1;
        }
        assert_eq!(seen[2] + seen[3], 0);
        assert!(seen[0] > seen[1] && seen[1] > 0);
    }

    #[test]
    fn same_seed_same_tokens() {
        let logits = [1.0f32, 1.1, 0.9, 1.05];
        let run = |seed| {
            let mut s = Sampler::new(SamplerConfig { temperature: 1.0, top_p: 1.0, seed });
            (0..20).map(|_| s.sample(&logits)).collect::<Vec<_>>()
        };
        assert_eq!(run(7), run(7));
        assert_ne!(run(7), run(8));
    }
}
