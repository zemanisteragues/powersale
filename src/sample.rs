use anyhow::{Result, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng};

pub struct Sampler {
    rng: StdRng,
    temperature: f32,
    top_k: usize,
}

impl Sampler {
    pub fn new(seed: u64, temperature: f32, top_k: usize) -> Result<Self> {
        ensure!(
            temperature.is_finite() && temperature >= 0.0,
            "Temperature must be finite and nonnegative"
        );
        ensure!(top_k > 0, "Top-k must be positive");
        Ok(Self {
            rng: StdRng::seed_from_u64(seed),
            temperature,
            top_k,
        })
    }

    pub fn next(&mut self, scores: &[f32]) -> Result<usize> {
        ensure!(
            !scores.is_empty() && scores.iter().all(|s| s.is_finite()),
            "Invalid logits"
        );
        let (best, &max) = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        if self.temperature == 0.0 || self.top_k == 1 {
            return Ok(best);
        }
        let mut choices: Vec<_> = scores.iter().copied().enumerate().collect();
        if self.top_k < choices.len() {
            choices.select_nth_unstable_by(self.top_k, |a, b| b.1.total_cmp(&a.1));
            choices.truncate(self.top_k);
        }
        let mut total = 0.0;
        for (_, s) in &mut choices {
            *s = ((*s - max) / self.temperature).exp();
            total += *s;
        }
        let mut threshold = self.rng.gen_range(0.0..total);
        for (i, p) in choices {
            threshold -= p;
            if threshold < 0.0 {
                return Ok(i);
            }
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn respects_top_k_and_seed() {
        let logits = [1.0, 3.0, 2.8, -2.0];
        let mut a = Sampler::new(7, 0.9, 2).unwrap();
        let mut b = Sampler::new(7, 0.9, 2).unwrap();
        for _ in 0..100 {
            let n = a.next(&logits).unwrap();
            assert_eq!(n, b.next(&logits).unwrap());
            assert!(n == 1 || n == 2);
        }
        assert_eq!(Sampler::new(2, 0., 4).unwrap().next(&logits).unwrap(), 1);
    }
}
