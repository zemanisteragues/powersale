use super::math::{add_scaled, dot, softmax};

// The fused projection stores [query, key, value] for each token. Each vector
// consists of contiguous heads. Store only the visible triangle of probabilities.
pub(super) struct Attention {
    qkv: Vec<f32>,
    probabilities: Vec<f32>,
    head_width: usize,
    width: usize,
    pub output: Vec<f32>,
}

impl Attention {
    pub fn new(qkv: Vec<f32>, width: usize, heads: usize) -> Self {
        let t = qkv.len() / (3 * width);
        let h = width / heads;
        let scale = (h as f32).sqrt().recip();
        let mut probabilities = vec![0.0; heads * t * (t + 1) / 2];
        let mut output = vec![0.0; t * width];
        let mut offset = 0;
        for (i, y) in output.chunks_exact_mut(width).enumerate() {
            for (head, y_head) in y.chunks_exact_mut(h).enumerate() {
                let q = &qkv[i * 3 * width + head * h..][..h];
                let row = &mut probabilities[offset..][..=i];
                offset += row.len();
                for (j, score) in row.iter_mut().enumerate() {
                    let k = (3 * j + 1) * width + head * h;
                    *score = dot(q, &qkv[k..][..h]) * scale;
                }
                softmax(row);
                for (j, prob) in row.iter().enumerate() {
                    let v = (3 * j + 2) * width + head * h;
                    add_scaled(y_head, &qkv[v..][..h], *prob);
                }
            }
        }
        Self {
            qkv,
            probabilities,
            head_width: h,
            width,
            output,
        }
    }

    pub fn backward(&self, dy: &[f32]) -> Vec<f32> {
        let (d, h) = (self.width, self.head_width);
        let scale = (h as f32).sqrt().recip();
        let mut dqkv = vec![0.0; self.qkv.len()];
        let mut dp = vec![0.0; dy.len() / d];
        let mut offset = 0;
        for (i, g) in dy.chunks_exact(d).enumerate() {
            for (head, g_head) in g.chunks_exact(h).enumerate() {
                let q = i * 3 * d + head * h;
                let row = &self.probabilities[offset..][..=i];
                offset += row.len();
                for (j, &prob) in row.iter().enumerate() {
                    let v = (3 * j + 2) * d + head * h;
                    dp[j] = dot(g_head, &self.qkv[v..][..h]);
                    add_scaled(&mut dqkv[v..][..h], g_head, prob);
                }
                // Apply the softmax Jacobian without materializing it.
                let mean = dot(&dp[..=i], row);
                for (j, &prob) in row.iter().enumerate() {
                    let k = (3 * j + 1) * d + head * h;
                    let ds = scale * prob * (dp[j] - mean);
                    add_scaled(&mut dqkv[q..][..h], &self.qkv[k..][..h], ds);
                    add_scaled(&mut dqkv[k..][..h], &self.qkv[q..][..h], ds);
                }
            }
        }
        dqkv
    }
}
