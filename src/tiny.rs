//! A small decoder-only transformer with explicit reverse-mode differentiation.
//! All activations are row-major, with one row per position in the sequence.

mod attention;
mod math;

use std::ops::Range;

use anyhow::{Result, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng};

use attention::Attention;
use math::{Norm, add_scaled, linear, linear_backward, softmax};

/// Parameter ranges in the flat checkpoint, in forward-pass order.
struct Block {
    qkv: Range<usize>,
    project: Range<usize>,
    up: Range<usize>,
    down: Range<usize>,
}

/// Intermediate activations retained only while computing training gradients.
struct Cache {
    before_attention: Norm,
    attention: Attention,
    before_mlp: Norm,
    sigmoid: Vec<f32>,
    hidden: Vec<f32>,
}

pub struct Model {
    pub weights: Vec<f32>,
    vocab: usize,
    context: usize,
    width: usize,
    heads: usize,
    token: Range<usize>,
    position: Range<usize>,
    blocks: Vec<Block>,
}

impl Model {
    /// Create a seeded model. Validate dimensions before allocating weights,
    /// including when the dimensions were read from a checkpoint.
    pub fn new(
        vocab: usize,
        context: usize,
        width: usize,
        heads: usize,
        layers: usize,
        seed: u64,
    ) -> Result<Self> {
        ensure!(
            (2..=65_536).contains(&vocab),
            "vocabulary must have 2 to 65536 tokens"
        );
        ensure!((1..=1024).contains(&context), "context must be in 1..=1024");
        ensure!((1..=512).contains(&width), "width must be in 1..=512");
        ensure!(
            (1..=32).contains(&heads) && width.is_multiple_of(heads),
            "heads must be in 1..=32 and divide width"
        );
        ensure!((1..=16).contains(&layers), "layers must be in 1..=16");
        let count = width * (vocab + context) + 12 * layers * width * width;
        ensure!(count <= 20_000_000, "model exceeds 20 million parameters");

        let mut rng = StdRng::seed_from_u64(seed);
        let mut weights = Vec::with_capacity(count);
        let mut allocate = |size: usize, stddev: f32| {
            let start = weights.len();
            let bound = stddev * 3.0_f32.sqrt();
            weights.extend((0..size).map(|_| rng.gen_range(-bound..bound)));
            start..start + size
        };
        let token = allocate(vocab * width, 0.02);
        let position = allocate(context * width, 0.02);
        // Scale residual projections by depth to keep the stream well conditioned.
        let scale = (width as f32).sqrt().recip();
        let residual = scale / (2.0 * layers as f32).sqrt();
        let square = width * width;
        let blocks = (0..layers)
            .map(|_| Block {
                qkv: allocate(3 * square, scale),
                project: allocate(square, residual),
                up: allocate(4 * square, scale),
                down: allocate(4 * square, residual / 2.0),
            })
            .collect();
        Ok(Self {
            weights,
            vocab,
            context,
            width,
            heads,
            token,
            position,
            blocks,
        })
    }

    fn forward(&self, tokens: &[usize], mut cache: Option<&mut Vec<Cache>>) -> Norm {
        assert!((1..=self.context).contains(&tokens.len()));
        let d = self.width;
        let embeddings = &self.weights[self.token.clone()];
        let mut x = self.weights[self.position.clone()][..tokens.len() * d].to_vec();
        for (row, &id) in x.chunks_exact_mut(d).zip(tokens) {
            assert!(id < self.vocab);
            add_scaled(row, &embeddings[id * d..][..d], 1.0);
        }
        for b in &self.blocks {
            let before_attention = Norm::new(x.clone(), d);
            let qkv = linear(&before_attention.output, &self.weights[b.qkv.clone()], d);
            let attention = Attention::new(qkv, d, self.heads);
            let projected = linear(&attention.output, &self.weights[b.project.clone()], d);
            add_scaled(&mut x, &projected, 1.0);

            let before_mlp = Norm::new(x.clone(), d);
            let mut hidden = linear(&before_mlp.output, &self.weights[b.up.clone()], d);
            // SiLU(z) = z * sigmoid(z)
            let mut sigmoid = Vec::with_capacity(hidden.len());
            for z in &mut hidden {
                let s = (1.0 + (-*z).exp()).recip();
                sigmoid.push(s);
                *z *= s;
            }
            let projected = linear(&hidden, &self.weights[b.down.clone()], 4 * d);
            add_scaled(&mut x, &projected, 1.0);
            if let Some(cache) = &mut cache {
                cache.push(Cache {
                    before_attention,
                    attention,
                    before_mlp,
                    sigmoid,
                    hidden,
                });
            }
        }
        Norm::new(x, d)
    }

    /// Unnormalized next-token scores given 1..=context in-vocabulary IDs.
    pub fn logits(&self, tokens: &[usize]) -> Vec<f32> {
        let last = self.forward(tokens, None).output;
        linear(
            &last[last.len() - self.width..],
            &self.weights[self.token.clone()],
            self.width,
        )
    }

    /// Mean next-token cross-entropy in nats for 2..=context+1 in-vocabulary IDs.
    /// When supplied, `grad` must have the same length as `weights`. Gradients
    /// are added to this buffer so multiple sequences can form a minibatch.
    pub fn loss(&self, tokens: &[usize], grad: Option<&mut [f32]>) -> f32 {
        self.loss_from(tokens, 1, grad)
    }

    /// Average loss for targets in `tokens[first_target..]`, with the prefix
    /// retained as context. `first_target` must be in `1..tokens.len()`.
    /// Gradients still propagate through the prefix via causal attention.
    pub fn loss_from(
        &self,
        tokens: &[usize],
        first_target: usize,
        grad: Option<&mut [f32]>,
    ) -> f32 {
        assert!((2..=self.context + 1).contains(&tokens.len()));
        assert!((1..tokens.len()).contains(&first_target));
        let d = self.width;
        let inputs = &tokens[..tokens.len() - 1];
        let targets = &tokens[first_target..];
        let mut cache = Vec::new();
        let output = self.forward(inputs, grad.is_some().then_some(&mut cache));
        // The language modeling head shares its weights with the token embeddings.
        let embedding = &self.weights[self.token.clone()];
        let offset = (first_target - 1) * d;
        let scored = &output.output[offset..];
        let mut logits = linear(scored, embedding, d);
        let mut total = 0.0;
        let scale = 1.0 / targets.len() as f32;
        for (row, &target) in logits.chunks_exact_mut(self.vocab).zip(targets) {
            let score = row[target];
            let (max, sum) = softmax(row);
            total += (max - score) + sum.ln();
            row[target] -= 1.0;
            for value in row {
                *value *= scale;
            }
        }
        if let Some(grad) = grad {
            assert_eq!(grad.len(), self.weights.len());
            let mut dx =
                linear_backward(scored, embedding, &logits, &mut grad[self.token.clone()], d);
            if offset > 0 {
                let mut full = vec![0.0; output.output.len()];
                full[offset..].copy_from_slice(&dx);
                dx = full;
            }
            output.backward(&mut dx);
            self.backward(inputs, cache, dx, grad);
        }
        total * scale
    }

    fn backward(&self, inputs: &[usize], cache: Vec<Cache>, mut dx: Vec<f32>, grad: &mut [f32]) {
        let d = self.width;
        let mut back = |range: &Range<usize>, x: &[f32], dy: &[f32], width: usize| {
            linear_backward(
                x,
                &self.weights[range.clone()],
                dy,
                &mut grad[range.clone()],
                width,
            )
        };
        // For each residual y = x + f(x), keep the identity path in dx and
        // add the gradient through the branch.
        for (b, c) in self.blocks.iter().zip(cache).rev() {
            let mut dh = back(&b.down, &c.hidden, &dx, 4 * d);
            for ((g, y), s) in dh.iter_mut().zip(c.hidden).zip(c.sigmoid) {
                *g *= s + y * (1.0 - s);
            }
            let mut branch = back(&b.up, &c.before_mlp.output, &dh, d);
            c.before_mlp.backward(&mut branch);
            add_scaled(&mut dx, &branch, 1.0);

            let dy = back(&b.project, &c.attention.output, &dx, d);
            let dqkv = c.attention.backward(&dy);
            let mut branch = back(&b.qkv, &c.before_attention.output, &dqkv, d);
            c.before_attention.backward(&mut branch);
            add_scaled(&mut dx, &branch, 1.0);
        }
        add_scaled(&mut grad[self.position.clone()][..dx.len()], &dx, 1.0);
        let embedding = &mut grad[self.token.clone()];
        for (row, &id) in dx.chunks_exact(d).zip(inputs) {
            add_scaled(&mut embedding[id * d..][..d], row, 1.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_or_oversized_dimensions() {
        for (context, width, heads, layers) in [
            (4, 4, 0, 2),
            (4, 4, 3, 1),
            (0, 4, 1, 1),
            (4, 4, 2, 0),
            (usize::MAX, 8, 1, 1),
            (1024, 512, 8, 16),
        ] {
            assert!(Model::new(256, context, width, heads, layers, 0).is_err());
        }
    }

    #[test]
    fn future_tokens_cannot_change_prefix_predictions() {
        let model = Model::new(11, 6, 12, 3, 2, 7).unwrap();
        let tokens = [2, 1, 9, 4, 3, 5];
        let stream = model.forward(&tokens, None).output;
        let scores = linear(&stream, &model.weights[model.token.clone()], model.width);
        for (i, row) in scores.chunks_exact(model.vocab).enumerate() {
            let prefix = model.logits(&tokens[..=i]);
            for (a, b) in row.iter().zip(prefix) {
                assert!((a - b).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn mean_loss_matches_separate_next_token_predictions() {
        let model = Model::new(7, 4, 8, 2, 2, 3).unwrap();
        let seq = [1, 4, 2, 0, 3];
        let mut losses = Vec::new();
        for i in 1..seq.len() {
            let scores = model.logits(&seq[..i]);
            let sum = scores.iter().map(|x| x.exp()).sum::<f32>();
            losses.push(-(scores[seq[i]].exp() / sum).ln());
        }
        assert_eq!(model.loss(&seq, None), model.loss_from(&seq, 1, None));
        for first in 1..seq.len() {
            let suffix = &losses[first - 1..];
            let expected = suffix.iter().sum::<f32>() / suffix.len() as f32;
            assert!((model.loss_from(&seq, first, None) - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn accumulated_gradients_match_central_differences_for_every_parameter() {
        check_gradients(1);
        check_gradients(3);
    }

    fn check_gradients(first_target: usize) {
        let mut model = Model::new(5, 4, 4, 2, 2, 42).unwrap();
        let seq = [1, 0, 1, 3, 4]; // repeated IDs exercise embedding accumulation
        let mut grad = vec![0.0; model.weights.len()];
        for _ in 0..2 {
            model.loss_from(&seq, first_target, Some(&mut grad));
        }
        for (i, g) in grad.iter().enumerate() {
            let h = if i < model.position.end {
                0.0002
            } else {
                0.002
            };
            let weight = model.weights[i];
            model.weights[i] = weight + h;
            let plus = model.loss_from(&seq, first_target, None);
            model.weights[i] = weight - h;
            let minus = model.loss_from(&seq, first_target, None);
            model.weights[i] = weight;
            let expected = (plus - minus) / (2.0 * h);
            let actual = *g / 2.0;
            let tolerance = 0.0000004 / h + 0.01 * expected.abs();
            assert!(
                (actual - expected).abs() < tolerance,
                "weight {i}: expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn learns_a_sequence_with_ambiguous_previous_token() {
        let mut model = Model::new(5, 6, 16, 2, 2, 9).unwrap();
        let seq = [0, 1, 2, 1, 3, 1, 4];
        let mut grad = vec![0.0; model.weights.len()];
        for _ in 0..80 {
            grad.fill(0.0);
            model.loss(&seq, Some(&mut grad));
            add_scaled(&mut model.weights, &grad, -0.05);
        }
        assert!(model.loss(&seq, None) < 0.2);
    }
}
