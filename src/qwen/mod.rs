//! Single-stream Qwen2.5 1.5B decoder. Weights stay packed throughout inference.
mod gguf;
mod quant;
mod tokenizer;
use self::{
    gguf::{Header, Matrix},
    tokenizer::Tokenizer,
};
use crate::sample::Sampler;
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

const WIDTH: usize = 1536;
const HEADS: usize = 12;
const KV_HEADS: usize = 2;
const HEAD: usize = WIDTH / HEADS;
const KV: usize = HEAD * KV_HEADS;
const LAYERS: usize = 28;
const VOCAB: usize = 151936;
const FF: usize = 8960;
const ROPE_BASE: f32 = 1_000_000.0;
const EPS: f32 = 1e-6;
const MAX_CONTEXT: usize = 32768;

struct Block {
    attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    query: Matrix,
    key: Matrix,
    value: Matrix,
    query_bias: Vec<f32>,
    key_bias: Vec<f32>,
    value_bias: Vec<f32>,
    project: Matrix,
    up: Matrix,
    gate: Matrix,
    down: Matrix,
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl Block {
    fn load(index: usize, header: &Header, bytes: &[u8]) -> Result<Self> {
        let vector = |name: &str, n| header.vector(bytes, &format!("blk.{index}.{name}"), n);
        let matrix = |name: &str, cols, rows| {
            header.matrix(bytes, &format!("blk.{index}.{name}.weight"), cols, rows)
        };
        Ok(Self {
            attention_norm: vector("attn_norm.weight", WIDTH)?,
            ffn_norm: vector("ffn_norm.weight", WIDTH)?,
            query: matrix("attn_q", WIDTH, WIDTH)?,
            key: matrix("attn_k", WIDTH, KV)?,
            value: matrix("attn_v", WIDTH, KV)?,
            query_bias: vector("attn_q.bias", WIDTH)?,
            key_bias: vector("attn_k.bias", KV)?,
            value_bias: vector("attn_v.bias", KV)?,
            project: matrix("attn_output", WIDTH, WIDTH)?,
            up: matrix("ffn_up", WIDTH, FF)?,
            gate: matrix("ffn_gate", WIDTH, FF)?,
            down: matrix("ffn_down", FF, WIDTH)?,
            keys: Vec::new(),
            values: Vec::new(),
        })
    }

    fn forward(&mut self, bytes: &[u8], x: &mut [f32], angles: &[Angles]) {
        let n = angles.len();
        let mut norm = vec![0.; n * WIDTH];
        rms_batch(x, &self.attention_norm, &mut norm);
        let mut query = vec![0.; n * WIDTH];
        let mut key = vec![0.; n * KV];
        let mut value = vec![0.; n * KV];
        self.query.mul(bytes, &norm, &mut query, n);
        self.key.mul(bytes, &norm, &mut key, n);
        self.value.mul(bytes, &norm, &mut value, n);

        // Batch the dense projections, but append cache entries in causal order.
        // No query can attend to a later token in the same batch.
        let mut attention = vec![0.; n * WIDTH];
        for (i, angle) in angles.iter().enumerate() {
            let q = &mut query[i * WIDTH..(i + 1) * WIDTH];
            let k = &mut key[i * KV..(i + 1) * KV];
            let v = &mut value[i * KV..(i + 1) * KV];
            add(q, &self.query_bias);
            add(k, &self.key_bias);
            add(v, &self.value_bias);
            rotate(q, angle);
            rotate(k, angle);
            self.keys.extend_from_slice(k);
            self.values.extend_from_slice(v);
            self.attend(q, &mut attention[i * WIDTH..(i + 1) * WIDTH]);
        }

        let mut residual = query;
        self.project.mul(bytes, &attention, &mut residual, n);
        add(x, &residual);
        rms_batch(x, &self.ffn_norm, &mut norm);
        let mut gate = vec![0.; n * FF];
        let mut up = vec![0.; n * FF];
        self.gate.mul(bytes, &norm, &mut gate, n);
        self.up.mul(bytes, &norm, &mut up, n);
        for (g, u) in gate.iter_mut().zip(up) {
            *g = *g / (1.0 + (-*g).exp()) * u;
        }
        self.down.mul(bytes, &gate, &mut residual, n);
        add(x, &residual);
    }

    fn attend(&self, query: &[f32], attention: &mut [f32]) {
        let mut scores = vec![0.; self.keys.len() / KV];
        for h in 0..HEADS {
            let q = &query[h * HEAD..(h + 1) * HEAD];
            let offset = h / (HEADS / KV_HEADS) * HEAD;
            for (s, k) in scores.iter_mut().zip(self.keys.chunks_exact(KV)) {
                *s = q
                    .iter()
                    .zip(&k[offset..offset + HEAD])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    / (HEAD as f32).sqrt();
            }
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for s in &mut scores {
                *s = (*s - peak).exp();
                sum += *s;
            }
            let dest = &mut attention[h * HEAD..(h + 1) * HEAD];
            for (s, v) in scores.iter().zip(self.values.chunks_exact(KV)) {
                let prob = s / sum;
                for (d, val) in dest.iter_mut().zip(&v[offset..offset + HEAD]) {
                    *d += prob * val;
                }
            }
        }
    }
}

type Angles = [(f32, f32); HEAD / 2];

fn rms_batch(x: &[f32], weights: &[f32], y: &mut [f32]) {
    for (row, out) in x.chunks_exact(WIDTH).zip(y.chunks_exact_mut(WIDTH)) {
        rms(row, weights, out);
    }
}

fn rms(x: &[f32], weights: &[f32], y: &mut [f32]) {
    let scale = 1.0 / (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32 + EPS).sqrt();
    for ((dst, src), w) in y.iter_mut().zip(x).zip(weights) {
        *dst = src * scale * w;
    }
}

fn add(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

// Qwen uses split-half (NeoX) rotation within each query and key head.
fn rotate(x: &mut [f32], angles: &[(f32, f32)]) {
    for head in x.chunks_exact_mut(HEAD) {
        let (a, b) = head.split_at_mut(HEAD / 2);
        for ((x, y), &(s, c)) in a.iter_mut().zip(b).zip(angles) {
            (*x, *y) = (*x * c - *y * s, *x * s + *y * c);
        }
    }
}

impl Matrix {
    fn mul(&self, data: &[u8], input: &[f32], out: &mut [f32], batch: usize) {
        quant::matmul(self.kind, &data[self.start..self.end], input, out, batch);
    }
}

pub struct Model {
    bytes: Vec<u8>,
    tokenizer: Tokenizer,
    embed: Matrix,
    blocks: Vec<Block>,
    final_norm: Vec<f32>,
    output: Matrix,
    cached: Vec<usize>,
}

pub struct Answer {
    pub text: String,
    pub input_tokens: usize,
    pub reused: usize,
    pub output_tokens: usize,
    pub first_token: Duration,
    pub decode_time: Duration,
}

impl Model {
    pub fn load(path: Option<&Path>) -> Result<Self> {
        let path = match path {
            Some(p) => p.to_owned(),
            None => gguf::default_path()?,
        };
        let bytes = fs::read(&path).with_context(|| format!("Reading {}", path.display()))?;
        let header = Header::parse(&bytes)?;
        let embed = header.matrix(&bytes, "token_embd.weight", WIDTH, VOCAB)?;
        let output = header.matrix(&bytes, "output.weight", WIDTH, VOCAB)?;
        let final_norm = header.vector(&bytes, "output_norm.weight", WIDTH)?;
        let blocks = (0..LAYERS)
            .map(|i| Block::load(i, &header, &bytes))
            .collect::<Result<_>>()?;
        let tokenizer = Tokenizer::new(header.tokens, header.merges)?;
        Ok(Self {
            bytes,
            tokenizer,
            embed,
            blocks,
            final_norm,
            output,
            cached: Vec::new(),
        })
    }

    // Reuse the common prefix when serving multiple independent questions.
    // Always replay at least the final prompt token to compute the next logits.
    fn rewind(&mut self, prompt: &[usize]) -> usize {
        let common = self
            .cached
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt.len() - 1);
        self.cached.truncate(common);
        for block in &mut self.blocks {
            block.keys.truncate(common * KV);
            block.values.truncate(common * KV);
        }
        common
    }

    fn step(&mut self, ids: &[usize], project: bool, logits: &mut [f32]) {
        let stride = (self.embed.end - self.embed.start) / VOCAB;
        let mut x = vec![0.; WIDTH * ids.len()];
        let mut angles = Vec::<Angles>::with_capacity(ids.len());
        for (&id, embedding) in ids.iter().zip(x.chunks_exact_mut(WIDTH)) {
            let pos = self.cached.len();
            self.cached.push(id);
            let start = self.embed.start + id * stride;
            quant::decode_row(
                self.embed.kind,
                &self.bytes[start..start + stride],
                embedding,
            );
            angles.push(std::array::from_fn(|i| {
                (pos as f32 / ROPE_BASE.powf((2 * i) as f32 / HEAD as f32)).sin_cos()
            }));
        }
        for block in &mut self.blocks {
            block.forward(&self.bytes, &mut x, &angles);
        }
        if project {
            let mut norm = [0.; WIDTH];
            rms(&x[x.len() - WIDTH..], &self.final_norm, &mut norm);
            self.output.mul(&self.bytes, &norm, logits, 1);
        }
    }

    /// Generate a single chat response, forwarding complete UTF-8 fragments as they arrive.
    pub fn answer(
        &mut self,
        prompt: &str,
        limit: usize,
        sampler: &mut Sampler,
        emit: impl FnMut(&str) -> Result<()>,
    ) -> Result<Answer> {
        let start = Instant::now();
        ensure!(prompt.len() <= 4_194_304, "Prompt too long");
        let input = self.tokenizer.chat(prompt);
        self.generate(&input, limit, sampler, emit, start)
    }

    /// Continue a conversation, keeping system and user text in separate roles.
    pub fn converse(
        &mut self,
        system: &str,
        history: &[(String, String)],
        question: &str,
        limit: usize,
        sampler: &mut Sampler,
        emit: impl FnMut(&str) -> Result<()>,
    ) -> Result<Answer> {
        let start = Instant::now();
        let input = self.tokenizer.conversation(system, history, question);
        self.generate(&input, limit, sampler, emit, start)
    }

    fn generate(
        &mut self,
        input: &[usize],
        limit: usize,
        sampler: &mut Sampler,
        mut emit: impl FnMut(&str) -> Result<()>,
        start: Instant,
    ) -> Result<Answer> {
        ensure!(
            limit > 0 && limit <= MAX_CONTEXT && input.len() <= MAX_CONTEXT - limit,
            "Prompt and response must fit within {MAX_CONTEXT} tokens. Shorten the question or reset the conversation."
        );
        let reused = self.rewind(input);
        let mut logits = vec![0.; VOCAB];
        for batch in input[reused..].chunks(8) {
            self.step(
                batch,
                self.cached.len() + batch.len() == input.len(),
                &mut logits,
            );
        }
        let mut id = sampler.next(&logits)?;
        let first_token = start.elapsed();
        let mut pending = Vec::new();
        let mut text = String::new();
        let mut output_tokens = 0;
        let mut decode_time = Duration::ZERO;
        while !self.tokenizer.is_stop(id) {
            output_tokens += 1;
            pending.extend_from_slice(self.tokenizer.token_bytes(id));
            // BPE can split a Unicode code point. Buffer incomplete sequences.
            if !matches!(std::str::from_utf8(&pending), Err(e) if e.error_len().is_none()) {
                let chunk = String::from_utf8_lossy(&pending);
                emit(&chunk)?;
                text.push_str(&chunk);
                pending.clear();
            }
            if output_tokens == limit {
                break;
            }
            let t = Instant::now();
            self.step(&[id], true, &mut logits);
            id = sampler.next(&logits)?;
            if !self.tokenizer.is_stop(id) {
                decode_time += t.elapsed();
            }
        }
        if !pending.is_empty() {
            let tail = String::from_utf8_lossy(&pending);
            emit(&tail)?;
            text.push_str(&tail);
        }
        Ok(Answer {
            text,
            input_tokens: input.len(),
            reused,
            output_tokens,
            first_token,
            decode_time,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotary_heads_are_independent() {
        let mut v = [0.0; 2 * HEAD];
        v[0] = 1.0;
        v[HEAD + HEAD / 2] = 2.0;
        rotate(&mut v, &[(1., 0.); HEAD / 2]);
        assert_eq!(v[HEAD / 2], 1.);
        assert_eq!(v[HEAD], -2.);
    }

    #[test]
    #[ignore = "requires the external Qwen2.5 GGUF, run in release mode"]
    fn local_checkpoint() -> Result<()> {
        let mut m = Model::load(None)?;
        assert_eq!(
            m.tokenizer.chat("Hello"),
            [
                151644, 8948, 198, 2610, 525, 1207, 16948, 11, 3465, 553, 54364, 14817, 13, 1446,
                525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 9707, 151645, 198,
                151644, 77091, 198
            ]
        );
        // The same prefix consumed token by token must yield identical logits.
        let prompt_ids = m.tokenizer.chat("Test");
        let mut batched = vec![0.; VOCAB];
        let mut single = vec![0.; VOCAB];
        m.step(&prompt_ids[..8], true, &mut batched);
        m.rewind(&prompt_ids[..1]);
        for (i, id) in prompt_ids[..8].iter().enumerate() {
            m.step(&[*id], i == 7, &mut single);
        }
        assert!(
            single == batched,
            "batched prefill changed the next-token distribution"
        );
        let mut s = Sampler::new(42, 0., 1)?;
        let prompt = "What is the capital of France? Answer in one word.";
        let a = m.answer(prompt, 6, &mut s, |_| Ok(()))?;
        assert!(a.text.contains("Paris"), "{}", a.text);
        let b = m.answer(prompt, 6, &mut s, |_| Ok(()))?;
        assert_eq!(a.text, b.text);
        assert_eq!(b.reused, b.input_tokens - 1);
        Ok(())
    }
}
