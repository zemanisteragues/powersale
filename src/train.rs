//! CPU training, evaluation, and the versioned weights-only checkpoint format.
use anyhow::{Context, Result, ensure};
use powersale::{sample::Sampler, tiny::Model};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde_json::{Value, json};
use std::{f32::consts::PI, fs, path::Path, time::Instant};

use super::{Options, records};

const MAGIC: &[u8; 8] = b"PSBYTE01";
const VOCAB: usize = 256;

struct Network {
    context: usize,
    width: usize,
    heads: usize,
    layers: usize,
    model: Model,
}

impl Network {
    fn new([context, width, heads, layers]: [usize; 4], seed: u64) -> Result<Self> {
        let model = Model::new(VOCAB, context, width, heads, layers, seed)?;
        Ok(Self {
            context,
            width,
            heads,
            layers,
            model,
        })
    }

    fn save(&self, path: &Path) -> Result<()> {
        let mut data = MAGIC.to_vec();
        for n in [self.context, self.width, self.heads, self.layers] {
            data.extend_from_slice(&(n as u32).to_le_bytes());
        }
        for x in &self.model.weights {
            ensure!(x.is_finite(), "Refusing to save non-finite weights");
            data.extend_from_slice(&x.to_le_bytes());
        }
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        fs::write(path, data).with_context(|| format!("Saving {}", path.display()))
    }

    fn load(path: &Path) -> Result<Self> {
        let data = fs::read(path).with_context(|| format!("Reading {}", path.display()))?;
        ensure!(
            data.starts_with(MAGIC) && data.len() >= 24,
            "Invalid byte model checkpoint"
        );
        let dims = std::array::from_fn(|i| {
            u32::from_le_bytes(data[8 + 4 * i..12 + 4 * i].try_into().unwrap()) as usize
        });
        let mut net = Self::new(dims, 0)?;
        ensure!(
            data.len() == 24 + net.model.weights.len() * 4,
            "Incorrect checkpoint size"
        );
        for (dst, value) in net.model.weights.iter_mut().zip(data[24..].chunks_exact(4)) {
            *dst = f32::from_le_bytes(value.try_into().unwrap());
            ensure!(dst.is_finite(), "Invalid weights");
        }
        Ok(net)
    }

    fn complete(
        &self,
        prompt: &[usize],
        count: usize,
        sampler: &mut Sampler,
        stop_at_newline: bool,
    ) -> Result<Vec<u8>> {
        ensure!(!prompt.is_empty(), "Provide a nonempty prompt");
        ensure!(
            (1..=1_000_000).contains(&count),
            "Invalid generation length"
        );
        let mut history = prompt[prompt.len().saturating_sub(self.context)..].to_vec();
        let mut output = Vec::new();
        for _ in 0..count {
            let id = sampler.next(&self.model.logits(&history))?;
            output.push(id as u8);
            if stop_at_newline && id == usize::from(b'\n') {
                break;
            }
            if history.len() == self.context {
                history.remove(0);
            }
            history.push(id);
        }
        Ok(output)
    }
}

struct AdamW {
    first: Vec<f32>,
    second: Vec<f32>,
}

impl AdamW {
    fn new(n: usize) -> Self {
        Self {
            first: vec![0.; n],
            second: vec![0.; n],
        }
    }

    fn update(
        &mut self,
        weights: &mut [f32],
        grad: &[f32],
        batch: usize,
        step: usize,
        lr: f32,
    ) -> Result<()> {
        // Clip the mean gradient's global L2 norm to 1.
        let norm = grad.iter().map(|g| g * g).sum::<f32>().sqrt();
        ensure!(
            norm.is_finite(),
            "Non-finite gradients at update {step}. Try a lower --lr"
        );
        let scale = 1. / norm.max(batch as f32);
        let (b1, b2) = (0.9_f32, 0.99_f32);
        let inv_m = 1. / (1. - b1.powf(step as f32));
        let inv_v = 1. / (1. - b2.powf(step as f32));
        for (((w, g), m), v) in weights
            .iter_mut()
            .zip(grad)
            .zip(&mut self.first)
            .zip(&mut self.second)
        {
            let g = *g * scale;
            *m = b1 * *m + (1. - b1) * g;
            *v = b2 * *v + (1. - b2) * g * g;
            *w -= lr * (*m * inv_m / ((*v * inv_v).sqrt() + 1e-8) + 0.01 * *w);
        }
        Ok(())
    }
}

fn ids(bytes: &[u8]) -> Vec<usize> {
    bytes.iter().copied().map(usize::from).collect()
}

struct Example {
    sequence: Vec<usize>,
    first_target: usize,
}

fn examples() -> (Vec<Example>, Vec<Example>) {
    let (mut train, mut validation) = (Vec::new(), Vec::new());
    // Both orders and all operations on a pair belong to the same partition.
    for a in 'a'..='z' {
        for b in 'a'..='z' {
            if a == b {
                continue;
            }
            let key = 26 * (a.min(b) as u32 - 'a' as u32) + (a.max(b) as u32 - 'a' as u32);
            let rows = if key.is_multiple_of(11) {
                &mut validation
            } else {
                &mut train
            };
            for (op, answer) in [
                ("Sum", format!("{a} + {b}")),
                ("Max", format!("{a}.max({b})")),
                ("Min", format!("{a}.min({b})")),
            ] {
                let prefix = format!("// {op} of {a} and {b}\n");
                rows.push(Example {
                    first_target: prefix.len(),
                    sequence: ids(format!("{prefix}{answer}\n").as_bytes()),
                });
            }
        }
    }
    (train, validation)
}

enum Data {
    Coding {
        train: Vec<Example>,
        validation: Vec<Example>,
    },
    Text {
        train: Vec<u8>,
        validation: Vec<u8>,
    },
}

impl Data {
    fn sample(&self, context: usize, rng: &mut StdRng, model: &Model, grad: &mut [f32]) -> f32 {
        match self {
            Self::Coding { train, .. } => {
                let row = &train[rng.gen_range(0..train.len())];
                model.loss_from(&row.sequence, row.first_target, Some(grad))
            }
            Self::Text { train, .. } => {
                let offset = rng.gen_range(0..train.len() - context);
                model.loss(&ids(&train[offset..=offset + context]), Some(grad))
            }
        }
    }

    fn validation_loss(&self, net: &Network) -> f32 {
        match self {
            Self::Coding { validation, .. } => {
                validation
                    .iter()
                    .map(|row| net.model.loss_from(&row.sequence, row.first_target, None))
                    .sum::<f32>()
                    / validation.len() as f32
            }
            Self::Text { validation, .. } => text_loss(net, validation),
        }
    }
}

fn text_loss(net: &Network, data: &[u8]) -> f32 {
    let mut total = 0.0_f64;
    for start in (0..data.len() - 1).step_by(net.context) {
        let end = (start + net.context).min(data.len() - 1);
        total += net.model.loss(&ids(&data[start..=end]), None) as f64 * (end - start) as f64;
    }
    (total / (data.len() - 1) as f64) as f32
}

fn demo_score(net: &Network, validation: &[Example]) -> Result<(usize, Vec<Value>)> {
    let mut greedy = Sampler::new(0, 0., 1)?;
    let mut n = 0;
    let mut samples = Vec::new();
    for (i, row) in validation.iter().enumerate() {
        let (prompt, target) = row.sequence.split_at(row.first_target);
        let generated = net.complete(prompt, 12, &mut greedy, true)?;
        if ids(&generated) == target {
            n += 1;
        }
        if i < 3 {
            let input: String = prompt.iter().map(|&v| v as u8 as char).collect();
            let answer = String::from_utf8_lossy(&generated);
            println!("{}  =>  {:?}", input.trim_end(), answer.trim_end());
            samples.push(json!({"prompt": input.trim_end(), "answer": answer.trim_end()}));
        }
    }
    println!(
        "Held-out Rust expression completions: {n}/{} exact ({:.1}%)",
        validation.len(),
        n as f32 * 100. / validation.len() as f32
    );
    Ok((n, samples))
}

pub fn train(mut opts: Options, demo: bool) -> Result<()> {
    let save = opts.path("--save").unwrap_or_else(|| {
        if demo {
            "runs/demo.ckpt"
        } else {
            "runs/text.ckpt"
        }
        .into()
    });
    let steps: usize = opts.get("--steps", 2000)?;
    let batch = opts.get("--batch", 4)?;
    let lr: f32 = opts.get("--lr", 0.003)?;
    let seed = opts.get("--seed", 42)?;
    let context = if demo { 32 } else { opts.get("--context", 64)? };
    let dims = [
        context,
        opts.get("--width", 64)?,
        opts.get("--heads", 4)?,
        opts.get("--layers", 2)?,
    ];
    ensure!(
        steps > 0 && batch > 0 && lr.is_finite() && lr > 0.,
        "Steps, batch and learning rate must be positive"
    );
    let mut net = Network::new(dims, seed)?;
    let data = if demo {
        let (train, validation) = examples();
        println!(
            "{} training and {} held-out Rust completions",
            train.len(),
            validation.len()
        );
        Data::Coding { train, validation }
    } else {
        let file = opts.path("--input").context("Specify --input FILE")?;
        ensure!(
            file != save
                && (!save.exists() || fs::canonicalize(&file)? != fs::canonicalize(&save)?),
            "Use a different path for --save"
        );
        let mut train = fs::read(&file).with_context(|| format!("Reading {}", file.display()))?;
        let validation = train.split_off(train.len() - train.len() / 10);
        ensure!(
            train.len() > context && validation.len() >= 2,
            "Need at least 20 bytes and more than --context bytes in the training split"
        );
        println!(
            "{} training and {} validation bytes",
            train.len(),
            validation.len()
        );
        Data::Text { train, validation }
    };
    opts.finish()?;
    let mut rng = StdRng::seed_from_u64(seed);
    let n = net.model.weights.len();
    let mut opt = AdamW::new(n);
    let mut grad = vec![0.; n];
    let warmup = (steps / 10).clamp(1, 100);
    let start = Instant::now();
    let initial = data.validation_loss(&net);
    println!("{n} parameters, initial validation loss {initial:.4} nats");
    let mut loss = Vec::new();
    let mut seconds = 0.;
    if demo {
        loss.push(json!({"step": 0, "train": null, "validation": initial}));
    }
    let mut train_loss = 0.;
    let mut since: usize = 0;
    for step in 1..=steps {
        grad.fill(0.);
        for _ in 0..batch {
            train_loss += data.sample(context, &mut rng, &net.model, &mut grad);
            since += 1;
        }
        let decay = step.saturating_sub(warmup) as f32 / (steps - warmup).max(1) as f32;
        let rate = lr * (step as f32 / warmup as f32).min(1.) * (0.55 + 0.45 * (decay * PI).cos());
        opt.update(&mut net.model.weights, &grad, batch, step, rate)?;
        if step == steps || step % (steps / 4).max(1) == 0 {
            let train = train_loss / since as f32;
            let validation = data.validation_loss(&net);
            seconds = start.elapsed().as_secs_f64();
            println!(
                "step {step:5}/{steps}  train {train:.6}  validation {validation:.6}  elapsed {seconds:.2}s"
            );
            if demo {
                loss.push(json!({"step": step, "train": train, "validation": validation, "seconds": seconds}));
            }
            train_loss = 0.;
            since = 0;
        }
    }
    net.save(&save)?;
    println!("Saved {}", save.display());
    if let Data::Coding { train, validation } = data {
        let (correct, examples) = demo_score(&Network::load(&save)?, &validation)?;
        records::record(json!({
            "kind": "demo", "model": "Byte transformer",
            "parameters": n, "training": train.len(), "validation": validation.len(),
            "correct": correct, "seconds": seconds, "loss": loss, "examples": examples,
            "steps": steps, "batch": batch, "lr": lr, "seed": seed,
            "width": net.width, "context": net.context, "heads": net.heads, "layers": net.layers,
        }));
    }
    Ok(())
}

pub fn run(mut opts: Options, prompt: Option<&str>) -> Result<()> {
    let path = opts
        .path("--checkpoint")
        .context("Specify --checkpoint FILE")?;
    let net = Network::load(&path)?;
    if let Some(prompt) = prompt {
        let count = opts.get("--tokens", 96)?;
        let mut sampler = opts.sampler()?;
        let line = opts.get("--stop-at-newline", false)?;
        opts.finish()?;
        let generated = net.complete(&ids(prompt.as_bytes()), count, &mut sampler, line)?;
        let text = String::from_utf8_lossy(&generated);
        print!("{text}");
        if !text.ends_with('\n') {
            println!();
        }
    } else {
        let file = opts.path("--input").context("Specify --input FILE")?;
        opts.finish()?;
        let bytes = fs::read(file)?;
        ensure!(bytes.len() >= 2, "Need two or more bytes");
        let loss = text_loss(&net, &bytes);
        println!(
            "{} targets  loss {:.4} nats  {:.4} bits/byte  byte perplexity {:.3}",
            bytes.len() - 1,
            loss,
            loss / std::f32::consts::LN_2,
            loss.exp()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn demo_holds_out_entire_identifier_pairs() {
        let (train, valid) = examples();
        let pairs = |rows: &[Example]| -> HashSet<_> {
            rows.iter()
                .map(|e| {
                    let prompt = &e.sequence[..e.first_target];
                    let a = prompt[prompt.len() - 8];
                    let b = prompt[prompt.len() - 2];
                    (a.min(b), a.max(b))
                })
                .collect()
        };
        let train_pairs = pairs(&train);
        let valid_pairs = pairs(&valid);
        assert_eq!(train_pairs.len() + valid_pairs.len(), 325);
        assert_eq!(valid_pairs.len(), 30);
        assert!(train_pairs.is_disjoint(&valid_pairs));
        assert!(train.iter().chain(&valid).all(|e| e.sequence.len() <= 33));
    }

    #[test]
    fn adamw_clips_the_batch_average_and_corrects_bias() {
        let mut w = [1., -1.];
        let mut opt = AdamW::new(2);
        opt.update(&mut w, &[6., -8.], 2, 1, 0.01).unwrap();
        assert!((opt.first[0] - 0.06).abs() < 1e-6);
        assert!((opt.first[1] + 0.08).abs() < 1e-6);
        assert!((w[0] - 0.9899).abs() < 1e-6);
        assert!((w[1] + 0.9899).abs() < 1e-6);
        assert!(opt.update(&mut w, &[f32::NAN, 0.], 1, 2, 0.01).is_err());
    }
}
