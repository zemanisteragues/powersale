//! Restricted GGUF v3 reader for the Qwen2.5 1.5B Q4_K_M checkpoint.
//! Validate the tensor layout before passing slices to the quantized kernels.
use anyhow::{Context, Result, bail, ensure};
use std::{collections::HashMap, env, fs, path::PathBuf};

pub(super) fn default_path() -> Result<PathBuf> {
    if let Some(path) = env::var_os("QWEN_GGUF") {
        return Ok(path.into());
    }
    let base = env::var_os("OLLAMA_MODELS")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|p| PathBuf::from(p).join(".ollama/models")))
        .context("Set QWEN_GGUF to the path to a Qwen2.5-1.5B-Instruct Q4_K_M file")?;
    let manifest = base.join("manifests/hf.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/Q4_K_M");
    let json: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest).with_context(|| {
            format!(
                "No local model at {}. Pass --model FILE or set QWEN_GGUF",
                manifest.display()
            )
        })?)?;
    let hash = json["layers"]
        .as_array()
        .and_then(|layers| {
            layers
                .iter()
                .find(|l| l["mediaType"] == "application/vnd.ollama.image.model")
        })
        .and_then(|l| l["digest"].as_str())
        .and_then(|s| s.strip_prefix("sha256:"))
        .context("Missing model layer in Ollama manifest")?;
    ensure!(
        hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()),
        "Invalid model digest"
    );
    Ok(base.join("blobs").join(format!("sha256-{hash}")))
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (bytes, rest) = self.0.split_at_checked(n).context("Truncated GGUF")?;
        self.0 = rest;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn size(&mut self) -> Result<usize> {
        Ok(usize::try_from(u64::from_le_bytes(
            self.take(8)?.try_into().unwrap(),
        ))?)
    }

    fn string(&mut self) -> Result<&'a str> {
        let len = self.size()?;
        Ok(std::str::from_utf8(self.take(len)?)?)
    }

    fn strings(&mut self, kind: u32) -> Result<Vec<String>> {
        ensure!(kind == 9 && self.u32()? == 8, "Expected string array");
        let count = self.size()?;
        ensure!(count <= 200_000, "Oversized vocabulary");
        (0..count)
            .map(|_| self.string().map(str::to_owned))
            .collect()
    }

    fn skip(&mut self, kind: u32, count: usize) -> Result<()> {
        let stride = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                for _ in 0..count {
                    self.string()?;
                }
                return Ok(());
            }
            9 => {
                let elem = self.u32()?;
                ensure!(elem != 9 && count == 1, "Nested metadata array");
                let n = self.size()?;
                return self.skip(elem, n);
            }
            _ => bail!("Unknown GGUF metadata type {kind}"),
        };
        self.take(
            count
                .checked_mul(stride)
                .context("Metadata size overflow")?,
        )?;
        Ok(())
    }
}

struct Tensor {
    dims: Vec<usize>,
    kind: u32,
    offset: usize,
}

pub(super) struct Header {
    tensors: HashMap<String, Tensor>,
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
}

pub(super) struct Matrix {
    pub kind: u32,
    pub start: usize,
    pub end: usize,
}

impl Header {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut r = Reader(bytes);
        ensure!(
            r.take(4)? == b"GGUF" && r.u32()? == 3,
            "Expected a GGUF v3 file"
        );
        let (n_tensors, n_meta) = (r.size()?, r.size()?);
        ensure!(n_tensors <= 4096 && n_meta <= 4096, "Too many GGUF entries");
        let (mut tokens, mut merges) = (Vec::new(), Vec::new());
        let mut numbers = HashMap::new();
        let mut strings = HashMap::new();
        for _ in 0..n_meta {
            let key = r.string()?;
            let kind = r.u32()?;
            match (key, kind) {
                ("tokenizer.ggml.tokens", _) => tokens = r.strings(kind)?,
                ("tokenizer.ggml.merges", _) => merges = r.strings(kind)?,
                (_, 4 | 6) => {
                    numbers.insert(key, r.u32()?);
                }
                (_, 8) => {
                    strings.insert(key, r.string()?);
                }
                _ => r.skip(kind, 1)?,
            }
        }
        for (k, expected) in [
            ("general.architecture", "qwen2"),
            ("tokenizer.ggml.pre", "qwen2"),
        ] {
            ensure!(
                strings.get(k) == Some(&expected),
                "Unsupported {k}, expected {expected}"
            );
        }
        for (k, expected) in [
            ("qwen2.embedding_length", super::WIDTH as u32),
            ("qwen2.block_count", super::LAYERS as u32),
            ("qwen2.feed_forward_length", super::FF as u32),
            ("qwen2.attention.head_count", super::HEADS as u32),
            ("qwen2.attention.head_count_kv", super::KV_HEADS as u32),
            ("qwen2.rope.freq_base", super::ROPE_BASE.to_bits()),
            (
                "qwen2.attention.layer_norm_rms_epsilon",
                super::EPS.to_bits(),
            ),
        ] {
            ensure!(
                numbers.get(k) == Some(&expected),
                "Unsupported {k}. Expected Qwen2.5-1.5B-Instruct"
            );
        }
        ensure!(
            tokens.len() == super::VOCAB && !merges.is_empty(),
            "Missing or incompatible Qwen vocabulary"
        );
        let alignment = *numbers.get("general.alignment").unwrap_or(&32) as usize;
        ensure!(
            alignment.is_power_of_two() && alignment <= 4096,
            "Invalid GGUF alignment"
        );
        let mut tensors = HashMap::new();
        for _ in 0..n_tensors {
            let name = r.string()?.to_owned();
            let rank = r.u32()?;
            ensure!((1..=2).contains(&rank), "Invalid rank for {name}");
            let dims = (0..rank).map(|_| r.size()).collect::<Result<Vec<_>>>()?;
            let tensor = Tensor {
                dims,
                kind: r.u32()?,
                offset: r.size()?,
            };
            ensure!(tensors.insert(name, tensor).is_none(), "Duplicate tensor");
        }
        let start = (bytes.len() - r.0.len()).next_multiple_of(alignment);
        for t in tensors.values_mut() {
            t.offset = start
                .checked_add(t.offset)
                .context("Tensor offset overflow")?;
        }
        Ok(Self {
            tensors,
            tokens,
            merges,
        })
    }

    fn tensor(&self, name: &str, dims: &[usize]) -> Result<&Tensor> {
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("Missing tensor {name}"))?;
        ensure!(t.dims == dims, "Wrong shape for {name}");
        Ok(t)
    }

    pub fn vector(&self, bytes: &[u8], name: &str, len: usize) -> Result<Vec<f32>> {
        let t = self.tensor(name, &[len])?;
        ensure!(t.kind == 0, "{name} must be f32");
        let v = bytes
            .get(t.offset..)
            .and_then(|s| s.get(..4 * len))
            .context("Truncated f32 vector")?;
        Ok(v.chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect())
    }

    pub fn matrix(&self, bytes: &[u8], name: &str, cols: usize, rows: usize) -> Result<Matrix> {
        let t = self.tensor(name, &[cols, rows])?;
        let stride = match t.kind {
            12 => 144,
            14 => 210,
            k => bail!("{name} has quantization {k}, expected Q4_K or Q6_K"),
        };
        let end = t
            .offset
            .checked_add((cols / 256) * stride * rows)
            .context("Tensor size overflow")?;
        ensure!(end <= bytes.len(), "Truncated matrix {name}");
        Ok(Matrix {
            kind: t.kind,
            start: t.offset,
            end,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_files() {
        for file in [&b"junk"[..], b"GGUF\x03\0\0\0", b"GGUF\x02\0\0\0"] {
            assert!(Header::parse(file).is_err());
        }
        assert!(Reader(&[0xff; 8]).string().is_err());
    }
}
