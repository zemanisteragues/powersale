mod assistant;
#[cfg(test)]
mod audit;
mod coding;
mod dashboard;
mod records;
mod train;
mod verify;
mod workspace;
use anyhow::{Context, Result, bail, ensure};
use powersale::{qwen, sample::Sampler};
use std::{
    collections::HashMap,
    env, fs,
    io::{self, Write},
    path::PathBuf,
    str::FromStr,
    time::Instant,
};

const HELP: &str = r#"powersale — local language models in Rust

  powersale dashboard [--workspace DIR] [--port 7878] [--out FILE]
  powersale assist ["question"] [--workspace DIR] [--file RELATIVE_PATH]
                   [--model FILE] [--tokens 768] [sampling options]
  powersale diagnose [--workspace DIR] [--file RELATIVE_PATH] [--model FILE]
                     [--tokens 768] [sampling options]
  powersale chat "prompt" [--model FILE] [--tokens 512] [sampling options]
  powersale bench [--suite all|core|extra] [--model FILE] [--tokens 256] [--attempts 1]
  powersale bench --cases FILE [--model FILE] [--tokens 12]
  powersale demo [--save runs/demo.ckpt] [training options]
  powersale train --input FILE [--save runs/text.ckpt] [training options]
  powersale eval --checkpoint FILE --input FILE
  powersale generate "prompt" --checkpoint FILE [--tokens 96] [sampling options]
                     [--stop-at-newline true]

Dashboard serves local results on 127.0.0.1, or writes a standalone HTML file with --out.
Assist searches local Rust sources in DIR (default .). Omit the question for interactive use.
Diagnose reads Cargo or rustc JSON from stdin and explains the first source error or warning.
Chat, assist, diagnose and bench use a local Qwen2.5-1.5B-Instruct Q4_K_M GGUF.
Set QWEN_GGUF, pass --model, or use the supported Ollama cache.
Use - for the prompt to pipe code into assist, chat or generate.
Bench checks all 30 Rust tasks by default. Use core for the original 10 or extra for the new 20.
Use --attempts 2 for a second prompt on failures.
With --cases, it checks short answers from tab-separated expected/prompt pairs.
Demo trains a tiny transformer on generated Rust expressions.
Train reads raw bytes and reserves the last 10% for validation.

Sampling options
  --seed 42   --temperature 0   --top-k 40

Training options
  --seed 42   --steps 2000   --batch 4   --lr 0.003
  --width 64  --heads 4      --layers 2  --context 64 (train only)"#;

struct Options(HashMap<String, String>);

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self> {
        let mut map = HashMap::new();
        while let Some(flag) = args.next() {
            ensure!(flag.starts_with("--"), "Expected a flag, got {flag:?}");
            let value = args
                .next()
                .with_context(|| format!("Missing value for {flag}"))?;
            ensure!(!value.starts_with("--"), "Missing value for {flag}");
            ensure!(
                map.insert(flag.clone(), value).is_none(),
                "Duplicate {flag}"
            );
        }
        Ok(Self(map))
    }
    fn get<T: FromStr>(&mut self, name: &str, default: T) -> Result<T> {
        match self.0.remove(name) {
            Some(s) => s
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid {name} value {s:?}")),
            None => Ok(default),
        }
    }
    fn path(&mut self, name: &str) -> Option<PathBuf> {
        self.0.remove(name).map(PathBuf::from)
    }
    fn sampler(&mut self) -> Result<Sampler> {
        Sampler::new(
            self.get("--seed", 42)?,
            self.get("--temperature", 0.)?,
            self.get("--top-k", 40)?,
        )
    }
    fn finish(self) -> Result<()> {
        if let Some(k) = self.0.keys().next() {
            bail!("Unexpected option {k}. See powersale --help");
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1).peekable();
    let command = args.next().unwrap_or_default();
    if command == "diagnose" {
        let opts = Options::parse(args)?;
        let question = assistant::diagnostic_question(io::stdin().lock())?;
        return assistant::cli(opts, Some(question));
    }
    if command == "assist" {
        let question = match args.next_if(|s| !s.starts_with("--")) {
            Some(s) if s == "-" => Some(io::read_to_string(io::stdin().lock())?),
            other => other,
        };
        return assistant::cli(Options::parse(args)?, question);
    }
    let prompt = if matches!(command.as_str(), "chat" | "generate") {
        match args
            .next()
            .context("Give a quoted prompt after the command")?
            .as_str()
        {
            "-" => io::read_to_string(io::stdin().lock())?,
            text => text.to_owned(),
        }
    } else {
        String::new()
    };
    let mut opts = Options::parse(args)?;
    match command.as_str() {
        "dashboard" => {
            let out = opts.path("--out");
            let workspace = opts.path("--workspace");
            let port = opts.get("--port", 7878)?;
            opts.finish()?;
            dashboard::run(port, out, workspace)?;
        }
        "train" | "demo" => train::train(opts, command == "demo")?,
        "generate" => train::run(opts, Some(&prompt))?,
        "eval" => train::run(opts, None)?,
        "chat" | "bench" => {
            let bench = command == "bench";
            let file = opts.path("--model");
            let cases = if bench { opts.path("--cases") } else { None };
            let suite = if bench && cases.is_none() {
                opts.get("--suite", coding::Suite::All)?
            } else {
                coding::Suite::All
            };
            let tokens = opts.get(
                "--tokens",
                if cases.is_some() {
                    12
                } else if bench {
                    256
                } else {
                    512
                },
            )?;
            let attempts = if bench && cases.is_none() {
                opts.get("--attempts", 1)?
            } else {
                1
            };
            ensure!(matches!(attempts, 1 | 2), "--attempts must be 1 or 2");
            let mut sampler = if bench {
                Sampler::new(42, 0., 1)?
            } else {
                opts.sampler()?
            };
            opts.finish()?;
            let start = Instant::now();
            let mut model = qwen::Model::load(file.as_deref())?;
            eprintln!(
                "Qwen2.5-1.5B-Instruct loaded in {:.2}s",
                start.elapsed().as_secs_f64()
            );
            if bench {
                let cases = match cases {
                    Some(f) => fs::read_to_string(f)?,
                    None => return coding::run(&mut model, tokens, attempts, suite),
                };
                return benchmark(&mut model, &cases, tokens, &mut sampler);
            }
            let mut out = io::stdout().lock();
            let answer = model.answer(&prompt, tokens, &mut sampler, |fragment| {
                write!(out, "{fragment}")?;
                out.flush()?;
                Ok(())
            })?;
            writeln!(out)?;
            eprintln!(
                "{} prompt tokens, {:.2}s to first token, {} response tokens{}",
                answer.input_tokens,
                answer.first_token.as_secs_f64(),
                answer.output_tokens,
                if answer.output_tokens > 1 {
                    format!(
                        ", {:.2} tokens/s after first",
                        (answer.output_tokens - 1) as f64 / answer.decode_time.as_secs_f64()
                    )
                } else {
                    String::new()
                }
            );
        }
        "" | "help" | "-h" | "--help" => println!("{HELP}"),
        _ => bail!("Unknown command {command:?}. See powersale --help"),
    }
    Ok(())
}

fn normalize(text: &str) -> String {
    text.trim().trim_end_matches(['.', '!', '?']).to_lowercase()
}

fn benchmark(
    model: &mut qwen::Model,
    cases: &str,
    limit: usize,
    sampler: &mut Sampler,
) -> Result<()> {
    let mut correct = 0;
    let mut total = 0;
    let start = Instant::now();
    for (i, line) in cases.lines().enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (expected, question) = line
            .split_once('\t')
            .with_context(|| format!("Missing tab on line {}", i + 1))?;
        ensure!(
            !expected.trim().is_empty() && !question.trim().is_empty(),
            "Empty case on line {}",
            i + 1
        );
        let a = model.answer(question, limit, sampler, |_| Ok(()))?;
        let ok = normalize(&a.text) == normalize(expected);
        correct += usize::from(ok);
        total += 1;
        println!(
            "{:2} {:4}  expected {:?}, got {:?} ({:.2}s to first token, {} cached)",
            total,
            if ok { "pass" } else { "fail" },
            expected,
            a.text,
            a.first_token.as_secs_f64(),
            a.reused
        );
    }
    ensure!(total > 0, "No cases in benchmark");
    println!(
        "{correct}/{total} matched in {:.2}s (excluding load)",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}
