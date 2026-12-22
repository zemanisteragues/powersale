# PowerSale

PowerSale runs two language models locally in Rust. Use the pretrained model for programming questions and the small trainable transformer to experiment with learning from code.

| Command | Model | What it does |
| --- | --- | --- |
| `dashboard` | Both | Opens the coding assistant, explores benchmark history and launches local coding runs |
| `assist`, `diagnose` | Qwen2.5-1.5B-Instruct | Answers questions about a Rust project and suggests fixes for compiler diagnostics |
| `chat`, `bench` | Qwen2.5-1.5B-Instruct | Runs an existing Q4_K_M GGUF checkpoint on the CPU |
| `demo` | Small byte-level transformer | Trains from random weights, saves the model, reloads it and checks held-out completions |
| `train`, `eval`, `generate` | Small byte-level transformer | Trains on your own file, measures next-byte prediction and generates continuations |

The two models have independent weights. Training the small model leaves Qwen unchanged. The local results below do not establish parity with GPT 6.3 Astra Ultra. That comparison would require both models to take the same evaluation under comparable conditions.

## Use the coding assistant

From this directory, start the local server with project search enabled.

```sh
cargo run --release --locked -- dashboard --workspace .
```

Open the [coding assistant](http://127.0.0.1:7878/#assistant) and try asking “What does `rewind` do in `src/qwen/mod.rs`?” Then ask “Which two vectors does it truncate inside the loop?” You can also paste a snippet or attach a UTF-8 `.rs` file up to 32 KiB. Answers stream as they are generated. Browser conversations stay in memory for up to 32 turns, subject to the model's context window. Reloading or selecting **New chat** clears the conversation.

For terminal use, run one of these after building the release binary.

```sh
target/release/powersale assist
target/release/powersale assist "What does rewind do in src/qwen/mod.rs?" --workspace .
target/release/powersale assist "Which modules are exported?" --file src/lib.rs
printf 'Explain why the compiler rejects this.\nfn f() -> u8 { 256 }\n' | target/release/powersale assist -
cargo check --message-format=json | target/release/powersale diagnose
```

- **Interactive mode** starts when you omit the question. Use `/file src/lib.rs` to pin the beginning of a source file (up to 8 KiB), `/auto` to resume search, `/reset` to clear history and the pin, or `/quit` to leave. Use `--tokens` to change the default 768-token response limit.
- **Compiler help** reads Cargo JSON or `rustc --error-format=json` diagnostics from standard input. It selects the first error with a source location, falling back to a warning. It shows the original diagnostic and asks the model for a minimal fix. Only run Cargo on a project you trust. The assistant itself never launches a project build, edits source files or executes suggested code.
- **Project search** uses the current directory by default in the terminal. The dashboard requires an explicit `--workspace DIR`. Mention a Rust identifier, filename or location like `src/lib.rs:12` to help it find relevant code. PowerSale selects about 2,200 bytes of excerpts from `.rs` files and `Cargo.toml` and reports their paths and starting lines. It can miss relevant source, especially in a large workspace.
- **Privacy settings** depend on which workspace you open. Search skips symlinks, hidden paths, common generated directories and likely credentials. It reads at most 1,024 files, 512 KiB each and 16 MiB in total. Secret detection is heuristic. Attachments are included as supplied. Other local users and processes can access the loopback server. Omit `--workspace` on the dashboard to disable project search.

## Benchmark dashboard

```sh
cargo run --release --locked -- dashboard
```

Open [the local dashboard](http://127.0.0.1:7878/). Use `--port 8080` to change the port. Stop the server with Ctrl+C.

- **Benchmarks** shows the selected run's final pass rate, decoding speed, generated tokens and duration. Select an outcome to filter the table. Open any bar or task row to inspect the model's code, errors and assertions for each attempt.
- **Debug in assistant** copies a failed attempt and its diagnostic into an editable draft on the live server. You decide when to send it. Debugging leaves the benchmark score unchanged. Recent runs also expose the exact **Benchmark prompt**.
- **Run benchmark** offers all 30 tasks, the original 10 (Core), or the 20 additions (Extra). You can give failed tasks a second attempt. This requires the Qwen checkpoint and `rustc`. Results appear automatically on completion. The server accepts one benchmark at a time.
- **Task results** shows the scores for each group. Select Core, Algorithms or Practical to narrow the table, then filter by outcome or search by function name. The arrows on the token chart reveal more tasks.
- **Training** tracks the small model's held-out accuracy, loss, settings and examples from `powersale demo`. The log-scale loss plot uses positive observations only.
- **Run history** lists completed runs. Open one to review it. **Export** downloads the current run as JSON, or all runs from the history page.

The dashboard includes the original measured coding and training runs from `data/baseline-*.json`. Each completed built-in coding benchmark and demo adds a timestamped record to `runs/history/` in the current working directory. Records include generated code and diagnostics. Raw-file training and custom short-answer cases stay separate. The server binds only to the local loopback interface.

For an interactive snapshot that opens without the server or weights, use

```sh
cargo run --release --locked -- dashboard --out runs/dashboard.html
```

The file embeds the results available at export time. Re-export it to include later runs. Chat and starting benchmarks require the live dashboard. The server handles one model request at a time.

## Try it

Tested with Rust 1.94 on Apple Silicon. Use a release build for practical CPU speeds.

```sh
cargo build --release --locked
target/release/powersale chat "Implement fn is_even(n: i32) -> bool in Rust. Output only the function."
target/release/powersale bench --attempts 2
```

Chat accepts a single prompt. Use `-` to read a multiline prompt from standard input. The answer streams to standard output and timings go to standard error. Review and test answers independently. For example, in a separate trial the model wrote a vowel counter with an incorrect test expecting two vowels in “Rust”.

```sh
printf 'Explain the ownership issue here and fix it.\nfn f(s: String) { let t = s; println!("{s}"); }\n' |
  target/release/powersale chat - --tokens 256
```

The chat model already exists in this workspace's local Ollama cache. The loader checks `--model FILE`, then `QWEN_GGUF`, then the Ollama manifest for `hf.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M` under `$OLLAMA_MODELS` or `~/.ollama/models`. On another machine, point it at a compatible GGUF file. Weights are separate from this repository. The Rust program reads the weights directly, without starting Ollama, making API calls or downloading a model.

```sh
target/release/powersale chat "Explain Rust lifetimes" --model /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

Default generation uses greedy decoding. For sampling, add `--temperature 0.7 --top-k 40 --seed 42`. The chat limit defaults to 512 output tokens. The maximum combined context is 32,768 tokens. The Rust runtime processes up to eight prompt tokens together, reuses a shared prefix when possible and generates answers one token at a time.

## Train from scratch

The demo needs no external weights or dataset.

```sh
target/release/powersale demo
printf '// Max of a and l\n' | target/release/powersale generate - \
  --checkpoint runs/demo.ckpt --stop-at-newline true
```

The expected completion is `a.max(l)`. The demo generates comments for Sum, Max and Min with two distinct, single-letter identifiers. Only the response bytes contribute to the training loss. Both orders of each pair stay in the same split. The model sees 1,770 training examples and is scored by exact greedy completion, including the trailing newline, on 180 examples with 30 held-out pairs.

To train on a file of your own, replace the Rust source paths in this example.

```sh
target/release/powersale train --input src/tiny.rs --save runs/rust.ckpt --steps 1000
target/release/powersale eval --checkpoint runs/rust.ckpt --input src/tiny/math.rs
target/release/powersale generate 'fn ' --checkpoint runs/rust.ckpt --tokens 80
```

The trainer samples windows from the first 90% of the file and reserves the final 10% for validation. Eval scores the entire supplied file in consecutive windows, counting each target byte once. For an independent test, supply a separate file. Short runs on a single file can mimic formatting and still produce invalid Rust. Checkpoints store dimensions and FP32 weights. They omit optimizer state. Training creates a fresh model and replaces the selected output file.

Run `target/release/powersale --help` for architecture, learning rate, sampling and batch options.

## Coding benchmark

The default coding benchmark covers 30 Rust functions with 237 compile-time assertions. Each function earns one point if its answer passes all its assertions. A second attempt is optional. Only failed tasks receive one. The command line defaults to a single attempt and the dashboard defaults to two.

| Suite | Tasks | Scored assertions | Separate audit inputs |
| --- | ---: | ---: | ---: |
| `core` | 10 | 49 | 321 |
| `extra` | 20 | 188 | 1,626 |
| `all` | 30 | 237 | 1,947 |

```sh
target/release/powersale bench --suite core --attempts 2
target/release/powersale bench --suite extra --attempts 2
target/release/powersale bench --suite all --attempts 2
```

Use **Core** to compare results with older runs. **Extra** includes ten [algorithm tasks](src/coding/algorithms.rs) such as floor division, bit reversal, integer square roots and binomial coefficients, and ten [practical tasks](src/coding/practical.rs) such as pagination, meeting overlaps, clock arithmetic, billing, retries and buffer bounds. Both groups were added after the prompts were fixed. The benchmark never includes the reference implementations or assertions in the model prompts. The tests check that each reference implementation passes and that audit inputs are distinct from scored inputs.

## Local results

The [first combined run](data/baseline-coding-all.json) finished in 191.03 seconds excluding model loading. It averaged 38.26 generated tokens/s after each first token.

| Group | First attempt | Within two attempts |
| --- | ---: | ---: |
| Core | 8/10 | 9/10 |
| Algorithms | 2/10 | 4/10 |
| Practical | 1/10 | 1/10 |
| **All** | **11/30** | **14/30** |

All 14 passing functions also passed their additional audit inputs. The audit alone accepted one more function, `power_of_two`, which overflowed on a scored input. The original failure stands. Other failures included negative clock offsets, meeting endpoints, unsupported syntax and a verification timeout.

### Earlier Core runs

The [original](data/baseline-coding.json) and [revised](data/baseline-coding-v2.json) runs used the same local Qwen checkpoint, ten functions, checks, 256-token limit and two-attempt budget. The changes were general prompting instructions and batched prompt processing. Qwen's weights stayed the same.

| Release run on this Mac | First attempt | Within two attempts | Total time excluding model load | Tokens/s after each first token |
| --- | --- | --- | --- | --- |
| Original | 6/10 | 8/10 | 27.61 s | 53.20 |
| Revised | 8/10 | 9/10 | 25.49 s | 52.12 |

The ten [Core tasks](src/coding.rs) cover parity, absolute difference, clamping, summation, leap years, greatest common divisor, Fibonacci, digit sum, median and primality. The revised first attempt took 18.02 seconds. A retry fixed Fibonacci. Median still failed for equal inputs. The prompts were developed on these tasks. This is a small check of function generation and gives little evidence about performance on unfamiliar projects. Timing varies with CPU load and build flags.

The separate trainable model has 116,736 parameters. It achieved 180/180 exact completions on three expression templates after 2,000 updates.

Each task gives Qwen a signature and a requirement. The optional retry changes the general instructions and supplies no test cases or compiler output. The [verifier](src/verify.rs) accepts a restricted subset of Rust for scalar `const fn` bodies. It uses `rustc` to evaluate four to ten built-in assertions per task at compile time. It never runs a generated executable. Unsupported syntax, compiler errors, failed assertions and timeouts count as failures. Passing the examples does not prove correctness for all inputs.

The [additional audit](src/audit.rs) checks the last saved answer for each function against new inputs for its suite. It never generates a new answer or changes the run's score. The audit returns a nonzero exit status if any function fails. In the revised Core run below, nine functions passed and `median` failed. Use a different JSON file from `runs/history` to audit any other run.

```sh
POWERSALE_AUDIT=data/baseline-coding-v2.json cargo test --release --locked --bin powersale audit_saved -- --ignored --nocapture
POWERSALE_AUDIT=data/baseline-coding-all.json cargo test --release --locked --bin powersale audit_saved -- --ignored --nocapture
```

For a separate short-answer check, run `target/release/powersale bench --cases data/short-answers.tsv`. Each line contains an expected answer, one tab and a prompt. Comparison ignores case, surrounding whitespace and final periods, question marks and exclamation points.

## Implementation and tests

- [Trainable transformer](src/tiny.rs) — tied byte embeddings, learned positions, causal multi-head attention, pre-RMSNorm, SiLU feed-forward layers and explicit backpropagation. The demo uses two layers, width 64, four heads and a 32-byte context. Matrix products use Accelerate on macOS and a Rust fallback elsewhere.
- [Training](src/train.rs) — AdamW, gradient clipping, warmup, cosine decay and separate validation. The small model is capped at 20 million parameters.
- [Qwen inference](src/qwen/mod.rs) — byte-level BPE, ChatML, grouped-query attention, rotary positions, a key/value cache and SwiGLU. The quantized kernels use ARM dot-product instructions and 8-bit activations when compiled with AArch64 dot-product support. The portable path uses floating-point activations. Numerical differences can affect output.

```sh
cargo fmt --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
# Run the integration test when the Qwen weights are available.
cargo test --release --locked --lib qwen::tests::local_checkpoint -- --ignored
```

Tests cover finite-difference gradients, attention causality, prompt masking, held-out pair separation, optimizer updates, checkpoint round trips, packed-weight arithmetic, tokenization and Rust verification.

Dashboard tests cover saved runs, HTML embedding, local request checks and job state. With Playwright and Chrome installed, `node tests/dashboard.cjs` exercises the live dashboard and `runs/dashboard.html` at desktop and mobile widths. Set `RUN_BENCHMARK=1` to run a real evaluation, check automatic refresh and try the live assistant with an attachment, follow-up and project question. Run the server with `--workspace .` in this project to exercise source lookup.
