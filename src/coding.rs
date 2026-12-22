//! Small, local Rust synthesis check. Only the signature and task enter the prompt.
//! The trusted assertions are checked by rustc during constant evaluation.
use crate::{records, verify};
use anyhow::{Result, bail};
use powersale::{qwen::Model, sample::Sampler};
use serde_json::json;
use std::time::{Duration, Instant};

mod algorithms;
mod practical;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Suite {
    Core,
    Extra,
    All,
}

impl std::str::FromStr for Suite {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "core" => Self::Core,
            "extra" => Self::Extra,
            "all" => Self::All,
            _ => bail!("Expected core, extra or all"),
        })
    }
}

impl Suite {
    pub fn name(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Extra => "extra",
            Self::All => "all",
        }
    }

    fn tasks(self) -> Vec<&'static Task> {
        let mut tasks = Vec::new();
        if self != Self::Extra {
            tasks.extend(CORE);
        }
        if self != Self::Core {
            tasks.extend(algorithms::TASKS);
            tasks.extend(practical::TASKS);
        }
        tasks
    }
}

struct Task {
    sig: &'static str,
    requirement: &'static str,
    assertions: &'static [&'static str],
}

impl Task {
    fn name(&self) -> &'static str {
        self.sig
            .trim_start_matches("const fn ")
            .split_once('(')
            .unwrap()
            .0
    }
}

/// Classify saved results by identifier so filtering works across run versions.
pub fn groups() -> serde_json::Value {
    let names = |tasks: &[Task]| tasks.iter().map(Task::name).collect::<Vec<_>>();
    json!({
        "Core": names(CORE),
        "Algorithms": names(algorithms::TASKS),
        "Practical": names(practical::TASKS),
    })
}

const CORE: &[Task] = &[
    Task {
        sig: "const fn is_even(n: i32) -> bool",
        requirement: "Return true if n is even, false otherwise.",
        assertions: &[
            "is_even(0)",
            "is_even(-16)",
            "!is_even(-7)",
            "!is_even(3)",
            "is_even(32)",
        ],
    },
    Task {
        sig: "const fn abs_diff(a: i32, b: i32) -> i32",
        requirement: "Return the absolute difference of a and b. Both inputs are between -1000 and 1000.",
        assertions: &[
            "abs_diff(3, 7) == 4",
            "abs_diff(-2, -10) == 8",
            "abs_diff(2, 2) == 0",
            "abs_diff(-3, 8) == 11",
        ],
    },
    Task {
        sig: "const fn clamp(n: i32, low: i32, high: i32) -> i32",
        requirement: "Clamp n to the inclusive interval [low, high]. Assume low <= high.",
        assertions: &[
            "clamp(-7, 0, 5) == 0",
            "clamp(9, 1, 6) == 6",
            "clamp(3, 0, 5) == 3",
            "clamp(0, -4, -4) == -4",
        ],
    },
    Task {
        sig: "const fn sum_to(n: u32) -> u32",
        requirement: "Sum all integers from 1 to n inclusive. Return zero for n = 0. Assume n <= 1000.",
        assertions: &[
            "sum_to(0) == 0",
            "sum_to(1) == 1",
            "sum_to(12) == 78",
            "sum_to(1000) == 500500",
        ],
    },
    Task {
        sig: "const fn leap_year(year: u32) -> bool",
        requirement: "Return true for Gregorian leap years and false otherwise.",
        assertions: &[
            "leap_year(2024)",
            "!leap_year(1999)",
            "!leap_year(1900)",
            "leap_year(2000)",
            "!leap_year(2100)",
        ],
    },
    Task {
        sig: "const fn gcd(a: u32, b: u32) -> u32",
        requirement: "Return the greatest common divisor. If both inputs are zero, return zero.",
        assertions: &[
            "gcd(48, 18) == 6",
            "gcd(0, 0) == 0",
            "gcd(0, 7) == 7",
            "gcd(13, 7) == 1",
            "gcd(12, 0) == 12",
        ],
    },
    Task {
        sig: "const fn fib(n: u32) -> u32",
        requirement: "Return Fibonacci number n. F(0) = 0, F(1) = 1. Use an iterative algorithm for n <= 30.",
        assertions: &[
            "fib(0) == 0",
            "fib(1) == 1",
            "fib(2) == 1",
            "fib(8) == 21",
            "fib(20) == 6765",
        ],
    },
    Task {
        sig: "const fn digit_sum(n: u32) -> u32",
        requirement: "Return the sum of the base-10 digits of n.",
        assertions: &[
            "digit_sum(0) == 0",
            "digit_sum(105) == 6",
            "digit_sum(9999) == 36",
            "digit_sum(42) == 6",
        ],
    },
    Task {
        sig: "const fn median(a: i32, b: i32, c: i32) -> i32",
        requirement: "Return the middle value of the three integers in sorted order. Inputs can be equal.",
        assertions: &[
            "median(2, 1, 3) == 2",
            "median(1, 3, 2) == 2",
            "median(-7, 0, -7) == -7",
            "median(5, 2, 2) == 2",
            "median(4, 4, 4) == 4",
            "median(8, -1, -7) == -1",
        ],
    },
    Task {
        sig: "const fn is_prime(n: u32) -> bool",
        requirement: "Return whether n is a prime number. Inputs are between 0 and 10000 inclusive.",
        assertions: &[
            "!is_prime(0)",
            "!is_prime(1)",
            "is_prime(2)",
            "is_prime(97)",
            "!is_prime(49)",
            "!is_prime(111)",
            "!is_prime(10000)",
        ],
    },
];

// Both prompts are shared by every task. The fallback uses an unfinished
// function declaration as a completion cue. Neither sees the assertions.
fn prompt(task: &Task, round: usize) -> String {
    let Task {
        sig, requirement, ..
    } = task;
    if round == 0 {
        format!(
            "You are a Rust programmer. Write only the requested stable Rust const fn. Keep the exact signature. Use simple scalar arithmetic, comparisons and if/else expressions. No arrays, sorting methods, collections, function calls, macros, iterators or for loops. If iteration is necessary, use a while loop with a separate mutable index starting at zero. Never modify an argument. Think through edge cases before writing the code.\n\n{requirement}\n{sig}"
        )
    } else {
        format!(
            "Fill in this Rust code for a stable const fn. Answer with the complete function only. Use a simple efficient algorithm. Keep all data in integer variables. Prefer direct comparisons and if-else. For iteration, use an explicit mutable counter and a while loop. No arrays or library functions. Do not assign to arguments.\n\n// {requirement}\n{sig} {{"
        )
    }
}

pub fn run(model: &mut Model, limit: usize, attempts: usize, suite: Suite) -> Result<()> {
    let tasks = suite.tasks();
    println!("Rust {} suite · {} tasks", suite.name(), tasks.len());
    let start = Instant::now();
    let mut sampler = Sampler::new(42, 0., 1)?;
    let mut passed = vec![false; tasks.len()];
    let mut answers = vec![Vec::new(); tasks.len()];
    let mut rounds = Vec::new();
    let mut seconds = 0.;
    let mut count = 0;
    let mut decoding = Duration::ZERO;
    for round in 0..attempts {
        for (index, task) in tasks.iter().enumerate() {
            if passed[index] {
                continue;
            }
            let prompt = prompt(task, round);
            let started = Instant::now();
            let a = model.answer(&prompt, limit, &mut sampler, |_| Ok(()))?;
            let elapsed = started.elapsed().as_secs_f64();
            count += a.output_tokens.saturating_sub(1);
            decoding += a.decode_time;
            let error = verify::check(task.sig, task.assertions, &a.text)?.err();
            passed[index] = error.is_none();
            answers[index].push(json!({
                "passed": passed[index], "prompt":prompt,
                "tokens": a.output_tokens,
                "promptTokens": a.input_tokens,
                "reused": a.reused,
                "code": a.text,
                "error": error,
                "firstToken": a.first_token.as_secs_f64(),
                "decodeSeconds": a.decode_time.as_secs_f64(),
                "seconds": elapsed,
            }));
            let verdict = match error {
                None => "pass".to_owned(),
                Some(reason) => format!("fail ({reason})"),
            };
            println!(
                "{:2} {verdict}  {}  [{} checks, {} tokens]",
                index + 1,
                task.sig,
                task.assertions.len(),
                a.output_tokens
            );
            println!("{}\n", a.text);
        }
        let correct = passed.iter().filter(|&&ok| ok).count();
        seconds = start.elapsed().as_secs_f64();
        rounds.push(json!({"passed": correct, "seconds": seconds}));
        println!(
            "{}/{} Rust tasks passed {} in {:.2}s (excluding model load)",
            correct,
            tasks.len(),
            if round == 0 {
                "on first attempt"
            } else {
                "within two attempts"
            },
            seconds
        );
        if suite == Suite::All {
            let (core, extra) = passed.split_at(CORE.len());
            println!(
                "Core {}/{} · Extra {}/{}",
                core.iter().filter(|&&p| p).count(),
                core.len(),
                extra.iter().filter(|&&p| p).count(),
                extra.len()
            );
        }
        if passed.iter().all(|&v| v) {
            break;
        }
    }
    let tps = (count > 0 && !decoding.is_zero()).then(|| count as f64 / decoding.as_secs_f64());
    if let Some(rate) = tps {
        println!("{rate:.2} generated tokens/s after each first token");
    }
    let tasks: Vec<_> = tasks
        .into_iter()
        .zip(answers)
        .map(|(task, attempts)| {
            json!({
                "name": task.name(), "signature": task.sig, "requirement": task.requirement,
                "checks": task.assertions.len(), "assertions": task.assertions,
                "attempts": attempts,
            })
        })
        .collect();
    records::record(json!({
        "kind": "coding", "suite": suite.name(), "model": "Qwen2.5-1.5B-Instruct",
        "promptVersion": 2, "tokenLimit": limit, "maxAttempts": attempts,
        "seconds": seconds, "tps": tps, "rounds": rounds, "tasks": tasks,
    }));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn suites_are_disjoint_and_keep_the_original_benchmark_intact() {
        let original: serde_json::Value =
            serde_json::from_str(include_str!("../data/baseline-coding-v2.json")).unwrap();
        let core = Suite::Core.tasks();
        let extra = Suite::Extra.tasks();
        let all = Suite::All.tasks();
        assert_eq!((core.len(), extra.len(), all.len()), (10, 20, 30));
        let mut names = HashSet::new();
        for (task, selected) in all.iter().zip(core.iter().chain(&extra)) {
            assert_eq!(task.sig, selected.sig);
            assert!(names.insert(task.sig.split_once('(').unwrap().0));
            let mut checks = HashSet::new();
            for case in task.assertions {
                assert!(checks.insert(case), "Duplicate check {case}");
                for round in 0..2 {
                    assert!(!prompt(task, round).contains(case));
                }
            }
        }
        for (task, saved) in core.iter().zip(original["tasks"].as_array().unwrap()) {
            assert_eq!(task.sig, saved["signature"]);
            assert_eq!(task.requirement, saved["requirement"]);
            assert_eq!(json!(task.assertions), saved["assertions"]);
            for (round, answer) in saved["attempts"].as_array().unwrap().iter().enumerate() {
                assert_eq!(prompt(task, round), answer["prompt"]);
            }
        }
    }

    #[test]
    fn expanded_record_matches_the_tasks_and_retry_policy() {
        let run: serde_json::Value =
            serde_json::from_str(include_str!("../data/baseline-coding-all.json")).unwrap();
        assert_eq!(run["suite"], "all");
        let tasks = Suite::All.tasks();
        let recorded = run["tasks"].as_array().unwrap();
        assert_eq!(tasks.len(), recorded.len());
        let mut totals = [0, 0];
        for (task, row) in tasks.iter().zip(recorded) {
            assert_eq!(row["name"], task.name());
            assert_eq!(row["signature"], task.sig);
            assert_eq!(row["assertions"], json!(task.assertions));
            let attempts = row["attempts"].as_array().unwrap();
            let first = attempts[0]["passed"].as_bool().unwrap();
            assert_eq!(attempts.len(), if first { 1 } else { 2 });
            for (round, answer) in attempts.iter().enumerate() {
                assert_eq!(answer["prompt"], prompt(task, round));
                assert_eq!(answer["passed"], answer["error"].is_null());
            }
            totals[0] += usize::from(first);
            totals[1] += usize::from(attempts.last().unwrap()["passed"].as_bool().unwrap());
        }
        for (round, count) in totals.iter().enumerate() {
            assert_eq!(run["rounds"][round]["passed"], *count);
        }
    }

    #[test]
    fn audit_cases_are_distinct_from_benchmark_inputs() {
        let mut inputs = HashSet::new();
        for suite in [Suite::Core, Suite::Extra] {
            let tasks = suite.tasks();
            let audit = crate::audit::checks_for(suite);
            assert_eq!(tasks.len(), audit.len());
            println!(
                "{}: {} benchmark assertions, {} audit inputs",
                suite.name(),
                tasks
                    .iter()
                    .map(|task| task.assertions.len())
                    .sum::<usize>(),
                audit.iter().map(|(_, cases)| cases.len()).sum::<usize>()
            );
            for (task, (sig, cases)) in tasks.iter().zip(audit) {
                assert_eq!(task.sig, sig);
                assert!(!cases.is_empty());
                for check in task
                    .assertions
                    .iter()
                    .copied()
                    .chain(cases.iter().map(String::as_str))
                {
                    let call = check
                        .trim_start_matches('!')
                        .split_once(')')
                        .unwrap()
                        .0
                        .replace(' ', "");
                    assert!(inputs.insert(call), "Duplicate case {check}");
                }
            }
        }
    }

    #[test]
    fn all_new_cases_pass_with_reference_solutions() -> Result<()> {
        let audit = crate::audit::checks_for(Suite::Extra);
        for (tasks, solutions) in [
            (algorithms::TASKS, algorithms::SOLUTIONS),
            (practical::TASKS, practical::SOLUTIONS),
        ] {
            assert_eq!(tasks.len(), solutions.len());
            for (task, body) in tasks.iter().zip(solutions) {
                assert!(task.assertions.len() >= 7);
                if let Err(error) = verify::check(task.sig, task.assertions, body)? {
                    panic!("{} failed its reference checks\n{error}", task.sig);
                }
                let (_, cases) = audit.iter().find(|(sig, _)| *sig == task.sig).unwrap();
                let assertions: Vec<_> = cases.iter().map(String::as_str).collect();
                if let Err(error) = verify::check(task.sig, &assertions, body)? {
                    panic!("{} failed the independent audit\n{error}", task.sig);
                }
            }
        }
        Ok(())
    }
}
