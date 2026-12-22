//! Extra checks for the final answers of a completed coding run.
//! This test-only suite is independent of generation, retries and scoring.
use crate::{coding::Suite, verify};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{env, fs};
mod algorithms;
mod practical;

// Only these trusted signatures and locally computed expectations enter rustc.
// The saved JSON supplies candidate code, never assertions or a pass/fail oracle.
pub(crate) fn checks_for(suite: Suite) -> Vec<(&'static str, Vec<String>)> {
    let mut checks = Vec::new();
    if suite != Suite::Extra {
        checks.extend(core_checks());
    }
    if suite != Suite::Core {
        checks.extend(algorithms::checks());
        checks.extend(practical::checks());
    }
    checks
}

fn core_checks() -> Vec<(&'static str, Vec<String>)> {
    let mut differences = Vec::new();
    for a in [-1000_i32, -1, 0, 1, 1000] {
        for b in [-1000, -1, 0, 1, 1000] {
            differences.push(format!("abs_diff({a},{b}) == {}", a.abs_diff(b)));
        }
    }

    let mut clamps = Vec::new();
    let mut medians = Vec::new();
    let levels = [i32::MIN, -1, 0, 1, i32::MAX];
    for a in levels {
        for b in levels {
            for c in levels {
                let mut sorted = [a, b, c];
                sorted.sort_unstable();
                medians.push(format!("median({a},{b},{c}) == {}", sorted[1]));
                // Keep distances small for implementations that adjust by one.
                if b <= c && a.abs_diff(a.clamp(b, c)) <= 2 {
                    clamps.push(format!("clamp({a},{b},{c}) == {}", a.clamp(b, c)));
                }
            }
        }
    }
    for (n, lo, hi) in [(-999_i32, 10, 20), (1000, -8, 0), (33, 10, 90), (-91, 7, 7)] {
        clamps.push(format!("clamp({n},{lo},{hi}) == {}", n.clamp(lo, hi)));
    }

    let mut gcds = Vec::new();
    for (a, b) in [
        (0, 1),
        (1, 500),
        (42, 56),
        (81, 27),
        (121, 55),
        (144, 233),
        (18, 18),
        (65535, u32::MAX),
        (u32::MAX - 1, u32::MAX),
    ] {
        let (mut x, mut y) = (a, b);
        while y != 0 {
            (x, y) = (y, x % y);
        }
        gcds.push(format!("gcd({a},{b}) == {x}"));
        if a != b {
            gcds.push(format!("gcd({b},{a}) == {x}"));
        }
    }

    let mut fib = [0u32; 31];
    fib[1] = 1;
    for i in 2..=30 {
        fib[i] = fib[i - 1] + fib[i - 2];
    }

    vec![
        (
            "const fn is_even(n: i32) -> bool",
            [
                i32::MIN,
                i32::MIN + 1,
                -101,
                -22,
                -2,
                -1,
                1,
                2,
                4095,
                i32::MAX - 1,
                i32::MAX,
            ]
            .map(|n| format!("is_even({n}) == {}", n & 1 == 0))
            .into(),
        ),
        ("const fn abs_diff(a: i32, b: i32) -> i32", differences),
        ("const fn clamp(n: i32, low: i32, high: i32) -> i32", clamps),
        (
            "const fn sum_to(n: u32) -> u32",
            [
                2_u32, 3, 4, 11, 13, 31, 32, 63, 64, 127, 128, 255, 256, 511, 512, 997, 998, 999,
            ]
            .map(|n| format!("sum_to({n}) == {}", (1..=n).sum::<u32>()))
            .into(),
        ),
        (
            "const fn leap_year(year: u32) -> bool",
            [
                1600_u32,
                1696,
                1700,
                1800,
                1896,
                1904,
                1996,
                2001,
                2004,
                2023,
                2096,
                2200,
                2300,
                2400,
                4000,
                u32::MAX,
            ]
            .map(|year| {
                let leap = year.is_multiple_of(4)
                    && (!year.is_multiple_of(100) || year.is_multiple_of(400));
                format!("leap_year({year}) == {leap}")
            })
            .into(),
        ),
        ("const fn gcd(a: u32, b: u32) -> u32", gcds),
        (
            "const fn fib(n: u32) -> u32",
            (3..=30)
                .filter(|i| ![8, 20].contains(i))
                .map(|i| format!("fib({i}) == {}", fib[i]))
                .collect(),
        ),
        (
            "const fn digit_sum(n: u32) -> u32",
            [
                1_u32,
                9,
                10,
                101,
                9090,
                100_000,
                123_456_789,
                1_000_000_000,
                1 << 31,
                u32::MAX,
            ]
            .map(|n| {
                let sum: u32 = n.to_string().bytes().map(|b| u32::from(b - b'0')).sum();
                format!("digit_sum({n}) == {sum}")
            })
            .into(),
        ),
        ("const fn median(a: i32, b: i32, c: i32) -> i32", medians),
        (
            "const fn is_prime(n: u32) -> bool",
            [
                3_u32,
                4,
                5,
                6,
                7,
                8,
                9,
                11,
                15,
                25,
                31,
                121,
                127,
                561,
                997,
                1729,
                89 * 97,
                97 * 97,
                9973,
                9999,
            ]
            .map(|n| {
                let prime = (2..n).all(|d| !n.is_multiple_of(d));
                format!("is_prime({n}) == {prime}")
            })
            .into(),
        ),
    ]
}

#[test]
#[ignore = "set POWERSALE_AUDIT to a saved coding JSON to audit its final answers"]
fn audit_saved() -> Result<()> {
    let Some(file) = env::var_os("POWERSALE_AUDIT") else {
        eprintln!("Skipping audit. Set POWERSALE_AUDIT to the path of a saved coding run.");
        return Ok(());
    };
    let run: Value = serde_json::from_slice(&fs::read(file)?)?;
    let suite = run["suite"].as_str().unwrap_or("core").parse()?;
    let checks = checks_for(suite);
    let tasks = run["tasks"].as_array().context("Missing tasks")?;
    ensure!(
        run["kind"] == "coding" && tasks.len() == checks.len(),
        "Expected a complete coding run"
    );
    let mut failed = Vec::new();
    let mut total = 0;
    for (signature, cases) in checks {
        let answer = tasks
            .iter()
            .find(|t| t["signature"] == signature)
            .and_then(|t| t["attempts"].as_array()?.last()?["code"].as_str())
            .with_context(|| format!("Missing final answer for {signature}"))?;
        let assertions: Vec<_> = cases.iter().map(String::as_str).collect();
        total += assertions.len();
        let name = signature
            .split('(')
            .next()
            .unwrap()
            .trim_start_matches("const fn ");
        match verify::check(signature, &assertions, answer)? {
            Ok(()) => println!("pass {name} ({} cases)", assertions.len()),
            Err(error) => {
                failed.push(name);
                println!("fail {name} ({error})");
            }
        }
    }
    println!(
        "Extra audit: {}/{} functions passed ({total} cases defined)",
        tasks.len() - failed.len(),
        tasks.len()
    );
    ensure!(failed.is_empty(), "Failed audit: {failed:?}");
    Ok(())
}
