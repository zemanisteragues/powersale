//! Check a small scalar Rust subset against trusted, built-in const assertions.
//! Generated code never runs as a native program. This is not a sandbox for
//! general Rust code or user-supplied signatures and assertions.

use anyhow::{Context, Result, ensure};
use regex::Regex;
use std::{
    io::{self, Read, Write},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

type Verdict<T = ()> = Result<T, String>;

fn body(signature: &str, answer: &str) -> Verdict<String> {
    if answer.len() > 4096 {
        return Err("answer too long".into());
    }
    let code = match answer.split_once("```") {
        None => answer,
        Some((_, fenced)) => {
            let (block, tail) = fenced.split_once("```").ok_or("missing closing fence")?;
            let (lang, code) = block.split_once('\n').ok_or("empty code fence")?;
            if tail.contains("```") || !matches!(lang.trim(), "rust" | "rs" | "") {
                return Err("expected a single Rust code block".into());
            }
            code
        }
    };
    // No string literals are accepted, so a line comment can be removed
    // before tokenization without interpreting strings or their escapes.
    let code = code
        .lines()
        .map(|s| s.split_once("//").map_or(s, |(before, _)| before))
        .collect::<Vec<_>>()
        .join("\n");
    if !code.is_ascii() || code.contains("/*") || code.contains("::") {
        return Err("expected ASCII scalar code without block comments or paths".into());
    }

    // Match every non-space character. Reconstruct source only from validated
    // tokens so the compiler sees the same delimiters as this filter.
    let lex = Regex::new(r"\w+|->|[!+*/%&|^=<>-]=|&&|\|\||<<|>>|\S").unwrap();
    let sig: Vec<_> = lex.find_iter(signature).map(|m| m.as_str()).collect();
    let tokens: Vec<_> = lex.find_iter(&code).map(|m| m.as_str()).collect();
    let mut body = tokens.as_slice();
    if matches!(body.first(), Some(&("pub" | "const" | "fn"))) {
        body = body.strip_prefix(&["pub"]).unwrap_or(body);
        body = body.strip_prefix(&["const"]).unwrap_or(body);
        body = body
            .strip_prefix(sig.strip_prefix(&["const"]).unwrap_or(&sig))
            .and_then(|t| t.strip_prefix(&["{"]))
            .and_then(|t| t.strip_suffix(&["}"]))
            .ok_or("function must match the requested signature exactly")?;
    }
    if body.is_empty() || body.len() > 512 {
        return Err("expected a short, nonempty function body".into());
    }

    let mut names: Vec<_> = sig
        .windows(2)
        .filter(|p| p[1] == ":")
        .map(|p| p[0])
        .collect();
    let mut stack = Vec::new();
    let mut binding = false;
    for (i, &t) in body.iter().enumerate() {
        let prev = &body[..i];
        match t {
            "(" => stack.push(")"),
            "{" => stack.push("}"),
            ")" | "}" if stack.pop() == Some(t) => {}
            "let" => binding = true,
            "=" | ";" => binding = false,
            "mut" | "return" | "if" | "else" | "while" | "loop" | "break" | "continue" | "true"
            | "false" | "as" | "bool" | "u8" | "u16" | "u32" | "u64" | "u128" | "usize" | "i8"
            | "i16" | "i32" | "i64" | "i128" | "isize" | "," | ":" | "==" | "!=" | "<" | ">"
            | "<=" | ">=" | "&&" | "||" | "+" | "-" | "*" | "/" | "%" | "+=" | "-=" | "*="
            | "/=" | "%=" | "&" | "|" | "^" | "&=" | "|=" | "^=" | "<<" | ">>" | "." => {}
            "abs" | "signum" | "pow" | "count_ones" | "unsigned_abs" | "wrapping_add"
            | "wrapping_sub" | "wrapping_mul" | "saturating_add" | "saturating_sub"
            | "saturating_mul" | "min" | "max"
                if prev.ends_with(&["."]) => {}
            _ if t.as_bytes()[0].is_ascii_digit() || names.contains(&t) => {}
            // Keep item declarations, imports and unsafe syntax out even if
            // the proposed local name is itself a reserved word.
            "fn" | "mod" | "extern" | "use" | "unsafe" | "pub" | "const" | "static" | "type"
            | "struct" | "enum" | "union" | "impl" | "trait" | "macro" | "async" => {
                return Err(format!("unsupported keyword {t}"));
            }
            _ if binding && (t.as_bytes()[0].is_ascii_alphabetic() || t.starts_with('_')) => {
                names.push(t)
            }
            _ => return Err(format!("unsupported token {:?}", t.get(..32).unwrap_or(t))),
        }
        if stack.len() > 24 {
            return Err("too much nesting".into());
        }
    }
    if !stack.is_empty() {
        return Err("unclosed delimiter".into());
    }
    Ok(body.join(" "))
}

pub(crate) fn check(signature: &str, assertions: &[&str], answer: &str) -> Result<Verdict> {
    ensure!(!assertions.is_empty(), "missing const assertions");
    let body = match body(signature, answer) {
        Ok(s) => s,
        Err(message) => return Ok(Err(message)),
    };
    let mut source = format!("#![no_std]\n{signature} {{ {body} }}\n");
    for expr in assertions {
        source.push_str(&format!("const _: () = assert!({expr});\n"));
    }

    let mut compiler = Command::new("rustc")
        .args([
            "--edition=2021",
            "--crate-type=lib",
            "--emit=metadata=-",
            "--error-format=short",
            "-Awarnings",
            "-Funsafe_code",
            "-Flong_running_const_eval",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("rustc is required for verification")?;
    compiler
        .stdin
        .take()
        .unwrap()
        .write_all(source.as_bytes())?;
    // Drain diagnostics concurrently so a full pipe cannot stall compilation.
    let mut stderr = compiler.stderr.take().unwrap();
    let errors = thread::spawn(move || -> io::Result<_> {
        let mut bytes = Vec::new();
        stderr.by_ref().take(1024).read_to_end(&mut bytes)?;
        io::copy(&mut stderr, &mut io::sink())?;
        Ok(String::from_utf8_lossy(&bytes).trim().to_owned())
    });
    let start = Instant::now();
    let status = loop {
        if let Some(status) = compiler.try_wait()? {
            break status;
        }
        if start.elapsed() >= Duration::from_secs(5) {
            compiler.kill()?;
            compiler.wait()?;
            return Ok(Err("verification timed out".into()));
        }
        thread::sleep(Duration::from_millis(10));
    };
    let diagnostic = errors.join().unwrap()?;
    Ok(if status.success() {
        Ok(())
    } else {
        Err(diagnostic)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const SIG: &str = "const fn max2(a: i32, b: i32) -> i32";
    const TESTS: &[&str] = &["max2(-3, 2) == 2", "max2(7, 3) == 7"];

    #[test]
    fn checks_const_results_and_types() {
        for answer in [
            "if a > b { a } else { b }",
            "let (x, y) = (a, b); if x > y { x } else { y }",
            "{ let mut n = a; // initial value\n if b > n { n = b; } n }",
            "Here it is.\n```rust\npub const fn max2(a:i32,b:i32)->i32 { if b >= a {b} else {a} }\n```",
        ] {
            check(SIG, TESTS, answer).unwrap().unwrap();
        }
        for answer in ["a", "b", "a > b", "return 1 / 0;"] {
            assert!(check(SIG, TESTS, answer).unwrap().is_err());
        }
        check(
            "const fn sum(n:u32)->u32",
            &["sum(5)==15"],
            "let mut i = 0; let mut s = 0; while i < n { i += 1; s += i; } s",
        )
        .unwrap()
        .unwrap();
    }

    #[test]
    fn rejects_before_invoking_rustc() {
        for answer in [
            "fn other(a:i32,b:i32)->i32 { a }",
            "fn max2(x:i32,b:i32)->i32 { x }",
            "fn max2(a:i32,b:i32)->u32 { a }",
            "a } fn other() {",
            "unsafe { a }",
            "include!(\"x\")",
            "panic!()",
            "#[path=\"x\"] mod x;",
            "extern crate std;",
            "let mod = 1; mod x;",
            "std::fs::read(a)",
            "a /* } */",
            "a // ignored\nunsafe { a }",
            "a } { b",
            "max2(a,b)",
            "a[0]",
            "a as *const i32",
            "",
            &"a".repeat(4097),
        ] {
            assert!(body(SIG, answer).is_err(), "{answer}");
        }
    }
}
