//! A bounded, read-only snapshot for local code questions. Lookups only use
//! names from the snapshot, never a filesystem path supplied by the prompt.
use anyhow::{Context, Result, ensure};
use regex::Regex;
use std::{
    cmp::Reverse,
    collections::HashSet,
    fs,
    io::Read,
    path::{Component, Path},
    sync::LazyLock,
};

const FILE_BYTES: usize = 512 * 1024;
const TOTAL_BYTES: usize = 16 * 1024 * 1024;
const FILE_COUNT: usize = 1024;

static SECRET: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)-----BEGIN [^\n]*PRIVATE KEY-----|",
        r#"(?:password|api[_-]?key|token|secret)\s*(?::\s*&(?:'static )?str\s*)?=\s*["'][^"']+|"#,
        r"https?://[^/\s]+:[^/\s]+@"
    ))
    .unwrap()
});
static DEFINITION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:(?:async|unsafe|const)\s+)*",
        r"(?:fn|struct|enum|type|trait|const|static|impl|mod|macro_rules!)\s+(\w+)"
    ))
    .unwrap()
});
static FILE_REF: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)((?:[\w.-]+/)*(?:[\w.-]+\.rs|Cargo\.toml))\b(?:[:#]L?(\d+))?").unwrap()
});
static SYMBOL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"`(\w+)`|::(\w+)|\b(\w+_\w+|\w*[a-z][A-Z]\w*|[A-Z]{2,}\b|\w+\(\))").unwrap()
});
static PROSE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"//[^\n]*|"(?:[^"\\]|\\.)*""#).unwrap());

struct Source {
    name: String,
    text: String,
}

pub struct Workspace(Vec<Source>);

impl Workspace {
    pub fn open(root: &Path) -> Result<Self> {
        ensure!(
            root.symlink_metadata()?.is_dir(),
            "Expected a project directory"
        );
        let root = root.canonicalize()?;
        let mut files = Vec::new();
        let mut remaining = TOTAL_BYTES;
        let mut pending = vec![root.clone()];
        let mut entries = 20_000;
        'walk: while let Some(dir) = pending.pop() {
            let children = match fs::read_dir(&dir) {
                Ok(iter) => iter,
                Err(e) if dir == root => return Err(e.into()),
                Err(_) => continue,
            };
            for entry in children.flatten() {
                if entries == 0 || files.len() == FILE_COUNT || remaining == 0 {
                    break 'walk;
                }
                entries -= 1;
                let path = entry.path();
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                let lower = name.to_ascii_lowercase();
                if name.starts_with('.')
                    || name.contains([':', '\\'])
                    || name.chars().any(char::is_control)
                    || matches!(
                        lower.as_str(),
                        "target"
                            | "node_modules"
                            | "vendor"
                            | "external"
                            | "third_party"
                            | "third-party"
                            | "out"
                            | "dist"
                            | "build"
                            | "generated"
                            | "gen"
                    )
                    || ["secret", "credential", "password", "private_key", "api_key"]
                        .iter()
                        .any(|s| lower.contains(s))
                {
                    continue;
                }
                let Ok(ty) = entry.file_type() else { continue };
                if ty.is_dir() {
                    if path.strip_prefix(&root)?.components().count() < 24 {
                        pending.push(path);
                    }
                    continue;
                }
                if !ty.is_file() || !(name == "Cargo.toml" || name.ends_with(".rs")) {
                    continue;
                }
                let limit = FILE_BYTES.min(remaining);
                if !entry.metadata().is_ok_and(|m| m.len() <= limit as u64) {
                    continue;
                }
                let mut text = String::new();
                let Ok(file) = fs::File::open(&path) else {
                    continue;
                };
                if file
                    .take(limit as u64 + 1)
                    .read_to_string(&mut text)
                    .is_err()
                    || text.len() > limit
                    || text.contains('\0')
                    || SECRET.is_match(&text)
                    || text
                        .lines()
                        .take(5)
                        .any(|s| s.contains("@generated") || s.contains("automatically generated"))
                {
                    continue;
                }
                remaining -= text.len();
                let name = path
                    .strip_prefix(&root)?
                    .to_string_lossy()
                    .replace('\\', "/");
                files.push(Source { name, text });
            }
        }
        files.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(Self(files))
    }

    pub fn file(&self, relative: &str, budget: usize) -> Result<String> {
        let path = Path::new(relative);
        ensure!(
            path.components()
                .all(|c| matches!(c, Component::Normal(_) | Component::CurDir)),
            "Expected a path relative to the project root"
        );
        let path = path.strip_prefix(".").unwrap_or(path);
        let file = self
            .0
            .iter()
            .find(|file| Path::new(&file.name) == path)
            .context("No eligible Rust source file at this path")?;
        Ok(excerpt(&file.name, 1, &file.text, budget))
    }

    pub fn context(&self, query: &str, budget: usize) -> String {
        let refs: Vec<_> = FILE_REF
            .captures_iter(query)
            .take(12)
            .map(|m| {
                (
                    m[1].trim_start_matches("./").to_ascii_lowercase(),
                    m.get(2).and_then(|n| n.as_str().parse::<usize>().ok()),
                )
            })
            .collect();
        let mut keys = terms(&FILE_REF.replace_all(query, " "));
        let local = [
            "our",
            "repo",
            "repository",
            "project",
            "codebase",
            "workspace",
            "defined",
        ]
        .iter()
        .any(|word| keys.contains(*word));
        let symbols: HashSet<_> = SYMBOL
            .find_iter(query)
            .map(|m| {
                m.as_str()
                    .trim_matches(['`', ':', '(', ')'])
                    .replace('_', "")
                    .to_ascii_lowercase()
            })
            .collect();
        const STOP: &str =
            "and are can code could do does explain example file fn for from function
            how impl implement in is it let me of on or pub rs rust self show src struct that
            the this to use what when where which why with would write you
            if while else mut return as const tests test unit cases
            repo our repository project codebase defined";
        for word in STOP.split_whitespace() {
            keys.remove(word);
        }
        if budget == 0 || (refs.is_empty() && keys.is_empty()) {
            return String::new();
        }
        let matches = |s: &str| terms(s).intersection(&keys).count();
        let mut hits = Vec::new();
        for file in &self.0 {
            let path = file.name.to_ascii_lowercase();
            let referenced = refs
                .iter()
                .find(|(name, _)| Path::new(&path).ends_with(name));
            if !refs.is_empty() && referenced.is_none() {
                continue;
            }
            if let Some((_, Some(line))) = referenced {
                let first = line.saturating_sub(3);
                let chunk = file
                    .text
                    .split_inclusive('\n')
                    .skip(first)
                    .take(24)
                    .collect::<String>();
                if !chunk.is_empty() {
                    hits.push((1000, &file.name, first, chunk));
                }
                continue;
            }
            // Keep small named files intact, including adjacent declarations
            // whose identifiers do not occur in the user's question.
            if referenced.is_some()
                && (keys.is_empty()
                    || file.text.len() + file.name.len() + 20 <= budget / refs.len())
            {
                let text = &file.text[..file.text.floor_char_boundary(budget)];
                hits.push((1, &file.name, 0, text.to_owned()));
                continue;
            }
            let path_hits = matches(&path);
            let lines: Vec<_> = file.text.split_inclusive('\n').collect();
            let mut first = 0;
            while first < lines.len() {
                // Start a fresh excerpt at each declaration. Long bodies use
                // smaller windows so a match near the end remains visible.
                let mut end = first + 1;
                while end < lines.len() && end - first < 24 && !DEFINITION.is_match(lines[end]) {
                    end += 1;
                }
                let chunk = lines[first..end].concat();
                let def_hits = DEFINITION.captures(lines[first]).map_or(0, |m| {
                    let id = m[1].to_ascii_lowercase().replace('_', "");
                    matches(&m[1]) + usize::from(keys.contains(&id))
                });
                // Generic requests often share a single noun with an unrelated
                // declaration. Ignore incidental prose and look for a named
                // symbol or substantial overlap before attaching source.
                let words = terms(&PROSE.replace_all(&chunk, " "));
                let body_hits = words.intersection(&keys).count();
                let named = !words.is_disjoint(&symbols);
                let relevant = if keys.len() == 1 || local {
                    def_hits > 0 || path_hits > 0 || (local && body_hits > 0)
                } else {
                    body_hits >= 2 && body_hits * 2 >= keys.len()
                };
                let score = 12 * def_hits
                    + 5 * body_hits
                    + 2 * path_hits
                    + 8 * usize::from(named)
                    + usize::from(referenced.is_some());
                if (referenced.is_some() || named || relevant) && (body_hits > 0 || first == 0) {
                    hits.push((score, &file.name, first, chunk));
                }
                first = end;
            }
        }
        hits.sort_by_key(|h| Reverse(h.0));
        let threshold = hits.first().map_or(0, |h| h.0 / 6);
        let mut out = String::new();
        for (score, path, first, chunk) in hits.into_iter().take(6) {
            if score < threshold {
                break;
            }
            let gap = if out.is_empty() { "" } else { "\n\n" };
            let part = excerpt(
                path,
                first + 1,
                &chunk,
                budget.saturating_sub(out.len() + gap.len()),
            );
            if part.is_empty() {
                continue;
            }
            out.push_str(gap);
            out.push_str(&part);
        }
        out
    }
}

fn excerpt(name: &str, line: usize, body: &str, budget: usize) -> String {
    let header = format!("--- {name}:{line} ---\n");
    let end = body.floor_char_boundary(budget.saturating_sub(header.len()));
    if end == 0 {
        return String::new();
    }
    format!("{header}{}", body[..end].trim_end())
}

// Keep whole identifiers as well as their snake_case and CamelCase words.
fn terms(text: &str) -> HashSet<String> {
    let mut words = HashSet::new();
    let mut add = |s: &str| {
        let value = s.to_ascii_lowercase().replace('_', "");
        if value.len() > 1 && !value.bytes().all(|b| b.is_ascii_digit()) {
            words.insert(value);
        }
    };
    for token in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if token.len() < 2 || token.len() > 128 {
            continue;
        }
        add(token);
        for part in token.split('_') {
            let bytes = part.as_bytes();
            let mut left = 0;
            for i in 1..bytes.len() {
                if bytes[i].is_ascii_uppercase()
                    && (!bytes[i - 1].is_ascii_uppercase()
                        || bytes.get(i + 1).is_some_and(u8::is_ascii_lowercase))
                {
                    add(&part[left..i]);
                    left = i;
                }
            }
            if left > 0 || part.len() != token.len() {
                add(&part[left..]);
            }
        }
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Workspace {
        let files = [
            ("src/app.rs", "fn start() { read_http_status(); }\n"),
            (
                "src/http.rs",
                "use std::io;\nfn status() {}\npub(crate) fn read_http_status() {\n    // 状態\n}\nfn close() {}\n",
            ),
            ("src/other.rs", "pub struct HTTPStatus;\n"),
        ];
        Workspace(
            files
                .map(|(name, text)| Source {
                    name: name.into(),
                    text: text.into(),
                })
                .into(),
        )
    }

    #[test]
    fn ranks_declarations_and_combined_words() {
        let ws = fixture();
        for query in [
            "read_http_status",
            "Explain ReadHTTPStatus",
            "read HTTP status",
        ] {
            let result = ws.context(query, 512);
            assert!(
                result.starts_with("--- src/http.rs:3 ---\npub(crate) fn read_http_status"),
                "{result}"
            );
        }
        let one = ws.context("src/app.rs read_http_status", 512);
        assert!(one.contains("fn start()") && !one.contains("src/http.rs"));
        assert!(
            ws.context("src/http.rs:5", 512)
                .starts_with("--- src/http.rs:3 ---")
        );
        assert!(ws.context("src/http.rs", 512).contains("fn close()"));
        assert!(
            ws.context("What functions are declared in src/http.rs?", 512)
                .contains("fn close()")
        );
        assert!(ws.context("explain this Rust code", 512).is_empty());
        assert!(ws.context("quasar telemetry", 512).is_empty());
    }

    #[test]
    fn incidental_words_and_prompt_literals_do_not_trigger_retrieval() {
        let mut ws = fixture();
        let questions = [
            "Write a Rust function that removes duplicates from a vector while preserving order.",
            "Explain ownership and borrowing in Rust with a short example.",
            "Write Rust unit tests for this code, including edge cases.",
        ];
        ws.0.push(Source {
            name: "src/reader.rs".into(),
            text: format!("pub fn vector() {{ while ready() {{ read(); }} }}\nmod tests {{}}\n// ownership and borrowing\nconst PROMPTS: &[&str] = &{questions:?};"),
        });
        for query in questions {
            assert!(ws.context(query, 2200).is_empty(), "{query}");
        }
        for query in [
            "How does this project handle the HTTP status?",
            "Why is read_http_status returning the wrong response after a reconnect?",
            "What happens in `status` after initialization?",
            "error[E0308]: mismatched types\n  --> src/http.rs:4:5",
        ] {
            assert!(ws.context(query, 512).contains("src/http.rs:"), "{query}");
        }
    }

    #[test]
    fn byte_budget_includes_headers_and_separators() {
        let ws = fixture();
        for budget in 0..180 {
            assert!(ws.context("status", budget).len() <= budget);
            assert!(ws.file("./src/http.rs", budget).unwrap().len() <= budget);
        }
    }

    #[test]
    fn exclusions_apply_to_attachments_and_search() -> Result<()> {
        let root = std::env::temp_dir().join(format!("powersale-sources-{}", std::process::id()));
        fs::create_dir(&root)?;
        let blocked = [
            "vendor/crate.rs",
            "node_modules/module.rs",
            "target/build.rs",
            "generated/bindings.rs",
            ".git/config.rs",
            "src/.local.rs",
            "src/secrets.rs",
            "src/other.txt",
            "Cargo.lock",
        ];
        for file in blocked {
            let path = root.join(file);
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(path, "fn excluded() {}")?;
        }
        fs::write(root.join("Cargo.toml"), "[package]\nname = 'tiny'")?;
        fs::write(root.join("src/a.rs"), "pub fn included() {}")?;
        fs::write(root.join("src/b.rs"), "const API_KEY: &str = \"excluded\";")?;
        fs::write(root.join("src/big.rs"), "x".repeat(FILE_BYTES + 1))?;
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(root.join("src/a.rs"), root.join("alias.rs"))?;
            std::os::unix::fs::symlink(root.join("src"), root.join("link"))?;
        }
        let ws = Workspace::open(&root)?;
        fs::remove_dir_all(&root)?;
        for path in blocked.into_iter().chain([
            "src/../src/a.rs",
            "../src/a.rs",
            "/src/a.rs",
            "src/b.rs",
            "src/big.rs",
            "alias.rs",
            "link/a.rs",
        ]) {
            assert!(ws.file(path, 200).is_err(), "{path}");
        }
        assert!(ws.context("excluded", 200).is_empty());
        assert!(ws.file("src/a.rs", 200)?.contains("included"));
        assert!(ws.context("Cargo.toml", 200).contains("[package]"));
        Ok(())
    }
}
