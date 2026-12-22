//! Local benchmark dashboard, also exportable as one self-contained HTML file.
use crate::assistant::{DEFAULT_LIMIT, Turn};
use crate::coding::Suite;
use anyhow::{Context, Result, bail};
use powersale::{qwen::Model, sample::Sampler};
use serde_json::{Value, json};
use std::{
    cmp::Reverse,
    env, fs,
    io::{Cursor, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread::{self, JoinHandle},
};
use tiny_http::{Header, Method, Request, Response, Server};

const BASELINES: [&str; 4] = [
    include_str!("../data/baseline-coding.json"),
    include_str!("../data/baseline-coding-v2.json"),
    include_str!("../data/baseline-coding-all.json"),
    include_str!("../data/baseline-demo.json"),
];

// Ignore corrupt or unrelated JSON files instead of making the whole dashboard fail.
fn valid(run: &Value) -> bool {
    fn list(value: &Value, check: impl Fn(&Value) -> bool) -> bool {
        value
            .as_array()
            .is_some_and(|a| !a.is_empty() && a.iter().all(check))
    }

    if run["timestamp"]
        .as_u64()
        .is_none_or(|n| n > 8_640_000_000_000_000)
        || !run["model"].is_string()
        || !run["seconds"].is_number()
    {
        return false;
    }
    match run["kind"].as_str() {
        Some("coding") => {
            (run["tps"].is_null() || run["tps"].is_number())
                && list(&run["rounds"], |r| {
                    r["passed"].is_u64() && r["seconds"].is_number()
                })
                && list(&run["tasks"], |t| {
                    t["name"].is_string()
                        && t["signature"].is_string()
                        && t["checks"].is_u64()
                        && t["requirement"].is_string()
                        && list(&t["attempts"], |a| {
                            a["passed"].is_boolean()
                                && a["tokens"].is_u64()
                                && a["code"].is_string()
                                && (a["error"].is_null() || a["error"].is_string())
                        })
                })
        }
        Some("demo") => {
            ["parameters", "training", "validation", "correct", "steps"]
                .iter()
                .all(|k| run[k].is_u64())
                && list(&run["loss"], |point| {
                    point["step"].is_u64()
                        && point["validation"].is_number()
                        && (point["train"].is_null() || point["train"].is_number())
                })
                && list(&run["examples"], |e| {
                    e["prompt"].is_string() && e["answer"].is_string()
                })
        }
        _ => false,
    }
}

fn history(dir: &Path) -> Vec<Value> {
    let mut runs: Vec<_> = BASELINES
        .iter()
        .map(|s| serde_json::from_str::<Value>(s).unwrap())
        .collect();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "json")
                && entry.file_type().is_ok_and(|t| t.is_file())
                && let Ok(file) = fs::read(path)
                && let Ok(run) = serde_json::from_slice(&file)
                && valid(&run)
                && !runs[..BASELINES.len()].contains(&run)
            {
                runs.push(run);
            }
        }
    }
    runs.sort_by_key(|r| Reverse(r["timestamp"].as_u64()));
    runs
}

fn html(template: &str, state: &Value) -> String {
    // Insert JSON last. In particular, a generated </script> must remain plain text.
    template
        .replace("/*STYLES*/", include_str!("../dashboard/styles.css"))
        .replace("/*SCRIPT*/", include_str!("../dashboard/app.js"))
        .replace("/*STATE*/", &state.to_string().replace('<', "\\u003c"))
}

#[derive(Default)]
struct Job {
    workspace: Option<PathBuf>,
    model: Option<Model>,
    chatting: Option<JoinHandle<Option<Model>>>,
    worker: Option<JoinHandle<Result<()>>>,
    error: Option<String>,
}

impl Job {
    fn poll(&mut self) {
        if self.chatting.as_ref().is_some_and(|w| w.is_finished()) {
            self.model = self.chatting.take().unwrap().join().ok().flatten();
        }
        if self.worker.as_ref().is_some_and(|w| w.is_finished()) {
            let result =
                self.worker.take().unwrap().join().unwrap_or_else(|_| {
                    Err(anyhow::anyhow!("Benchmark worker stopped unexpectedly"))
                });
            self.error = result.err().map(|e| format!("{e:#}"));
        }
    }

    fn state(&self, live: bool) -> Value {
        json!({
            "runs": history(Path::new("runs/history")),
            "groups": crate::coding::groups(),
            "running": self.worker.is_some(),
            "error": self.error,
            "live": live,
            "workspace":live && self.workspace.is_some(),
        })
    }

    fn start(&mut self, suite: Suite, attempts: &'static str) -> Result<()> {
        self.model = None; // release the cached weights before loading the benchmark process
        let exe = env::current_exe()?;
        self.worker = Some(thread::Builder::new().spawn(move || {
            let output = Command::new(exe)
                .args(["bench", "--suite", suite.name(), "--attempts", attempts])
                .stdout(Stdio::null())
                .output()
                .context("Starting the benchmark")?;
            let stderr = String::from_utf8_lossy(&output.stderr);
            if !output.status.success() {
                bail!("Benchmark failed ({}). {}", output.status, stderr.trim());
            }
            // Saving is best-effort for standalone CLI users. The dashboard needs
            // to report a write failure even when the model ran successfully.
            if let Some(warning) = stderr
                .lines()
                .find(|l| l.starts_with("Warning: could not save dashboard history"))
            {
                bail!("{warning}");
            }
            Ok(())
        })?);
        self.error = None;
        Ok(())
    }
}

fn authorized(req: &Request, port: u16) -> bool {
    let headers = |name| {
        req.headers()
            .iter()
            .filter(move |h| h.field.equiv(name))
            .map(|h| h.value.as_str())
    };
    let mut hosts = headers("Host");
    let Some(host) = hosts.next() else {
        return false;
    };
    let suffix = if port == 80 {
        String::new()
    } else {
        format!(":{port}")
    };
    if hosts.next().is_some()
        || (host != format!("127.0.0.1{suffix}") && host != format!("localhost{suffix}"))
    {
        return false;
    }
    let mut origins = headers("Origin");
    match origins.next() {
        Some(origin) if origin != format!("http://{host}") || origins.next().is_some() => false,
        None if req.method() == &Method::Post => false,
        _ => req.method() != &Method::Post || headers("X-PowerSale").eq(["1"]),
    }
}

type Reply = Response<Cursor<Vec<u8>>>;

fn reply(status: u16, mime: &str, body: String) -> Reply {
    Response::from_data(body.into_bytes())
        .with_status_code(status)
        .with_header(Header::from_bytes("Content-Type", mime).unwrap())
        .with_header(Header::from_bytes("Cache-Control", "no-store").unwrap())
        .with_header(Header::from_bytes("X-Content-Type-Options", "nosniff").unwrap())
        .with_header(Header::from_bytes("X-Frame-Options", "DENY").unwrap())
        .with_header(Header::from_bytes("Cross-Origin-Resource-Policy", "same-origin").unwrap())
}

const TEMPLATE: &str = include_str!("../dashboard/index.html");
const JSON: &str = "application/json; charset=utf-8";

fn benchmark_route(url: &str) -> Option<(Suite, &'static str)> {
    // Existing dashboard tabs used /api/run/1 and /api/run/2 for the core suite.
    let path = url.strip_prefix("/api/run/")?;
    let (suite, attempts) = path.split_once('/').unwrap_or(("core", path));
    let attempts = match attempts {
        "1" => "1",
        "2" => "2",
        _ => return None,
    };
    Some((suite.parse().ok()?, attempts))
}

fn route(req: &Request, port: u16, job: &mut Job) -> Reply {
    let error = |status, message: &str| reply(status, JSON, json!({"error":message}).to_string());
    if !authorized(req, port) {
        return error(403, "Use the dashboard's local origin");
    }
    job.poll();
    match (req.method(), req.url()) {
        (Method::Get, "/") => reply(
            200,
            "text/html; charset=utf-8",
            html(TEMPLATE, &job.state(true)),
        ),
        (Method::Get, "/api/data") => reply(200, JSON, job.state(true).to_string()),
        (Method::Post, path) => {
            let Some((suite, attempts)) = benchmark_route(path) else {
                return error(404, "Unknown benchmark route");
            };
            if job.chatting.is_some() {
                return error(409, "Wait for the assistant to finish");
            }
            if job.worker.is_some() {
                return error(409, "A benchmark is already running");
            }
            match job.start(suite, attempts) {
                Ok(()) => reply(202, JSON, json!({"running":true,"error":null}).to_string()),
                Err(e) => error(500, &e.to_string()),
            }
        }
        _ => error(404, "Unknown dashboard route"),
    }
}

// The browser cannot select paths on the server. A workspace is only enabled
// by the operator's --workspace flag; attachments arrive as user message text.
fn chat(mut req: Request, root: Option<PathBuf>, mut model: Option<Model>) -> Option<Model> {
    let turn = (|| -> Result<Turn> {
        let n = req.body_length().context("Missing request size")?;
        anyhow::ensure!(n <= 256 * 1024, "Start a new conversation (256 KiB limit)");
        let mut bytes = vec![0; n];
        req.as_reader().read_exact(&mut bytes)?;
        Turn::from_json(&bytes)
    })();
    let mut turn = match turn {
        Ok(t) => t,
        Err(e) => {
            let _ = req.respond(reply(400, JSON, json!({"error":e.to_string()}).to_string()));
            return model;
        }
    };
    // Write each event immediately. A normal buffered body would hold short
    // answers until inference finished. Only JSON data follows fixed headers.
    let mut out = req.into_writer();
    if out.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson; charset=utf-8\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nTransfer-Encoding: chunked\r\n\r\n").is_err(){return model;}
    let mut send = |event: Value| -> Result<()> {
        let data = format!("{event}\n");
        write!(out, "{:x}\r\n{data}\r\n", data.len())?;
        out.flush()?;
        Ok(())
    };
    let result = (|| -> Result<()> {
        let sources = turn.prepare(root.as_deref(), None)?;
        send(json!({"sources":sources}))?;
        if model.is_none() {
            model = Some(Model::load(None)?);
        }
        let mut sampler = Sampler::new(42, 0., 1)?;
        let response = turn.answer(
            model.as_mut().unwrap(),
            DEFAULT_LIMIT,
            &mut sampler,
            |fragment| send(json!({"text":fragment})),
        )?;
        send(
            json!({"done":true,"tokens":response.output_tokens,"truncated":response.output_tokens==DEFAULT_LIMIT}),
        )
    })();
    if let Err(e) = result {
        let _ = send(json!({"error":format!("{e:#}")}));
    }
    let _ = out.write_all(b"0\r\n\r\n").and_then(|_| out.flush());
    model
}

pub fn run(port: u16, out: Option<PathBuf>, workspace: Option<PathBuf>) -> Result<()> {
    let mut job = Job::default();
    if let Some(path) = out {
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        fs::write(&path, html(TEMPLATE, &job.state(false)))
            .with_context(|| format!("Writing {}", path.display()))?;
        println!("Saved {}", path.display());
        return Ok(());
    }
    if let Some(path) = workspace {
        anyhow::ensure!(path.is_dir(), "Invalid workspace directory");
        job.workspace = Some(path.canonicalize()?);
    }
    let server = Server::http(("127.0.0.1", port)).map_err(anyhow::Error::from_boxed)?;
    let address = server.server_addr().to_ip().unwrap();
    println!("Dashboard at http://{address}/");
    for req in server.incoming_requests() {
        if req.method() == &Method::Post
            && req.url() == "/api/chat"
            && authorized(&req, address.port())
        {
            job.poll();
            if job.worker.is_some() || job.chatting.is_some() {
                let _ = req.respond(reply(
                    409,
                    JSON,
                    json!({"error":"Local model busy. Wait for the current request to finish."})
                        .to_string(),
                ));
            } else {
                let root = job.workspace.clone();
                let model = job.model.take();
                job.chatting = Some(thread::Builder::new().spawn(move || chat(req, root, model))?);
            }
            continue;
        }
        let response = route(&req, address.port(), &mut job);
        if let Err(e) = req.respond(response) {
            eprintln!("Dashboard response failed: {e}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiny_http::TestRequest;

    #[test]
    fn benchmark_routes_only_allow_known_suites_and_budgets() {
        assert_eq!(benchmark_route("/api/run/2"), Some((Suite::Core, "2")));
        for suite in [Suite::All, Suite::Core, Suite::Extra] {
            for attempts in ["1", "2"] {
                let path = format!("/api/run/{}/{attempts}", suite.name());
                assert_eq!(benchmark_route(&path), Some((suite, attempts)));
            }
        }
        for path in [
            "all/0",
            "extra/3",
            "invalid/1",
            "core/2/1",
            "1?x=1",
            "../1",
            "/1",
        ] {
            assert_eq!(benchmark_route(&format!("/api/run/{path}")), None);
        }
    }

    #[test]
    fn embeds_untrusted_output_as_data() {
        let record = json!({"code":"</script><script>hello()</script>/*SCRIPT*/"});
        let embedded = html("/*STATE*/", &record);
        assert!(!embedded.contains('<'));
        assert_eq!(serde_json::from_str::<Value>(&embedded).unwrap(), record);
    }

    #[test]
    fn data_endpoint_has_live_state_and_snapshots_are_offline() {
        let request = TestRequest::new()
            .with_path("/api/data")
            .with_header(Header::from_bytes("Host", "localhost:7878").unwrap())
            .into();
        let mut job = Job::default();
        let response = route(&request, 7878, &mut job);
        assert_eq!(response.status_code().0, 200);
        let state: Value = serde_json::from_reader(response.into_reader()).unwrap();
        assert_eq!(state["live"], true);
        for group in ["Core", "Algorithms", "Practical"] {
            assert_eq!(state["groups"][group].as_array().unwrap().len(), 10);
        }
        assert_eq!(state["running"], false);
        assert!(state["error"].is_null());
        assert_eq!(job.state(false)["live"], false);
    }

    #[test]
    fn newest_first_and_skips_incomplete_records() -> Result<()> {
        let dir = env::temp_dir().join(format!("powersale-read-{}", rand::random::<u64>()));
        fs::create_dir(&dir)?;
        let base = history(&dir);
        assert_eq!(base.len(), BASELINES.len());
        assert!(base.iter().all(valid));
        fs::write(dir.join("local-copy.json"), BASELINES[1])?;
        let mut recent = base[0].clone();
        recent["timestamp"] = (recent["timestamp"].as_u64().unwrap() + 500).into();
        fs::write(dir.join("test.json"), recent.to_string())?;
        fs::write(dir.join("test.tmp"), recent.to_string())?;
        fs::write(dir.join("bad.json"), "{")?;
        recent["kind"] = "xxx".into();
        fs::write(dir.join("other.json"), recent.to_string())?;
        let runs = history(&dir);
        assert_eq!(runs.len(), BASELINES.len() + 1);
        assert_eq!(&runs[1..], base.as_slice());
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn only_local_same_origin_post_can_start_fixed_jobs() {
        let request = |host: &str, origin: &str, token: &str, path: &str| -> Request {
            TestRequest::new()
                .with_method(Method::Post)
                .with_path(path)
                .with_header(Header::from_bytes("Host", host).unwrap())
                .with_header(Header::from_bytes("Origin", origin).unwrap())
                .with_header(Header::from_bytes("X-PowerSale", token).unwrap())
                .into()
        };
        let host = "127.0.0.1:7878";
        let origin = "http://127.0.0.1:7878";
        let path = "/api/run/1";
        assert!(!authorized(&request("elsewhere", origin, "1", path), 7878));
        assert!(!authorized(
            &request(host, "http://attacker.invalid", "1", path),
            7878
        ));
        assert!(!authorized(&request(host, origin, "0", path), 7878));
        assert!(authorized(&request(host, origin, "1", path), 7878));
        let mut job = Job::default();
        assert_eq!(
            route(&request(host, origin, "1", "/api/run/3"), 7878, &mut job)
                .status_code()
                .0,
            404
        );
        let (tx, rx) = std::sync::mpsc::channel();
        job.worker = Some(thread::spawn(move || {
            rx.recv()?;
            bail!("worker failed")
        }));
        assert_eq!(
            route(&request(host, origin, "1", path), 7878, &mut job)
                .status_code()
                .0,
            409
        );
        tx.send(()).unwrap();
        while !job.worker.as_ref().unwrap().is_finished() {
            thread::yield_now();
        }
        job.poll();
        assert_eq!(job.error.as_deref(), Some("worker failed"));
        assert!(job.worker.is_none());
    }
}
