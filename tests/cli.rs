//! Exercise the CLI without reading any installed model or local run history.
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("powersale-cli-{}", rand::random::<u64>()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_powersale"))
            .args(args)
            .current_dir(&self.0)
            .env("QWEN_GGUF", "absent.gguf")
            .output()
            .unwrap()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn assistant_reports_invalid_input_before_loading_weights() {
    let dir = TempDir::new();
    let cases: &[(&[&str], &str)] = &[
        (
            &["assist", "question", "--file"],
            "Missing value for --file",
        ),
        (&["assist", "--tokens", "x"], "Invalid --tokens"),
        (&["assist", "--tokens", "0"], "--tokens must be positive"),
        (&["assist", "  "], "nonempty question"),
        (
            &["assist", "--tokens", "5", "--tokens", "2"],
            "Duplicate --tokens",
        ),
        (
            &["assist", "question", "--unknown", "yes"],
            "Unexpected option --unknown",
        ),
        (
            &["assist", "question", "--workspace", "missing"],
            "Invalid workspace directory",
        ),
        (
            &["assist", "question", "--top-k", "0"],
            "Top-k must be positive",
        ),
        (&["diagnose"], "No source errors or warnings found"),
    ];
    for &(args, expected) in cases {
        let output = dir.run(args);
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{args:?} unexpectedly succeeded");
        assert!(error.contains(expected), "{args:?}: {error}");
    }
}

#[test]
fn invalid_benchmark_options_never_start_inference() {
    let dir = TempDir::new();
    for (args, expected) in [
        (vec!["--suite", "other"], "Invalid --suite"),
        (
            vec!["--suite", "core", "--cases", "x"],
            "Unexpected option --suite",
        ),
        (
            vec!["--suite", "extra", "--attempts", "3"],
            "--attempts must be 1 or 2",
        ),
    ] {
        let output = dir.run(&[&["bench"][..], args.as_slice()].concat());
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains(expected));
    }
    assert!(!dir.0.join("runs").exists());
}

#[test]
fn dashboard_export_is_offline_and_excludes_workspace_contents() {
    let dir = TempDir::new();
    fs::write(dir.0.join("local.rs"), "fn only_in_this_workspace() {}").unwrap();
    let output = dir.run(&[
        "dashboard",
        "--workspace",
        ".",
        "--out",
        "report/index.html",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let html = fs::read_to_string(dir.0.join("report/index.html")).unwrap();
    let state = html
        .split_once(r#"id="state">"#)
        .unwrap()
        .1
        .split_once("</script>")
        .unwrap()
        .0;
    let state: serde_json::Value = serde_json::from_str(state).unwrap();
    assert_eq!(state["live"], false);
    assert_eq!(state["workspace"], false);
    assert_eq!(state["running"], false);
    assert!(!html.contains("only_in_this_workspace"));
    for marker in ["/*STYLES*/", "/*SCRIPT*/", "/*STATE*/"] {
        assert!(
            !html.contains(marker),
            "unexpanded template marker {marker}"
        );
    }
}

#[test]
fn small_training_job_round_trips_and_rejects_a_bad_checkpoint() {
    let dir = TempDir::new();
    fs::write(dir.0.join("training.rs"), "fn hello() {}\n".repeat(32)).unwrap();
    let run = |args: &[&str]| dir.run(args);
    let checkpoint = "trained/a.ckpt";
    let train = run(&[
        "train",
        "--input",
        "training.rs",
        "--save",
        checkpoint,
        "--width",
        "16",
        "--context",
        "16",
        "--steps",
        "50",
    ]);
    assert!(
        train.status.success(),
        "{}",
        String::from_utf8_lossy(&train.stderr)
    );
    let evaluation = run(&["eval", "--input", "training.rs", "--checkpoint", checkpoint]);
    assert!(evaluation.status.success());
    let report = String::from_utf8(evaluation.stdout).unwrap();
    let loss: f32 = report.split_whitespace().nth(3).unwrap().parse().unwrap();
    assert!(loss < 4.0, "{report}");
    let generate = || {
        run(&[
            "generate",
            "fn ",
            "--checkpoint",
            checkpoint,
            "--tokens",
            "12",
        ])
    };
    let first = generate();
    assert!(first.status.success());
    assert_eq!(first.stdout, generate().stdout);
    assert!(!first.stdout.is_empty());
    let path = dir.0.join(checkpoint);
    let bytes = fs::read(&path).unwrap();
    fs::write(&path, &bytes[..bytes.len() - 4]).unwrap();
    assert!(!generate().status.success());
    assert!(
        !run(&["train", "--input", "training.rs", "--steps", "0"])
            .status
            .success()
    );
    assert!(
        !run(&["train", "--input", "training.rs", "--save", "training.rs"])
            .status
            .success()
    );
}
