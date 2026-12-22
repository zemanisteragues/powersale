//! Publish each completed benchmark as one immutable local dashboard record.
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::{
    fs,
    io::{ErrorKind, Write},
    path::Path,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// A dashboard write failure should not invalidate a completed evaluation.
pub fn record(run: Value) {
    if let Err(err) = save(run) {
        eprintln!("Warning: could not save dashboard history: {err:#}");
    }
}

pub fn save(mut record: Value) -> Result<()> {
    publish(Path::new("runs/history"), &mut record).context("writing runs/history")
}

fn publish(dir: &Path, record: &mut Value) -> Result<()> {
    let kind = match record["kind"].as_str() {
        Some("coding") => "coding",
        Some("demo") => "demo",
        _ => bail!("unknown benchmark kind"),
    };
    fs::create_dir_all(dir)?;
    for _ in 0..8 {
        let timestamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis() as u64;
        record["timestamp"] = timestamp.into();
        let dest = dir.join(format!("{timestamp}-{kind}.json"));
        let temp = dir.join(format!(".{timestamp}-{}.tmp", rand::random::<u64>()));
        let mut file = fs::File::create_new(&temp)?;
        let result = (|| {
            file.write_all(&serde_json::to_vec_pretty(record)?)?;
            file.sync_all()?;
            drop(file);
            // Link only the complete file and never replace a concurrent publication.
            fs::hard_link(&temp, dest)
        })();
        fs::remove_file(&temp)?;
        match result {
            Ok(()) => return Ok(()),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(e) => return Err(e.into()),
        }
    }
    bail!("could not obtain a unique timestamp")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn repeated_publications_preserve_each_result() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("powersale-history-{}", rand::random::<u64>()));
        fs::create_dir(&dir)?;
        for score in [1, 2] {
            let mut run = json!({"kind": "demo", "correct": score});
            publish(&dir, &mut run)?;
            let path = dir.join(format!("{}-demo.json", run["timestamp"].as_u64().unwrap()));
            assert_eq!(serde_json::from_slice::<Value>(&fs::read(path)?)?, run);
        }
        assert!(publish(&dir, &mut json!({"kind":"../bad"})).is_err());
        assert_eq!(fs::read_dir(&dir)?.count(), 2);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
