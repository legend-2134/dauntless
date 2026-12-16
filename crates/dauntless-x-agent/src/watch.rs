//! `watch_handles` poller helpers: jittered reply queue, prompt rendering, and the
//! Mode A (`python/x_agent/camoufox_reply.py`) subprocess bridge for untagged posts.
//!
//! The Mode A child's stderr is never captured, and its raw stdout is never logged;
//! only the parsed JSON result line is used.

use crate::state::{WATCH_JITTER_MAX_SECS, WATCH_JITTER_MIN_SECS};
use crate::x_api::WatchedTweet;
use anyhow::{anyhow, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

pub fn jitter_secs(rng: &mut impl rand::Rng) -> i64 {
    rng.gen_range(WATCH_JITTER_MIN_SECS..=WATCH_JITTER_MAX_SECS)
}

#[derive(Clone, Debug)]
pub struct PendingWatchReply {
    pub tweet: WatchedTweet,
    pub watched_username: String,
    pub due_at: i64,
    /// The watched post @-mentions LUCY, so an API reply is permitted.
    pub tagged: bool,
}

#[derive(Default, Debug)]
pub struct WatchQueue {
    items: Vec<PendingWatchReply>,
}

impl WatchQueue {
    pub fn push(&mut self, item: PendingWatchReply) {
        self.items.push(item);
    }

    pub fn contains(&self, tweet_id: &str) -> bool {
        self.items.iter().any(|p| p.tweet.id == tweet_id)
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Removes and returns items with `due_at <= now`, earliest due first.
    pub fn pop_due(&mut self, now: i64) -> Vec<PendingWatchReply> {
        let (mut due, keep): (Vec<_>, Vec<_>) =
            std::mem::take(&mut self.items).into_iter().partition(|p| p.due_at <= now);
        self.items = keep;
        due.sort_by_key(|p| p.due_at);
        due
    }

    pub fn next_due(&self) -> Option<i64> {
        self.items.iter().map(|p| p.due_at).min()
    }
}

/// Untagged posts only get a reply when they're original posts, or replies/quotes whose
/// parent is by a watched handle or by LUCY herself (self-threads, crew quote-posts).
/// Untagged replies inside a stranger's conversation are skipped. Tagged posts (summons)
/// are always eligible.
pub fn eligible_for_watch_reply(t: &WatchedTweet, watch_handles: &[String], self_username: &str) -> bool {
    if t.mentions_self || t.parent_id.is_none() {
        return true;
    }
    match t.parent_author_username.as_deref() {
        Some(pa) => {
            pa.eq_ignore_ascii_case(self_username)
                || watch_handles.iter().any(|h| h.eq_ignore_ascii_case(pa))
        }
        None => false,
    }
}

pub fn render_watch_instructions(template: &str, fallback_reply_instructions: &str, author: &str) -> String {
    let base = if template.trim().is_empty() {
        fallback_reply_instructions
    } else {
        template
    };
    base.trim().replace("{author}", author)
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
pub struct ModeAResult {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub rest_id: Option<String>,
    #[serde(default)]
    pub receipt_stored: bool,
    #[serde(default)]
    pub error: Option<String>,
}

fn truncate_chars(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

/// Parses the LAST non-empty stdout line as the Mode A JSON result.
pub fn parse_mode_a_stdout(stdout: &str) -> Option<ModeAResult> {
    let line = stdout.lines().rev().map(str::trim).find(|l| !l.is_empty())?;
    let mut res: ModeAResult = serde_json::from_str(line).ok()?;
    res.error = res.error.map(|e| truncate_chars(&e, 300));
    if let Some(id) = &res.rest_id {
        let valid = !id.is_empty() && id.len() <= 25 && id.bytes().all(|b| b.is_ascii_digit());
        if !valid {
            res.ok = false;
            res.rest_id = None;
            res.error = Some("invalid rest_id".to_string());
        }
    } else if res.ok {
        res.ok = false;
        res.error = Some("missing rest_id".to_string());
    }
    Some(res)
}

/// Repo root = parent of the `python` directory containing the script (falls back to cwd).
fn repo_root_for(script: &Path) -> Option<PathBuf> {
    let abs = if script.is_absolute() {
        script.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(script)
    };
    abs.ancestors()
        .find(|a| a.file_name().map(|n| n == "python").unwrap_or(false))
        .and_then(|p| p.parent())
        .map(Path::to_path_buf)
}

pub async fn run_mode_a(
    python: &Path,
    script: &Path,
    in_reply_to: &str,
    expect_author: &str,
    payload: &serde_json::Value,
    timeout: Duration,
) -> Result<ModeAResult> {
    let mut cmd = tokio::process::Command::new(python);
    cmd.arg(script)
        .arg("--in-reply-to")
        .arg(in_reply_to)
        .arg("--expect-author")
        .arg(expect_author)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    if let Some(root) = repo_root_for(script) {
        cmd.current_dir(root);
    }
    let mut child = cmd.spawn().map_err(|e| anyhow!("failed to spawn mode A: {e}"))?;

    let mut stdin = child.stdin.take().ok_or_else(|| anyhow!("mode A stdin unavailable"))?;
    let mut stdout = child.stdout.take().ok_or_else(|| anyhow!("mode A stdout unavailable"))?;
    let body = format!("{payload}\n");

    let work = async {
        // A child that exits early may close stdin; ignore that write error.
        let _ = stdin.write_all(body.as_bytes()).await;
        drop(stdin);
        let mut out = String::new();
        stdout.read_to_string(&mut out).await?;
        let status = child.wait().await?;
        Ok::<_, std::io::Error>((status, out))
    };

    let (status, out) = match tokio::time::timeout(timeout, work).await {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => return Err(anyhow!("mode A io error: {e}")),
        Err(_) => return Err(anyhow!("mode A timed out")),
    };

    match parse_mode_a_stdout(&out) {
        Some(res) => Ok(res),
        None => Err(anyhow!(
            "mode A exited with status {}",
            status.code().map(|c| c.to_string()).unwrap_or_else(|| "signal".into())
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tw(id: &str) -> WatchedTweet {
        WatchedTweet {
            id: id.into(),
            text: "t".into(),
            author_id: "a".into(),
            author_username: "h".into(),
            conversation_id: None,
            created_at: None,
            mentions_self: false,
            is_retweet: false,
            parent_id: None,
            parent_author_username: None,
            parent_text: None,
        }
    }

    fn pending(id: &str, due: i64) -> PendingWatchReply {
        PendingWatchReply {
            tweet: tw(id),
            watched_username: "h".into(),
            due_at: due,
            tagged: false,
        }
    }

    #[test]
    fn queue_pops_due_items_in_order() {
        let mut q = WatchQueue::default();
        assert_eq!(q.next_due(), None);
        q.push(pending("a", 300));
        q.push(pending("b", 100));
        q.push(pending("c", 200));
        assert!(q.contains("a") && !q.contains("z"));
        assert_eq!(q.next_due(), Some(100));
        let due: Vec<String> = q.pop_due(250).into_iter().map(|p| p.tweet.id).collect();
        assert_eq!(due, vec!["b", "c"]);
        assert_eq!(q.len(), 1);
        assert_eq!(q.next_due(), Some(300));
        assert!(q.pop_due(299).is_empty());
        assert_eq!(q.pop_due(300).len(), 1);
        assert!(q.is_empty());
    }

    #[test]
    fn untagged_replies_into_stranger_threads_are_ineligible() {
        let crew = vec!["DauntlessLLM".to_string(), "solanazaplabs".to_string()];
        let mut t = tw("1");
        assert!(eligible_for_watch_reply(&t, &crew, "LucyQwen4")); // original post
        t.parent_id = Some("0".into());
        t.parent_author_username = Some("ABreezytmro".into());
        assert!(!eligible_for_watch_reply(&t, &crew, "LucyQwen4")); // stranger's thread
        t.parent_author_username = Some("solanazaplabs".into());
        assert!(eligible_for_watch_reply(&t, &crew, "LucyQwen4")); // self-thread / crew
        t.parent_author_username = Some("lucyqwen4".into());
        assert!(eligible_for_watch_reply(&t, &crew, "LucyQwen4"));
        t.parent_author_username = None;
        assert!(!eligible_for_watch_reply(&t, &crew, "LucyQwen4")); // unknown parent
        t.mentions_self = true;
        assert!(eligible_for_watch_reply(&t, &crew, "LucyQwen4")); // summoned: always ok
    }

    #[test]
    fn jitter_stays_in_bounds() {
        let mut rng = rand::thread_rng();
        for _ in 0..1000 {
            let j = jitter_secs(&mut rng);
            assert!((WATCH_JITTER_MIN_SECS..=WATCH_JITTER_MAX_SECS).contains(&j));
        }
    }

    #[test]
    fn renders_watch_instructions_with_fallback() {
        assert_eq!(
            render_watch_instructions("under @{author}'s post, {author}", "fb", "DauntlessLLM"),
            "under @DauntlessLLM's post, DauntlessLLM"
        );
        assert_eq!(render_watch_instructions("  \n", " reply plain ", "x"), "reply plain");
    }

    #[test]
    fn parses_mode_a_result_lines() {
        let ok = parse_mode_a_stdout("noise\n{\"ok\":true,\"rest_id\":\"2132\",\"receipt_stored\":true}\n\n").unwrap();
        assert_eq!(
            ok,
            ModeAResult { ok: true, rest_id: Some("2132".into()), receipt_stored: true, error: None }
        );
        let bad = parse_mode_a_stdout("{\"ok\":true,\"rest_id\":\"12ab\"}").unwrap();
        assert!(!bad.ok && bad.rest_id.is_none());
        assert_eq!(bad.error.as_deref(), Some("invalid rest_id"));
        let missing = parse_mode_a_stdout("{\"ok\":true}").unwrap();
        assert!(!missing.ok);
        let fail = parse_mode_a_stdout(&format!("{{\"ok\":false,\"error\":\"{}\"}}", "e".repeat(400))).unwrap();
        assert_eq!(fail.error.unwrap().len(), 300);
        assert!(parse_mode_a_stdout("garbage").is_none());
        assert!(parse_mode_a_stdout("").is_none());
    }

    fn temp_script(name: &str, body: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mode-a-{}-{}", name, std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("fake.sh");
        std::fs::write(&p, body).unwrap();
        p
    }

    #[tokio::test]
    async fn run_mode_a_reads_result_and_passes_args() {
        let script = temp_script(
            "ok",
            "cat > /dev/null\n[ \"$1\" = --in-reply-to ] && [ \"$2\" = 777 ] && [ \"$4\" = DauntlessLLM ] || { echo '{\"ok\":false,\"error\":\"bad args\"}'; exit 2; }\necho starting\necho '{\"ok\":true,\"rest_id\":\"123\",\"receipt_stored\":true}'\n",
        );
        let res = run_mode_a(
            Path::new("/bin/sh"),
            &script,
            "777",
            "DauntlessLLM",
            &serde_json::json!({"text": "hi"}),
            Duration::from_secs(10),
        )
        .await
        .unwrap();
        assert!(res.ok);
        assert_eq!(res.rest_id.as_deref(), Some("123"));
        assert!(res.receipt_stored);
    }

    #[tokio::test]
    async fn run_mode_a_times_out() {
        let script = temp_script("slow", "sleep 5\n");
        let err = run_mode_a(
            Path::new("/bin/sh"),
            &script,
            "1",
            "h",
            &serde_json::json!({}),
            Duration::from_millis(200),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("timed out"));
    }

    #[tokio::test]
    async fn run_mode_a_unparseable_exit_is_error() {
        let script = temp_script("crash", "echo boom\nexit 3\n");
        let err = run_mode_a(
            Path::new("/bin/sh"),
            &script,
            "1",
            "h",
            &serde_json::json!({}),
            Duration::from_secs(5),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("status 3"));
    }
}
