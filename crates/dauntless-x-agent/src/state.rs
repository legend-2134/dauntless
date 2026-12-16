use anyhow::Result;
use rusqlite::{params, Connection, OptionalExtension};
use std::path::Path;
use std::sync::Mutex;

pub const MAX_REPLIES_PER_HOUR: u32 = 15;
pub const AUTHOR_COOLDOWN_SECS: i64 = 30 * 60;
pub const TIMELINE_MIN_INTERVAL_SECS: i64 = 3 * 3600;
pub const TIMELINE_MAX_INTERVAL_SECS: i64 = 4 * 3600;
pub const PURSE_STEP_INTERVAL_SECS: i64 = 3 * 3600;
pub const WATCH_POLL_SECS: i64 = 150;
pub const WATCH_JITTER_MIN_SECS: i64 = 45;
pub const WATCH_JITTER_MAX_SECS: i64 = 150;
pub const WATCH_THREAD_COOLDOWN_SECS: i64 = 180;
pub const PROFILE_CACHE_TTL_SECS: i64 = 12 * 3600;
pub const MAX_DEEP_READS_PER_HOUR: u32 = 12;

/// SQLite-backed runtime state for `dauntless-x-agent live`:
/// - `since_id` cursor for mention polling
/// - Rolling hourly reply limit (max 15 replies/hr)
/// - Per-author 30-minute cooldown
/// - Deduplicated mention tracking
/// - Scheduled 3-4h standalone timeline post cursor
pub struct AgentStateStore {
    db: Mutex<Connection>,
}

impl AgentStateStore {
    pub fn open(path: &Path) -> Result<Self> {
        let conn = if path == Path::new(":memory:") {
            Connection::open_in_memory()?
        } else {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            Connection::open(path)?
        };
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA busy_timeout=5000;
             CREATE TABLE IF NOT EXISTS kv (
                 k TEXT PRIMARY KEY,
                 v TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS replied_mentions (
                 mention_id TEXT PRIMARY KEY,
                 author_id TEXT NOT NULL,
                 reply_tweet_id TEXT,
                 replied_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_replied_at ON replied_mentions(replied_at);
             CREATE INDEX IF NOT EXISTS idx_author_replied ON replied_mentions(author_id, replied_at);
             CREATE TABLE IF NOT EXISTS purse_trades (
                 id TEXT PRIMARY KEY,
                 action TEXT NOT NULL,
                 tx_signature TEXT,
                 amount_usd REAL NOT NULL,
                 mode TEXT NOT NULL,
                 executed_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_purse_executed_at ON purse_trades(executed_at);
             CREATE TABLE IF NOT EXISTS watch_replies (
                 tweet_id TEXT PRIMARY KEY,
                 watched_username TEXT NOT NULL,
                 conversation_id TEXT,
                 reply_tweet_id TEXT,
                 mode TEXT NOT NULL,
                 replied_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_watch_conv ON watch_replies(conversation_id, replied_at);
             CREATE TABLE IF NOT EXISTS profile_cache (
                 handle_lower TEXT PRIMARY KEY,
                 payload_json TEXT NOT NULL,
                 fetched_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS deep_read_log (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 handle_lower TEXT NOT NULL,
                 fetched_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_deep_read_fetched_at ON deep_read_log(fetched_at);",
        )?;
        Ok(Self {
            db: Mutex::new(conn),
        })
    }

    pub fn get_kv(&self, key: &str) -> Result<Option<String>> {
        let conn = self.db.lock().unwrap();
        let v = conn
            .query_row("SELECT v FROM kv WHERE k = ?1", params![key], |r| r.get(0))
            .optional()?;
        Ok(v)
    }

    pub fn set_kv(&self, key: &str, val: &str) -> Result<()> {
        let conn = self.db.lock().unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO kv (k, v) VALUES (?1, ?2)",
            params![key, val],
        )?;
        Ok(())
    }

    pub fn get_since_id(&self) -> Result<Option<String>> {
        self.get_kv("since_id")
    }

    pub fn set_since_id(&self, since_id: &str) -> Result<()> {
        self.set_kv("since_id", since_id)
    }

    pub fn has_handled_mention(&self, mention_id: &str) -> Result<bool> {
        let conn = self.db.lock().unwrap();
        let exists: Option<i64> = conn
            .query_row(
                "SELECT 1 FROM replied_mentions WHERE mention_id = ?1",
                params![mention_id],
                |r| r.get(0),
            )
            .optional()?;
        Ok(exists.is_some())
    }

    /// Counts actual replies posted within the trailing 3600 seconds.
    pub fn replies_in_last_hour(&self, now: i64) -> Result<u32> {
        let conn = self.db.lock().unwrap();
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM replied_mentions
             WHERE reply_tweet_id IS NOT NULL AND replied_at >= ?1",
            params![now - 3600],
            |r| r.get(0),
        )?;
        Ok(count as u32)
    }

    /// Returns timestamp of the last actual reply sent to `author_id`, if any.
    pub fn author_last_replied_at(&self, author_id: &str) -> Result<Option<i64>> {
        let conn = self.db.lock().unwrap();
        let ts = conn
            .query_row(
                "SELECT MAX(replied_at) FROM replied_mentions
                 WHERE author_id = ?1 AND reply_tweet_id IS NOT NULL",
                params![author_id],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        Ok(ts)
    }

    /// Actual watch replies (API or Mode A) posted within the trailing 3600 seconds.
    pub fn watch_replies_in_last_hour(&self, now: i64) -> Result<u32> {
        let conn = self.db.lock().unwrap();
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM watch_replies
             WHERE reply_tweet_id IS NOT NULL AND replied_at >= ?1",
            params![now - 3600],
            |r| r.get(0),
        )?;
        Ok(count as u32)
    }

    /// Mention replies + watch replies in the trailing hour (one shared cap).
    pub fn total_replies_in_last_hour(&self, now: i64) -> Result<u32> {
        Ok(self.replies_in_last_hour(now)? + self.watch_replies_in_last_hour(now)?)
    }

    pub fn can_reply_to(&self, author_id: &str, now: i64) -> Result<Result<(), String>> {
        let hourly = self.total_replies_in_last_hour(now)?;
        if hourly >= MAX_REPLIES_PER_HOUR {
            return Ok(Err(format!(
                "hourly reply cap reached ({hourly}/{MAX_REPLIES_PER_HOUR})"
            )));
        }
        if let Some(last_ts) = self.author_last_replied_at(author_id)? {
            let elapsed = now - last_ts;
            if elapsed < AUTHOR_COOLDOWN_SECS {
                return Ok(Err(format!(
                    "author cooldown active ({}s remaining)",
                    AUTHOR_COOLDOWN_SECS - elapsed
                )));
            }
        }
        Ok(Ok(()))
    }

    pub fn record_mention_outcome(
        &self,
        mention_id: &str,
        author_id: &str,
        reply_tweet_id: Option<&str>,
        now: i64,
    ) -> Result<()> {
        let conn = self.db.lock().unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO replied_mentions (mention_id, author_id, reply_tweet_id, replied_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![mention_id, author_id, reply_tweet_id, now],
        )?;
        Ok(())
    }

    pub fn get_watched_since_id(&self, handle: &str) -> Result<Option<String>> {
        self.get_kv(&format!("watched_since_id:{}", handle.to_lowercase()))
    }

    pub fn set_watched_since_id(&self, handle: &str, id: &str) -> Result<()> {
        self.set_kv(&format!("watched_since_id:{}", handle.to_lowercase()), id)
    }

    pub fn get_watch_user_id(&self, handle: &str) -> Result<Option<String>> {
        self.get_kv(&format!("watch_user_id:{}", handle.to_lowercase()))
    }

    pub fn set_watch_user_id(&self, handle: &str, id: &str) -> Result<()> {
        self.set_kv(&format!("watch_user_id:{}", handle.to_lowercase()), id)
    }

    /// True if this tweet id was already handled by the watch poller or the mentions loop.
    pub fn has_handled_watch(&self, tweet_id: &str) -> Result<bool> {
        {
            let conn = self.db.lock().unwrap();
            let exists: Option<i64> = conn
                .query_row(
                    "SELECT 1 FROM watch_replies WHERE tweet_id = ?1",
                    params![tweet_id],
                    |r| r.get(0),
                )
                .optional()?;
            if exists.is_some() {
                return Ok(true);
            }
        }
        self.has_handled_mention(tweet_id)
    }

    /// Shared hourly cap + 3-minute self-thread (conversation) cooldown.
    pub fn can_reply_watched(
        &self,
        conversation_id: Option<&str>,
        now: i64,
    ) -> Result<Result<(), String>> {
        let hourly = self.total_replies_in_last_hour(now)?;
        if hourly >= MAX_REPLIES_PER_HOUR {
            return Ok(Err(format!(
                "hourly reply cap reached ({hourly}/{MAX_REPLIES_PER_HOUR})"
            )));
        }
        if let Some(conv) = conversation_id {
            let conn = self.db.lock().unwrap();
            let last: Option<i64> = conn
                .query_row(
                    "SELECT MAX(replied_at) FROM watch_replies
                     WHERE conversation_id = ?1 AND reply_tweet_id IS NOT NULL",
                    params![conv],
                    |r| r.get(0),
                )
                .optional()?
                .flatten();
            if let Some(ts) = last {
                let elapsed = now - ts;
                if elapsed < WATCH_THREAD_COOLDOWN_SECS {
                    return Ok(Err(format!(
                        "self-thread cooldown active ({}s remaining)",
                        WATCH_THREAD_COOLDOWN_SECS - elapsed
                    )));
                }
            }
        }
        Ok(Ok(()))
    }

    pub fn record_watch_outcome(
        &self,
        tweet_id: &str,
        watched_username: &str,
        conversation_id: Option<&str>,
        reply_tweet_id: Option<&str>,
        mode: &str,
        now: i64,
    ) -> Result<()> {
        let conn = self.db.lock().unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO watch_replies
               (tweet_id, watched_username, conversation_id, reply_tweet_id, mode, replied_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![tweet_id, watched_username, conversation_id, reply_tweet_id, mode, now],
        )?;
        Ok(())
    }

    pub fn next_timeline_due_at(&self) -> Result<Option<i64>> {
        Ok(self
            .get_kv("next_timeline_due_at")?
            .and_then(|s| s.parse::<i64>().ok()))
    }

    pub fn schedule_next_timeline(&self, now: i64, interval_secs: i64) -> Result<i64> {
        let clamped = interval_secs.clamp(TIMELINE_MIN_INTERVAL_SECS, TIMELINE_MAX_INTERVAL_SECS);
        let due = now + clamped;
        self.set_kv("next_timeline_due_at", &due.to_string())?;
        Ok(due)
    }

    pub fn next_topic_index(&self, total_topics: usize) -> Result<usize> {
        if total_topics == 0 {
            return Ok(0);
        }
        let cur = self
            .get_kv("timeline_topic_idx")?
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let idx = cur % total_topics;
        self.set_kv("timeline_topic_idx", &((idx + 1) % total_topics).to_string())?;
        Ok(idx)
    }

    pub fn trades_in_last_24h(&self, now: i64) -> Result<u32> {
        let conn = self.db.lock().unwrap();
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM purse_trades
             WHERE mode = 'live' AND action IN ('JUPITER_SWAP', 'BUY_AND_BURN_DAUNTLESS')
               AND executed_at >= ?1",
            params![now - 86_400],
            |r| r.get(0),
        )?;
        Ok(count as u32)
    }

    pub fn record_purse_trade(
        &self,
        id: &str,
        action: &str,
        tx_signature: Option<&str>,
        amount_usd: f64,
        mode: &str,
        now: i64,
    ) -> Result<()> {
        let conn = self.db.lock().unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO purse_trades (id, action, tx_signature, amount_usd, mode, executed_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![id, action, tx_signature, amount_usd, mode, now],
        )?;
        Ok(())
    }

    pub fn recent_verified_own_tx_sigs(&self, limit: usize) -> Result<Vec<String>> {
        let conn = self.db.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT tx_signature FROM purse_trades
             WHERE mode = 'live' AND tx_signature IS NOT NULL
             ORDER BY executed_at DESC LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit as i64], |r| r.get::<_, String>(0))?
            .filter_map(|r| r.ok())
            .collect();
        Ok(rows)
    }

    pub fn next_purse_due_at(&self) -> Result<Option<i64>> {
        Ok(self
            .get_kv("next_purse_due_at")?
            .and_then(|s| s.parse::<i64>().ok()))
    }

    pub fn get_cached_profile(&self, handle: &str, now: i64) -> Result<Option<String>> {
        let key = handle.trim().trim_start_matches('@').to_ascii_lowercase();
        let conn = self.db.lock().unwrap();
        let row: Option<(String, i64)> = conn
            .query_row(
                "SELECT payload_json, fetched_at FROM profile_cache WHERE handle_lower = ?1",
                params![key],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        match row {
            Some((payload, fetched_at)) if now.saturating_sub(fetched_at) < PROFILE_CACHE_TTL_SECS => {
                Ok(Some(payload))
            }
            _ => Ok(None),
        }
    }

    pub fn put_cached_profile(&self, handle: &str, payload_json: &str, now: i64) -> Result<()> {
        let key = handle.trim().trim_start_matches('@').to_ascii_lowercase();
        let conn = self.db.lock().unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO profile_cache (handle_lower, payload_json, fetched_at) VALUES (?1, ?2, ?3)",
            params![key, payload_json, now],
        )?;
        Ok(())
    }

    pub fn deep_reads_in_last_hour(&self, now: i64) -> Result<u32> {
        let conn = self.db.lock().unwrap();
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM deep_read_log WHERE fetched_at >= ?1",
            params![now - 3600],
            |r| r.get(0),
        )?;
        Ok(count as u32)
    }

    pub fn can_run_deep_read(&self, now: i64) -> Result<Result<(), String>> {
        let count = self.deep_reads_in_last_hour(now)?;
        if count >= MAX_DEEP_READS_PER_HOUR {
            return Ok(Err(format!(
                "hourly deep profile read cap reached ({count}/{MAX_DEEP_READS_PER_HOUR})"
            )));
        }
        Ok(Ok(()))
    }

    pub fn record_deep_read(&self, handle: &str, now: i64) -> Result<()> {
        let key = handle.trim().trim_start_matches('@').to_ascii_lowercase();
        let conn = self.db.lock().unwrap();
        conn.execute(
            "INSERT INTO deep_read_log (handle_lower, fetched_at) VALUES (?1, ?2)",
            params![key, now],
        )?;
        Ok(())
    }

    pub fn schedule_next_purse(&self, now: i64) -> Result<i64> {
        let due = now + PURSE_STEP_INTERVAL_SECS;
        self.set_kv("next_purse_due_at", &due.to_string())?;
        Ok(due)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_hourly_cap_and_30m_author_cooldown() {
        let store = AgentStateStore::open(Path::new(":memory:")).unwrap();
        let t0 = 1_765_800_000i64;

        // First reply to author_a allowed
        assert!(store.can_reply_to("author_a", t0).unwrap().is_ok());
        store
            .record_mention_outcome("m1", "author_a", Some("tw1"), t0)
            .unwrap();
        assert!(store.has_handled_mention("m1").unwrap());

        // 10m later: author_a blocked by 30m cooldown, author_b allowed
        assert!(store.can_reply_to("author_a", t0 + 600).unwrap().is_err());
        assert!(store.can_reply_to("author_b", t0 + 600).unwrap().is_ok());

        // 31m later: author_a allowed again
        assert!(store.can_reply_to("author_a", t0 + 1860).unwrap().is_ok());

        // Fill up to 15 replies in the hour
        for i in 1..MAX_REPLIES_PER_HOUR {
            store
                .record_mention_outcome(
                    &format!("m_fill_{i}"),
                    &format!("author_{i}"),
                    Some(&format!("tw_fill_{i}")),
                    t0 + 100 + i as i64,
                )
                .unwrap();
        }
        assert!(store.can_reply_to("fresh_author", t0 + 200).unwrap().is_err());
        // After 1 hour passes, allowed again
        assert!(store.can_reply_to("fresh_author", t0 + 4000).unwrap().is_ok());
    }

    #[test]
    fn watched_since_id_is_per_handle_and_case_insensitive() {
        let store = AgentStateStore::open(Path::new(":memory:")).unwrap();
        assert!(store.get_watched_since_id("DauntlessLLM").unwrap().is_none());
        store.set_watched_since_id("DauntlessLLM", "500").unwrap();
        assert_eq!(store.get_watched_since_id("dauntlessllm").unwrap().as_deref(), Some("500"));
        assert!(store.get_watched_since_id("solanazaplabs").unwrap().is_none());
        store.set_watch_user_id("SolanaZapLabs", "42").unwrap();
        assert_eq!(store.get_watch_user_id("solanazaplabs").unwrap().as_deref(), Some("42"));
    }

    #[test]
    fn self_thread_cooldown_and_shared_hourly_cap() {
        let store = AgentStateStore::open(Path::new(":memory:")).unwrap();
        let t0 = 1_765_800_000i64;
        assert!(store.can_reply_watched(Some("c1"), t0).unwrap().is_ok());
        store
            .record_watch_outcome("w1", "DauntlessLLM", Some("c1"), Some("r1"), "mode_a", t0)
            .unwrap();
        assert!(store.can_reply_watched(Some("c1"), t0 + 60).unwrap().is_err());
        assert!(store.can_reply_watched(Some("c2"), t0 + 60).unwrap().is_ok());
        assert!(store.can_reply_watched(None, t0 + 60).unwrap().is_ok());
        assert!(store.can_reply_watched(Some("c1"), t0 + 181).unwrap().is_ok());
        // skipped outcomes don't start a cooldown
        store
            .record_watch_outcome("w2", "DauntlessLLM", Some("c3"), None, "skipped", t0)
            .unwrap();
        assert!(store.can_reply_watched(Some("c3"), t0 + 10).unwrap().is_ok());

        // 1 watch reply + 14 mention replies hit the shared cap of 15
        for i in 0..(MAX_REPLIES_PER_HOUR - 1) {
            store
                .record_mention_outcome(&format!("m{i}"), &format!("a{i}"), Some(&format!("t{i}")), t0 + 5)
                .unwrap();
        }
        assert!(store.can_reply_watched(Some("c9"), t0 + 200).unwrap().is_err());
        assert!(store.can_reply_to("fresh", t0 + 200).unwrap().is_err());
        assert!(store.can_reply_watched(Some("c9"), t0 + 3700).unwrap().is_ok());
    }

    #[test]
    fn profile_cache_ttl_and_hourly_deep_read_cap() {
        let store = AgentStateStore::open(Path::new(":memory:")).unwrap();
        let t0 = 1_765_800_000i64;
        assert!(store.get_cached_profile("Alice", t0).unwrap().is_none());
        store.put_cached_profile("@Alice", r#"{"ok":true}"#, t0).unwrap();
        assert_eq!(
            store.get_cached_profile("alice", t0 + 3600).unwrap().as_deref(),
            Some(r#"{"ok":true}"#)
        );
        // Expired after 12h
        assert!(store.get_cached_profile("alice", t0 + PROFILE_CACHE_TTL_SECS).unwrap().is_none());

        // Max 12 deep reads per hour
        for i in 0..MAX_DEEP_READS_PER_HOUR {
            assert!(store.can_run_deep_read(t0 + i as i64).unwrap().is_ok());
            store.record_deep_read(&format!("u{i}"), t0 + i as i64).unwrap();
        }
        assert!(store.can_run_deep_read(t0 + 100).unwrap().is_err());
        // Allowed again after 1 hour
        assert!(store.can_run_deep_read(t0 + 3601).unwrap().is_ok());
    }

    #[test]
    fn has_handled_watch_sees_both_tables() {
        let store = AgentStateStore::open(Path::new(":memory:")).unwrap();
        store.record_mention_outcome("m1", "a", None, 1).unwrap();
        store.record_watch_outcome("w1", "h", None, None, "skipped", 1).unwrap();
        assert!(store.has_handled_watch("m1").unwrap());
        assert!(store.has_handled_watch("w1").unwrap());
        assert!(!store.has_handled_watch("zzz").unwrap());
    }
}
