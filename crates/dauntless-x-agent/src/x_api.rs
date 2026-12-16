use anyhow::Result;
use reqwest::{Client, StatusCode};
use serde::Deserialize;
use serde_json::json;
use std::collections::HashMap;
use std::fmt;

pub const X_API_BASE: &str = "https://api.x.com/2";

/// Explicitly minimal X API v2 surface:
/// - `GET /2/users/:id/mentions`
/// - `GET /2/users/by?usernames=` (resolve WATCH_HANDLES ids)
/// - `GET /2/users/:id/tweets` (watched-handle timelines)
/// - `POST /2/tweets`
/// Strictly ZERO like, follow, retweet, or quote-tweet calls exist in this client.
#[derive(Clone)]
pub struct XApiClient {
    http: Client,
    base_url: String,
}

#[derive(Debug)]
pub enum XApiError {
    /// HTTP 402 Payment Required / depleted X API credits -> instant pause.
    PaymentRequired402(String),
    /// HTTP 429 Too Many Requests -> instant pause until `reset_epoch`.
    RateLimited429 {
        reset_epoch: Option<i64>,
        body: String,
    },
    /// HTTP 401 Unauthorized -> trigger one token refresh retry.
    Unauthorized401(String),
    /// Other X API HTTP error.
    Http { status: StatusCode, body: String },
    /// Network / decoding failure.
    Transport(anyhow::Error),
}

impl fmt::Display for XApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PaymentRequired402(b) => write!(f, "X API HTTP 402 Payment Required: {b}"),
            Self::RateLimited429 { reset_epoch, body } => {
                write!(
                    f,
                    "X API HTTP 429 Rate Limited (reset={reset_epoch:?}): {body}"
                )
            }
            Self::Unauthorized401(b) => write!(f, "X API HTTP 401 Unauthorized: {b}"),
            Self::Http { status, body } => write!(f, "X API HTTP {status}: {body}"),
            Self::Transport(e) => write!(f, "X API transport error: {e}"),
        }
    }
}

impl std::error::Error for XApiError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MentionTweet {
    pub id: String,
    pub text: String,
    pub author_id: String,
    pub author_username: String,
    pub created_at: Option<String>,
    pub parent_id: Option<String>,
    pub parent_author_username: Option<String>,
    pub parent_text: Option<String>,
}

#[derive(Clone, Debug)]
pub struct MentionsPage {
    pub mentions: Vec<MentionTweet>,
    pub newest_id: Option<String>,
}

#[derive(Deserialize)]
struct RawMentionsResp {
    #[serde(default)]
    data: Vec<RawTweet>,
    #[serde(default)]
    includes: Option<RawIncludes>,
    #[serde(default)]
    meta: Option<RawMeta>,
}

#[derive(Deserialize)]
struct RawReferencedTweet {
    #[serde(rename = "type")]
    ref_type: String,
    id: String,
}

#[derive(Deserialize)]
struct RawTweet {
    id: String,
    text: String,
    author_id: Option<String>,
    created_at: Option<String>,
    #[serde(default)]
    referenced_tweets: Vec<RawReferencedTweet>,
    #[serde(default)]
    conversation_id: Option<String>,
    #[serde(default)]
    entities: Option<RawEntities>,
}

#[derive(Deserialize, Default)]
struct RawEntities {
    #[serde(default)]
    mentions: Vec<RawMentionEntity>,
}

#[derive(Deserialize)]
struct RawMentionEntity {
    username: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WatchedTweet {
    pub id: String,
    pub text: String,
    pub author_id: String,
    pub author_username: String,
    pub conversation_id: Option<String>,
    pub created_at: Option<String>,
    pub mentions_self: bool,
    pub is_retweet: bool,
    pub parent_id: Option<String>,
    pub parent_author_username: Option<String>,
    pub parent_text: Option<String>,
}

#[derive(Clone, Debug)]
pub struct WatchedPage {
    /// Oldest -> newest.
    pub tweets: Vec<WatchedTweet>,
    pub newest_id: Option<String>,
}

#[derive(Deserialize)]
struct RawUsersByResp {
    #[serde(default)]
    data: Vec<RawUser>,
}

#[derive(Deserialize)]
struct RawIncludes {
    #[serde(default)]
    users: Vec<RawUser>,
    #[serde(default)]
    tweets: Vec<RawTweet>,
}

#[derive(Deserialize)]
struct RawUser {
    id: String,
    username: String,
}

#[derive(Deserialize)]
struct RawMeta {
    newest_id: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CreatedTweet {
    pub id: String,
    pub text: String,
}

#[derive(Deserialize)]
struct CreateTweetResp {
    data: CreatedTweet,
}

impl XApiClient {
    pub fn new(http: Client) -> Self {
        Self {
            http,
            base_url: X_API_BASE.to_string(),
        }
    }

    pub async fn fetch_mentions(
        &self,
        access_token: &str,
        user_id: &str,
        since_id: Option<&str>,
    ) -> Result<MentionsPage, XApiError> {
        let mut url = format!(
            "{}/users/{}/mentions?max_results=20&tweet.fields=referenced_tweets,text,author_id,created_at,conversation_id&expansions=referenced_tweets.id,referenced_tweets.id.author_id,author_id&user.fields=username",
            self.base_url, user_id
        );
        if let Some(sid) = since_id {
            if !sid.is_empty() {
                url.push_str("&since_id=");
                url.push_str(sid);
            }
        }

        let resp = self
            .http
            .get(&url)
            .bearer_auth(access_token)
            .send()
            .await
            .map_err(|e| XApiError::Transport(e.into()))?;

        let status = resp.status();
        let reset_hdr = resp
            .headers()
            .get("x-rate-limit-reset")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<i64>().ok());

        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(classify_status(status, reset_hdr, body));
        }

        let raw: RawMentionsResp = resp
            .json()
            .await
            .map_err(|e| XApiError::Transport(e.into()))?;

        Ok(parse_mentions_response(raw))
    }

    /// `GET /2/users/by?usernames=a,b` -> `(username, id)` pairs.
    pub async fn lookup_user_ids(
        &self,
        access_token: &str,
        usernames: &[String],
    ) -> Result<Vec<(String, String)>, XApiError> {
        if usernames.is_empty() {
            return Ok(Vec::new());
        }
        let url = format!(
            "{}/users/by?usernames={}",
            self.base_url,
            usernames.join(",")
        );
        let resp = self.get_checked(&url, access_token).await?;
        let raw: RawUsersByResp = resp
            .json()
            .await
            .map_err(|e| XApiError::Transport(e.into()))?;
        Ok(raw.data.into_iter().map(|u| (u.username, u.id)).collect())
    }

    /// `GET /2/users/:id/tweets` for a watched handle (retweets excluded).
    pub async fn fetch_user_tweets(
        &self,
        access_token: &str,
        user_id: &str,
        since_id: Option<&str>,
        max_results: u32,
        self_username: &str,
    ) -> Result<WatchedPage, XApiError> {
        let mut url = format!(
            "{}/users/{}/tweets?max_results={}&exclude=retweets&tweet.fields=referenced_tweets,text,author_id,created_at,conversation_id,entities&expansions=referenced_tweets.id,referenced_tweets.id.author_id,author_id&user.fields=username",
            self.base_url,
            user_id,
            max_results.clamp(5, 100)
        );
        if let Some(sid) = since_id {
            if !sid.is_empty() {
                url.push_str("&since_id=");
                url.push_str(sid);
            }
        }
        let resp = self.get_checked(&url, access_token).await?;
        let raw: RawMentionsResp = resp
            .json()
            .await
            .map_err(|e| XApiError::Transport(e.into()))?;
        Ok(parse_user_tweets_response(raw, self_username))
    }

    async fn get_checked(
        &self,
        url: &str,
        access_token: &str,
    ) -> Result<reqwest::Response, XApiError> {
        let resp = self
            .http
            .get(url)
            .bearer_auth(access_token)
            .send()
            .await
            .map_err(|e| XApiError::Transport(e.into()))?;
        let status = resp.status();
        let reset_hdr = resp
            .headers()
            .get("x-rate-limit-reset")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<i64>().ok());
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(classify_status(status, reset_hdr, body));
        }
        Ok(resp)
    }

    /// Posts a standalone tweet or a reply (`in_reply_to_tweet_id`) via `POST /2/tweets`.
    /// Never uses quote tweets, likes, or follows.
    pub async fn post_tweet(
        &self,
        access_token: &str,
        text: &str,
        in_reply_to_tweet_id: Option<&str>,
    ) -> Result<CreatedTweet, XApiError> {
        let url = format!("{}/tweets", self.base_url);
        let payload = match in_reply_to_tweet_id {
            Some(reply_id) => json!({
                "text": text,
                "reply": {
                    "in_reply_to_tweet_id": reply_id
                }
            }),
            None => json!({ "text": text }),
        };

        let resp = self
            .http
            .post(&url)
            .bearer_auth(access_token)
            .json(&payload)
            .send()
            .await
            .map_err(|e| XApiError::Transport(e.into()))?;

        let status = resp.status();
        let reset_hdr = resp
            .headers()
            .get("x-rate-limit-reset")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<i64>().ok());

        if status != StatusCode::CREATED && !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(classify_status(status, reset_hdr, body));
        }

        let parsed: CreateTweetResp = resp
            .json()
            .await
            .map_err(|e| XApiError::Transport(e.into()))?;
        Ok(parsed.data)
    }
}

fn classify_status(status: StatusCode, reset_epoch: Option<i64>, body: String) -> XApiError {
    match status {
        StatusCode::PAYMENT_REQUIRED => XApiError::PaymentRequired402(body),
        StatusCode::TOO_MANY_REQUESTS => XApiError::RateLimited429 { reset_epoch, body },
        StatusCode::UNAUTHORIZED => XApiError::Unauthorized401(body),
        _ => XApiError::Http { status, body },
    }
}

fn mentions_handle_token(text: &str, handle: &str) -> bool {
    let needle = format!("@{}", handle.to_ascii_lowercase());
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut start = 0;
    while let Some(pos) = lower[start..].find(&needle) {
        let abs = start + pos;
        let end = abs + needle.len();
        let before_ok = abs == 0 || !(bytes[abs - 1].is_ascii_alphanumeric() || bytes[abs - 1] == b'_');
        let after_ok = end >= bytes.len() || !(bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_');
        if before_ok && after_ok {
            return true;
        }
        start = end;
    }
    false
}

fn parse_user_tweets_response(raw: RawMentionsResp, self_username: &str) -> WatchedPage {
    let mut user_map: HashMap<String, String> = HashMap::new();
    let mut tweet_map: HashMap<String, RawTweet> = HashMap::new();
    if let Some(inc) = raw.includes {
        for u in inc.users {
            user_map.insert(u.id, u.username);
        }
        for tw in inc.tweets {
            tweet_map.insert(tw.id.clone(), tw);
        }
    }
    let mut tweets: Vec<WatchedTweet> = raw
        .data
        .into_iter()
        .map(|t| {
            let author_id = t.author_id.clone().unwrap_or_default();
            let author_username = user_map
                .get(&author_id)
                .cloned()
                .unwrap_or_else(|| "unknown".to_string());
            let is_retweet = t.referenced_tweets.iter().any(|r| r.ref_type == "retweeted");
            let mentions_self = match &t.entities {
                Some(ent) if !ent.mentions.is_empty() => ent
                    .mentions
                    .iter()
                    .any(|m| m.username.eq_ignore_ascii_case(self_username)),
                _ => mentions_handle_token(&t.text, self_username),
            };
            let parent_ref = t
                .referenced_tweets
                .iter()
                .find(|r| r.ref_type == "replied_to")
                .or_else(|| t.referenced_tweets.iter().find(|r| r.ref_type == "quoted"));
            let (parent_id, parent_author_username, parent_text) = match parent_ref {
                Some(pref) => match tweet_map.get(&pref.id) {
                    Some(ptw) => (
                        Some(pref.id.clone()),
                        Some(
                            ptw.author_id
                                .as_deref()
                                .and_then(|aid| user_map.get(aid))
                                .cloned()
                                .unwrap_or_else(|| "unknown".to_string()),
                        ),
                        Some(ptw.text.clone()),
                    ),
                    None => (Some(pref.id.clone()), None, None),
                },
                None => (None, None, None),
            };
            WatchedTweet {
                id: t.id,
                text: t.text,
                author_id,
                author_username,
                conversation_id: t.conversation_id,
                created_at: t.created_at,
                mentions_self,
                is_retweet,
                parent_id,
                parent_author_username,
                parent_text,
            }
        })
        .collect();
    tweets.reverse();
    WatchedPage {
        tweets,
        newest_id: raw.meta.and_then(|m| m.newest_id),
    }
}

fn parse_mentions_response(raw: RawMentionsResp) -> MentionsPage {
    let mut user_map: HashMap<String, String> = HashMap::new();
    let mut tweet_map: HashMap<String, RawTweet> = HashMap::new();
    if let Some(inc) = raw.includes {
        for u in inc.users {
            user_map.insert(u.id, u.username);
        }
        for tw in inc.tweets {
            tweet_map.insert(tw.id.clone(), tw);
        }
    }

    let mut mentions: Vec<MentionTweet> = raw
        .data
        .into_iter()
        .map(|t| {
            let author_id = t.author_id.unwrap_or_default();
            let author_username = user_map
                .get(&author_id)
                .cloned()
                .unwrap_or_else(|| "unknown".to_string());

            // Prefer `replied_to` parent tweet, falling back to `quoted` if summoned on a quote.
            let parent_ref = t
                .referenced_tweets
                .iter()
                .find(|r| r.ref_type == "replied_to")
                .or_else(|| t.referenced_tweets.iter().find(|r| r.ref_type == "quoted"));

            let (parent_id, parent_author_username, parent_text) = match parent_ref {
                Some(pref) => {
                    if let Some(ptw) = tweet_map.get(&pref.id) {
                        let p_author = ptw
                            .author_id
                            .as_deref()
                            .and_then(|aid| user_map.get(aid))
                            .cloned()
                            .unwrap_or_else(|| "unknown".to_string());
                        (
                            Some(pref.id.clone()),
                            Some(p_author),
                            Some(ptw.text.clone()),
                        )
                    } else {
                        (Some(pref.id.clone()), None, None)
                    }
                }
                None => (None, None, None),
            };

            MentionTweet {
                id: t.id,
                text: t.text,
                author_id,
                author_username,
                created_at: t.created_at,
                parent_id,
                parent_author_username,
                parent_text,
            }
        })
        .collect();
    // Process oldest -> newest
    mentions.reverse();

    MentionsPage {
        mentions,
        newest_id: raw.meta.and_then(|m| m.newest_id),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_parent_context_when_summoned_in_reply_thread() {
        let raw_json = serde_json::json!({
            "data": [{
                "id": "2002",
                "text": "@LucyQwen4 roast this guy",
                "author_id": "u_summoner",
                "created_at": "2026-12-15T20:00:00Z",
                "referenced_tweets": [{ "type": "replied_to", "id": "1001" }]
            }],
            "includes": {
                "users": [
                    { "id": "u_summoner", "username": "ct_degen" },
                    { "id": "u_parent", "username": "closed_ai_ceo" }
                ],
                "tweets": [{
                    "id": "1001",
                    "text": "Closed weights are the only safe way to ship AI.",
                    "author_id": "u_parent"
                }]
            },
            "meta": { "newest_id": "2002" }
        });
        let raw: RawMentionsResp = serde_json::from_value(raw_json).unwrap();
        let page = parse_mentions_response(raw);
        assert_eq!(page.newest_id.as_deref(), Some("2002"));
        assert_eq!(page.mentions.len(), 1);
        let m = &page.mentions[0];
        assert_eq!(m.author_username, "ct_degen");
        assert_eq!(m.parent_id.as_deref(), Some("1001"));
        assert_eq!(m.parent_author_username.as_deref(), Some("closed_ai_ceo"));
        assert_eq!(
            m.parent_text.as_deref(),
            Some("Closed weights are the only safe way to ship AI.")
        );
    }

    #[test]
    fn parses_watched_timeline_tagged_untagged_and_retweet() {
        let raw_json = serde_json::json!({
            "data": [
                { "id": "303", "text": "RT @x: old news", "author_id": "u_w",
                  "conversation_id": "303",
                  "referenced_tweets": [{ "type": "retweeted", "id": "9" }] },
                { "id": "302", "text": "ark 0004 lands friday", "author_id": "u_w",
                  "conversation_id": "302", "created_at": "2026-12-15T20:01:00Z" },
                { "id": "301", "text": "@lucyqwen4 tell them", "author_id": "u_w",
                  "conversation_id": "100",
                  "entities": { "mentions": [{ "username": "LucyQwen4" }] },
                  "referenced_tweets": [{ "type": "replied_to", "id": "100" }] }
            ],
            "includes": {
                "users": [
                    { "id": "u_w", "username": "DauntlessLLM" },
                    { "id": "u_p", "username": "closed_lab" }
                ],
                "tweets": [{ "id": "100", "text": "weights are dangerous", "author_id": "u_p" }]
            },
            "meta": { "newest_id": "303" }
        });
        let raw: RawMentionsResp = serde_json::from_value(raw_json).unwrap();
        let page = parse_user_tweets_response(raw, "LucyQwen4");
        assert_eq!(page.newest_id.as_deref(), Some("303"));
        let ids: Vec<&str> = page.tweets.iter().map(|t| t.id.as_str()).collect();
        assert_eq!(ids, vec!["301", "302", "303"]);
        let tagged = &page.tweets[0];
        assert!(tagged.mentions_self && !tagged.is_retweet);
        assert_eq!(tagged.author_username, "DauntlessLLM");
        assert_eq!(tagged.conversation_id.as_deref(), Some("100"));
        assert_eq!(tagged.parent_id.as_deref(), Some("100"));
        assert_eq!(tagged.parent_author_username.as_deref(), Some("closed_lab"));
        assert_eq!(tagged.parent_text.as_deref(), Some("weights are dangerous"));
        let untagged = &page.tweets[1];
        assert!(!untagged.mentions_self && !untagged.is_retweet);
        assert!(untagged.parent_id.is_none());
        assert!(page.tweets[2].is_retweet);
    }

    #[test]
    fn text_fallback_mention_detection_is_whole_token() {
        assert!(mentions_handle_token("yo @LucyQwen4, look", "lucyqwen4"));
        assert!(!mentions_handle_token("yo @LucyQwen45 look", "lucyqwen4"));
        assert!(!mentions_handle_token("mail a@lucyqwen4", "lucyqwen4"));
        assert!(!mentions_handle_token("no tag here", "lucyqwen4"));
    }
}
