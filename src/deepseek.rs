//! Client for the chat.deepseek.com web API (reverse-engineered).

use base64::{Engine, engine::general_purpose::STANDARD};
use futures::StreamExt;
use reqwest::header::{HeaderMap, HeaderValue};
use serde_json::{Value, json};
use tokio::sync::{RwLock, mpsc};

use crate::pow;

const BASE: &str = "https://chat.deepseek.com/api/v0";
/// Business `code` DeepSeek returns for an invalid/expired token.
const CODE_INVALID_TOKEN: i64 = 40003;

#[derive(Debug)]
pub enum Error {
    Unauthorized,
    /// DeepSeek throttled the account ("Messages too frequent").
    RateLimited(String),
    Api(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Unauthorized => write!(f, "DeepSeek rejected the token (expired or invalid)"),
            Error::RateLimited(m) | Error::Api(m) => write!(f, "{m}"),
        }
    }
}

fn api<E: std::fmt::Display>(e: E) -> Error {
    Error::Api(e.to_string())
}

/// One piece of a streamed completion.
#[derive(Debug, PartialEq)]
pub enum Ev {
    /// `response_message_id`, used as `parent_message_id` for the next turn.
    Meta(Value),
    Think(String),
    Text(String),
}

pub struct Client {
    http: reqwest::Client,
    token: RwLock<String>,
    creds: Option<(String, String)>,
    device_id: String,
}

impl Client {
    /// Use `token` if given, otherwise log in with `creds`.
    pub async fn new(token: Option<String>, creds: Option<(String, String)>) -> Result<Self, Error> {
        let mut h = HeaderMap::new();
        for (k, v) in [
            ("accept", "*/*"),
            ("accept-language", "en-US,en;q=0.7"),
            ("origin", "https://chat.deepseek.com"),
            ("referer", "https://chat.deepseek.com/"),
            ("x-app-version", "20241129.1"),
            ("x-client-locale", "en_US"),
            ("x-client-platform", "web"),
            ("x-client-version", "1.0.0-always"),
        ] {
            h.insert(k, HeaderValue::from_static(v));
        }
        let http = reqwest::Client::builder()
            .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36")
            .default_headers(h)
            .build()
            .map_err(api)?;
        let c = Client {
            http,
            token: RwLock::new(token.clone().unwrap_or_default()),
            creds,
            device_id: uuid::Uuid::new_v4().to_string(),
        };
        if token.is_none() {
            c.login().await?;
        }
        Ok(c)
    }

    pub async fn login(&self) -> Result<(), Error> {
        let (email, password) = self.creds.as_ref().ok_or(Error::Unauthorized)?;
        let body = json!({
            "email": email, "mobile": "", "password": password,
            "area_code": "", "device_id": self.device_id, "os": "web",
        });
        let v = self.send_json("users/login", &body, false).await.map_err(|e| {
            api(format!(
                "login failed: {e}. If the account uses Google/Apple sign-in, has a captcha, or needs SMS \
                 verification, log in in a browser and pass the `userToken` from localStorage via --token"
            ))
        })?;
        let token = v["data"]["biz_data"]["user"]["token"]
            .as_str()
            .ok_or_else(|| api("login response contained no token"))?;
        *self.token.write().await = token.to_string();
        Ok(())
    }

    async fn post(&self, path: &str, body: &Value, pow: Option<&str>, auth: bool) -> Result<reqwest::Response, Error> {
        let mut rb = self.http.post(format!("{BASE}/{path}")).json(body);
        if auth {
            rb = rb.bearer_auth(&*self.token.read().await);
        }
        if let Some(p) = pow {
            rb = rb.header("x-ds-pow-response", p);
        }
        let resp = rb.send().await.map_err(api)?;
        let status = resp.status();
        if status == reqwest::StatusCode::UNAUTHORIZED {
            return Err(Error::Unauthorized);
        }
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(Error::Api(format!("HTTP {status}: {}", text.chars().take(300).collect::<String>())));
        }
        Ok(resp)
    }

    /// POST and check the DeepSeek envelope (`code` / `data.biz_code`).
    async fn send_json(&self, path: &str, body: &Value, auth: bool) -> Result<Value, Error> {
        let v: Value = self.post(path, body, None, auth).await?.json().await.map_err(api)?;
        let code = v["code"].as_i64().unwrap_or(0);
        if code == CODE_INVALID_TOKEN {
            return Err(Error::Unauthorized);
        }
        if code != 0 {
            return Err(Error::Api(format!("code {code}: {}", v["msg"].as_str().unwrap_or(""))));
        }
        let biz = v["data"]["biz_code"].as_i64().unwrap_or(0);
        if biz != 0 {
            return Err(Error::Api(format!("biz_code {biz}: {}", v["data"]["biz_msg"].as_str().unwrap_or(""))));
        }
        Ok(v)
    }

    /// Authenticated call; on an auth failure re-login once (password mode) and retry.
    async fn json(&self, path: &str, body: &Value) -> Result<Value, Error> {
        match self.send_json(path, body, true).await {
            Err(Error::Unauthorized) if self.creds.is_some() => {
                self.login().await?;
                self.send_json(path, body, true).await
            }
            r => r,
        }
    }

    pub async fn create_session(&self) -> Result<String, Error> {
        let v = self.json("chat_session/create", &json!({})).await?;
        v["data"]["biz_data"]["id"]
            .as_str()
            .or_else(|| v["data"]["biz_data"]["chat_session"]["id"].as_str())
            .map(String::from)
            .ok_or_else(|| api(format!("no session id in response: {}", v.to_string().chars().take(400).collect::<String>())))
    }

    pub async fn delete_session(&self, id: &str) {
        let _ = self.json("chat_session/delete", &json!({ "chat_session_id": id })).await;
    }

    async fn pow_header(&self) -> Result<String, Error> {
        let v = self.json("chat/create_pow_challenge", &json!({ "target_path": "/api/v0/chat/completion" })).await?;
        let ch = v["data"]["biz_data"]["challenge"].clone();
        let s = |k: &str| ch[k].as_str().map(String::from).ok_or_else(|| api(format!("challenge missing {k}")));
        let (challenge, salt) = (s("challenge")?, s("salt")?);
        let expire_at = ch["expire_at"].as_i64().ok_or_else(|| api("challenge missing expire_at"))?;
        let difficulty = ch["difficulty"].as_f64().ok_or_else(|| api("challenge missing difficulty"))? as u64;
        let answer = tokio::task::spawn_blocking(move || pow::solve(&challenge, &salt, expire_at, difficulty))
            .await
            .map_err(api)?
            .ok_or_else(|| api("proof-of-work had no solution"))?;
        let payload = json!({
            "algorithm": ch["algorithm"], "challenge": ch["challenge"], "salt": ch["salt"],
            "answer": answer, "signature": ch["signature"], "target_path": ch["target_path"],
        });
        Ok(STANDARD.encode(payload.to_string()))
    }

    /// Start a completion; events arrive on the returned channel until it closes.
    pub async fn completion(
        &self,
        session_id: &str,
        parent_id: Option<&Value>,
        prompt: &str,
        thinking: bool,
        search: bool,
    ) -> Result<mpsc::Receiver<Result<Ev, Error>>, Error> {
        let body = json!({
            "chat_session_id": session_id,
            "parent_message_id": parent_id,
            "prompt": prompt,
            "ref_file_ids": [],
            "thinking_enabled": thinking,
            "search_enabled": search,
            "preempt": false,
        });
        let mut relogged = false;
        let resp = loop {
            let pow = self.pow_header().await?;
            match self.post("chat/completion", &body, Some(&pow), true).await {
                Err(Error::Unauthorized) if self.creds.is_some() && !relogged => {
                    relogged = true;
                    self.login().await?;
                }
                r => break r?,
            }
        };
        let (tx, rx) = mpsc::channel(64);
        tokio::spawn(async move {
            let mut stream = resp.bytes_stream();
            let mut parser = Parser::default();
            while let Some(chunk) = stream.next().await {
                let chunk = match chunk {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = tx.send(Err(api(e))).await;
                        return;
                    }
                };
                for ev in parser.feed(&String::from_utf8_lossy(&chunk)) {
                    if tx.send(ev).await.is_err() {
                        return;
                    }
                }
            }
        });
        Ok(rx)
    }
}

#[derive(Clone, Copy, Default)]
enum Kind {
    #[default]
    Text,
    Think,
    /// Search-status fragments ("Found 12 web pages"), not part of the answer.
    Skip,
}

impl Kind {
    /// Unknown fragment types count as answer text so a new type never silently drops a reply.
    fn of(fragment_type: &str) -> Kind {
        match fragment_type {
            t if t.starts_with("THINK") => Kind::Think,
            "SEARCH" => Kind::Skip,
            t if t.starts_with("TOOL") => Kind::Skip,
            _ => Kind::Text,
        }
    }
}

/// Incremental parser for DeepSeek's SSE stream (JSON-patch style `v`/`o`/`p` events).
#[derive(Default)]
struct Parser {
    buf: String,
    /// Kind of the fragment that plain `{"v": "..."}` appends continue.
    kind: Kind,
    /// Bytes of content already emitted, per fragment index.
    emitted: Vec<usize>,
}

impl Parser {
    fn feed(&mut self, chunk: &str) -> Vec<Result<Ev, Error>> {
        self.buf.push_str(&chunk.replace("\r\n", "\n"));
        let mut out = Vec::new();
        while let Some(i) = self.buf.find("\n\n") {
            let block: String = self.buf.drain(..i + 2).collect();
            let (mut event, mut data) = (None, Vec::new());
            for line in block.lines() {
                if let Some(e) = line.strip_prefix("event:") {
                    event = Some(e.trim().to_string());
                } else if let Some(d) = line.strip_prefix("data:") {
                    data.push(d.trim().to_string());
                }
            }
            let Ok(v) = serde_json::from_str::<Value>(&data.join("\n")) else { continue };
            self.event(event.as_deref(), &v, &mut out);
        }
        out
    }

    fn emit(&self, text: &str, out: &mut Vec<Result<Ev, Error>>) {
        if text.is_empty() {
            return;
        }
        match self.kind {
            Kind::Text => out.push(Ok(Ev::Text(text.into()))),
            Kind::Think => out.push(Ok(Ev::Think(text.into()))),
            Kind::Skip => {}
        }
    }

    /// Emit the not-yet-seen part of `frags`, which occupy indices `start..`.
    /// Works for appended fragments and for full-list replacements alike.
    fn fragments(&mut self, frags: &[Value], start: usize, out: &mut Vec<Result<Ev, Error>>) {
        for (j, f) in frags.iter().enumerate() {
            let idx = start + j;
            if self.emitted.len() <= idx {
                self.emitted.resize(idx + 1, 0);
            }
            self.kind = Kind::of(f["type"].as_str().unwrap_or(""));
            let content = f["content"].as_str().unwrap_or("");
            if let Some(rest) = content.get(self.emitted[idx]..) {
                self.emit(rest, out);
                self.emitted[idx] = content.len();
            }
        }
    }

    fn event(&mut self, event: Option<&str>, v: &Value, out: &mut Vec<Result<Ev, Error>>) {
        match event {
            Some("ready") => {
                out.push(Ok(Ev::Meta(v["response_message_id"].clone())));
                return;
            }
            Some("hint") => {
                // DeepSeek reports refusals here, e.g. rate limits, instead of failing the HTTP call.
                if v["type"].as_str() == Some("error") {
                    let msg = v["content"].as_str().unwrap_or("DeepSeek reported an error").to_string();
                    out.push(Err(if v["finish_reason"].as_str() == Some("rate_limit_reached") {
                        Error::RateLimited(msg)
                    } else {
                        Error::Api(msg)
                    }));
                }
                return;
            }
            Some(_) => return,
            None => {}
        }
        self.apply(v["p"].as_str(), v["o"].as_str(), &v["v"], out);
    }

    /// Apply one patch operation; `BATCH` carries sub-operations whose paths are relative to its own.
    fn apply(&mut self, path: Option<&str>, op: Option<&str>, val: &Value, out: &mut Vec<Result<Ev, Error>>) {
        if op == Some("BATCH") {
            for item in val.as_array().into_iter().flatten() {
                let sub = match (path, item["p"].as_str()) {
                    (Some(a), Some(b)) => Some(format!("{a}/{b}")),
                    (a, b) => a.or(b).map(String::from),
                };
                self.apply(sub.as_deref(), item["o"].as_str(), &item["v"], out);
            }
            return;
        }
        // Full snapshot.
        if let Some(frags) = val["response"]["fragments"].as_array() {
            self.emitted.clear();
            self.fragments(frags, 0, out);
        } else if path == Some("response/fragments") {
            if let Some(frags) = val.as_array() {
                // APPEND adds fragments at the end; anything else replaces the whole list.
                let start = if op == Some("APPEND") { self.emitted.len() } else { 0 };
                self.fragments(frags, start, out);
            }
        // Text continuing the current fragment.
        } else if let Some(s) = val.as_str() {
            if path.is_none_or(|p| p.ends_with("content")) && op.is_none_or(|o| o == "APPEND") {
                self.emit(s, out);
                if let Some(n) = self.emitted.last_mut() {
                    *n += s.len();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(input: &str) -> Vec<Ev> {
        Parser::default().feed(input).into_iter().map(Result::unwrap).collect()
    }

    #[test]
    fn parses_thinking_then_answer() {
        let sse = "event: ready\ndata: {\"response_message_id\":2}\n\n\
            data: {\"v\":{\"response\":{\"fragments\":[{\"type\":\"THINK\",\"content\":\"hm\"}]}}}\n\n\
            data: {\"p\":\"response/fragments/-1/content\",\"o\":\"APPEND\",\"v\":\"m\"}\n\n\
            data: {\"p\":\"response/fragments\",\"o\":\"APPEND\",\"v\":[{\"type\":\"RESPONSE\",\"content\":\"Hi\"}]}\n\n\
            data: {\"v\":\" there\"}\n\n\
            data: {\"p\":\"response/status\",\"o\":\"SET\",\"v\":\"FINISHED\"}\n\n\
            event: close\ndata: {}\n\n";
        assert_eq!(
            run(sse),
            vec![
                Ev::Meta(json!(2)),
                Ev::Think("hm".into()),
                Ev::Think("m".into()),
                Ev::Text("Hi".into()),
                Ev::Text(" there".into()),
            ]
        );
    }

    /// Captured from a live deepseek-reasoner reply: the answer arrives only inside a
    /// full `response/fragments` list that has no `o` field.
    #[test]
    fn full_fragment_list_without_op_yields_only_unseen_text() {
        let sse = "data: {\"v\":{\"response\":{\"fragments\":[{\"id\":2,\"type\":\"THINK\",\"content\":\"We\"}]}}}\n\n\
            data: {\"p\":\"response/fragments/-1/content\",\"o\":\"APPEND\",\"v\":\" need\"}\n\n\
            data: {\"v\":\" it\"}\n\n\
            data: {\"p\":\"response/fragments/-1/elapsed_secs\",\"o\":\"SET\",\"v\":0.27}\n\n\
            data: {\"p\":\"response/fragments\",\"v\":[{\"id\":2,\"type\":\"THINK\",\"content\":\"We need it\"},{\"id\":3,\"type\":\"RESPONSE\",\"content\":\"408\"}]}\n\n\
            data: {\"p\":\"response/status\",\"o\":\"SET\",\"v\":\"FINISHED\"}\n\n";
        assert_eq!(
            run(sse),
            vec![
                Ev::Think("We".into()),
                Ev::Think(" need".into()),
                Ev::Think(" it".into()),
                Ev::Text("408".into()),
            ]
        );
    }

    /// Captured from a live `-search` reply: the first answer word is inside a `response`
    /// BATCH, next to a SEARCH fragment whose status text must not leak into the answer.
    #[test]
    fn search_batch_keeps_leading_answer_text_and_skips_status() {
        let sse = "data: {\"v\":{\"response\":{\"fragments\":[{\"id\":2,\"type\":\"SEARCH\",\"content\":\"\"}]}}}\n\n\
            data: {\"p\":\"response/fragments/-1\",\"o\":\"BATCH\",\"v\":[{\"p\":\"queries\",\"v\":[]},{\"p\":\"results\",\"v\":[{\"url\":\"u\"}]}]}\n\n\
            data: {\"v\":[{\"p\":\"status\",\"v\":\"FINISHED\"},{\"p\":\"content\",\"v\":\"Found 12 web pages\"}]}\n\n\
            data: {\"p\":\"response\",\"o\":\"BATCH\",\"v\":[{\"p\":\"fragments\",\"v\":[{\"id\":2,\"type\":\"SEARCH\",\"content\":\"Found 12 web pages\"},{\"id\":3,\"type\":\"RESPONSE\",\"content\":\"The\"}]},{\"p\":\"has_pending_fragment\",\"v\":false}]}\n\n\
            data: {\"p\":\"response/fragments/-1/content\",\"o\":\"APPEND\",\"v\":\" latest\"}\n\n\
            data: {\"v\":\" is 1\"}\n\n";
        assert_eq!(
            run(sse),
            vec![Ev::Text("The".into()), Ev::Text(" latest".into()), Ev::Text(" is 1".into())]
        );
    }

    /// Captured live: search with thinking uses TOOL_SEARCH fragments, whose status text
    /// ("Found 20 web pages") is re-sent several times and must never reach the answer.
    #[test]
    fn tool_search_fragments_are_skipped_with_thinking_on() {
        let sse = "data: {\"v\":{\"response\":{\"fragments\":[{\"id\":2,\"type\":\"THINK\",\"content\":\"Need\"}]}}}\n\n\
            data: {\"p\":\"response\",\"o\":\"BATCH\",\"v\":[{\"p\":\"fragments\",\"v\":[{\"id\":2,\"type\":\"THINK\",\"content\":\"Need it\"},{\"id\":3,\"type\":\"TOOL_SEARCH\",\"status\":\"WIP\",\"content\":null}]}]}\n\n\
            data: {\"p\":\"response/fragments/-1\",\"o\":\"BATCH\",\"v\":[{\"p\":\"status\",\"v\":\"FINISHED\"},{\"p\":\"content\",\"v\":\"Found 20 web pages\"}]}\n\n\
            data: {\"p\":\"response/fragments/-1/content\",\"v\":\"Found 20 web pages\"}\n\n\
            data: {\"p\":\"response/fragments\",\"v\":[{\"id\":2,\"type\":\"THINK\",\"content\":\"Need it\"},{\"id\":3,\"type\":\"TOOL_SEARCH\",\"content\":\"Found 20 web pages\"},{\"id\":4,\"type\":\"RESPONSE\",\"content\":\"1.100\"}]}\n\n\
            data: {\"p\":\"response/fragments/-1/content\",\"o\":\"APPEND\",\"v\":\".1\"}\n\n";
        assert_eq!(
            run(sse),
            vec![
                Ev::Think("Need".into()),
                Ev::Think(" it".into()),
                Ev::Text("1.100".into()),
                Ev::Text(".1".into()),
            ]
        );
    }

    /// Captured live when the account is throttled: HTTP 200, no content, only a `hint` error.
    #[test]
    fn rate_limit_hint_becomes_an_error() {
        let sse = "event: ready\ndata: {\"response_message_id\":2}\n\n\
            event: hint\ndata: {\"type\":\"error\",\"content\":\"Messages too frequent. Try again later.\",\"clear_response\":true,\"finish_reason\":\"rate_limit_reached\"}\n\n\
            event: close\ndata: {\"click_behavior\":\"retry\"}\n\n";
        let evs = Parser::default().feed(sse);
        assert!(matches!(evs[0], Ok(Ev::Meta(_))));
        assert!(matches!(&evs[1], Err(Error::RateLimited(m)) if m.contains("too frequent")));
        assert_eq!(evs.len(), 2);
    }

    #[test]
    fn non_error_hints_are_ignored() {
        let evs = Parser::default().feed("event: hint\ndata: {\"type\":\"info\",\"content\":\"x\"}\n\n");
        assert!(evs.is_empty());
    }

    #[test]
    fn handles_events_split_across_chunks() {
        let mut p = Parser::default();
        assert!(p.feed("data: {\"v\":\"a").is_empty());
        let evs = p.feed("b\"}\n\n");
        assert_eq!(evs.len(), 1);
    }
}
