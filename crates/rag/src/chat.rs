//! Client for chat models behind an OpenAI-compatible endpoint: the executive (DeepSeek's
//! API here) and MeMo's memory (a local llama.cpp server).

use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

const MAX_ATTEMPTS: u32 = 6;

#[derive(Clone)]
pub struct Chat {
    http: reqwest::Client,
    base_url: String,
    api_key: String,
    model: String,
    thinking: Option<String>,
}

pub struct Reply {
    pub content: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
}

#[derive(Deserialize)]
struct Response {
    choices: Vec<Choice>,
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct Choice {
    message: Message,
}

#[derive(Deserialize)]
struct Message {
    content: Option<String>,
}

#[derive(Deserialize)]
struct Usage {
    prompt_tokens: u64,
    completion_tokens: u64,
}

/// The first complete JSON object in a model reply, from its first `{`. Text before it
/// (a preamble, a code fence) and after it (a stray brace, a second object, a comment) is
/// ignored: one malformed tail should not lose an otherwise valid reply. `None` if no
/// complete object of type `T` starts there.
pub fn first_json<T: DeserializeOwned>(text: &str) -> Option<T> {
    let start = text.find('{')?;
    serde_json::Deserializer::from_str(&text[start..])
        .into_iter::<T>()
        .next()?
        .ok()
}

impl Chat {
    /// From EXECUTIVE_BASE_URL, EXECUTIVE_API_KEY, EXECUTIVE_MODEL and EXECUTIVE_THINKING
    /// (`enabled` / `disabled`, sent as DeepSeek's `thinking` parameter; unset = not sent).
    pub fn from_env() -> Result<Self> {
        let var =
            |k: &str| std::env::var(k).with_context(|| format!("{k} not set (see .env.example)"));
        Ok(Self {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(240))
                .build()?,
            base_url: var("EXECUTIVE_BASE_URL")?.trim_end_matches('/').to_owned(),
            api_key: var("EXECUTIVE_API_KEY")?,
            model: var("EXECUTIVE_MODEL")?,
            thinking: match std::env::var("EXECUTIVE_THINKING")
                .ok()
                .filter(|v| !v.is_empty())
            {
                Some(v) if v == "enabled" || v == "disabled" => Some(v),
                Some(v) => bail!("EXECUTIVE_THINKING must be 'enabled' or 'disabled', not {v:?}"),
                None => None,
            },
        })
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// MeMo's memory model, served by llama.cpp: `{prefix}_BASE_URL` and `{prefix}_MODEL`
    /// (e.g. MEMO_OFFICIAL). Local server: no API key, no reasoning setting.
    pub fn memory_from_env(prefix: &str) -> Result<Self> {
        let var = |k: String| {
            std::env::var(&k).with_context(|| format!("{k} not set (see .env.example)"))
        };
        Ok(Self {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(240))
                .build()?,
            base_url: var(format!("{prefix}_BASE_URL"))?
                .trim_end_matches('/')
                .to_owned(),
            api_key: String::new(),
            model: var(format!("{prefix}_MODEL"))?,
            thinking: None,
        })
    }

    /// The model file a llama.cpp server is running (from its `/props`), to record which
    /// conversion answered.
    pub async fn server_file(&self) -> Result<String> {
        let root = self.base_url.trim_end_matches("/v1");
        let props: Value = self
            .http
            .get(format!("{root}/props"))
            .send()
            .await
            .with_context(|| format!("cannot reach {root}: is the server running?"))?
            .json()
            .await?;
        let path = props["model_path"].as_str().unwrap_or("unknown");
        Ok(path.rsplit('/').next().unwrap_or(path).to_owned())
    }

    /// The reasoning setting sent with every request (recorded with each run).
    pub fn thinking(&self) -> &str {
        self.thinking.as_deref().unwrap_or("provider default")
    }

    /// One chat completion. Retries rate limits, server errors and connection failures
    /// with exponential backoff; other errors (bad request, auth) fail at once.
    pub async fn complete(
        &self,
        messages: &[Value],
        temperature: f64,
        max_tokens: u32,
    ) -> Result<Reply> {
        self.request(messages, temperature, max_tokens, false, &Value::Null)
            .await
    }

    /// Same, with extra sampling parameters merged into the request (`top_p`, and llama.cpp's
    /// `top_k`, `repeat_penalty`…).
    pub async fn complete_with(
        &self,
        messages: &[Value],
        temperature: f64,
        max_tokens: u32,
        extra: &Value,
    ) -> Result<Reply> {
        self.request(messages, temperature, max_tokens, false, extra)
            .await
    }

    /// Same, constrained to return a JSON object (OpenAI-style `response_format`; the
    /// prompt must mention JSON).
    pub async fn complete_json(
        &self,
        messages: &[Value],
        temperature: f64,
        max_tokens: u32,
    ) -> Result<Reply> {
        self.request(messages, temperature, max_tokens, true, &Value::Null)
            .await
    }

    async fn request(
        &self,
        messages: &[Value],
        temperature: f64,
        max_tokens: u32,
        json_mode: bool,
        extra: &Value,
    ) -> Result<Reply> {
        let mut body = json!({
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        });
        // Reasoning models spend hidden tokens before answering, and those count toward
        // max_tokens: with thinking on, long contexts can exhaust the budget before any
        // answer is written.
        if let Some(t) = &self.thinking {
            body["thinking"] = json!({"type": t});
        }
        if json_mode {
            body["response_format"] = json!({"type": "json_object"});
        }
        if let Some(extra) = extra.as_object() {
            for (k, v) in extra {
                body[k] = v.clone();
            }
        }
        let mut last_err = String::new();
        for attempt in 0..MAX_ATTEMPTS {
            if attempt > 0 {
                tokio::time::sleep(Duration::from_secs(2u64.pow(attempt).min(60))).await;
            }
            let mut req = self
                .http
                .post(format!("{}/chat/completions", self.base_url));
            if !self.api_key.is_empty() {
                req = req.bearer_auth(&self.api_key);
            }
            let resp = match req.json(&body).send().await {
                Ok(r) => r,
                Err(e) => {
                    last_err = e.to_string();
                    continue;
                }
            };
            let status = resp.status();
            if status.is_success() {
                let r: Response = resp.json().await.context("unexpected chat response")?;
                let content = r
                    .choices
                    .into_iter()
                    .next()
                    .and_then(|c| c.message.content)
                    .unwrap_or_default();
                let (i, o) = r
                    .usage
                    .map_or((0, 0), |u| (u.prompt_tokens, u.completion_tokens));
                return Ok(Reply {
                    content,
                    input_tokens: i,
                    output_tokens: o,
                });
            }
            last_err = format!("{status} {}", resp.text().await.unwrap_or_default());
            if status.as_u16() != 429 && !status.is_server_error() {
                bail!("{}: {last_err}", self.model);
            }
        }
        bail!(
            "{} failed after {MAX_ATTEMPTS} attempts: {last_err}",
            self.model
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_json_recovers_a_valid_object_with_noise_around_it() {
        let parse = |t: &str| first_json::<Value>(t);
        // A real output: the object was closed early, then a stray field followed.
        let v =
            parse(r#"{"action": "search", "query": "USB current"}, "explanation": "x"}"#).unwrap();
        assert_eq!(
            (v["action"].as_str(), v["query"].as_str()),
            (Some("search"), Some("USB current"))
        );
        assert_eq!(parse("```json\n{\"a\": 1}\n```").unwrap()["a"], 1);
        assert_eq!(parse(r#"Sure: {"a": "}{"} {"b": 2}"#).unwrap()["a"], "}{");
        assert!(parse("no json here").is_none());
        assert!(parse(r#"{"a": 1"#).is_none()); // truncated
        assert!(first_json::<Vec<u8>>(r#"{"a": 1}"#).is_none()); // wrong shape
    }
}
