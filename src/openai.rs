//! OpenAI wire types, model names, and prompt rendering.

use std::collections::HashMap;

use serde::Deserialize;
use serde_json::{Value, json};

use crate::tools::render_call;

/// A function call made by the model.
#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: String,
    /// JSON text, as in the OpenAI API.
    pub arguments: String,
}

#[derive(Clone, Debug, Default)]
pub struct Msg {
    pub role: String,
    pub content: String,
    /// Calls an assistant message made.
    pub calls: Vec<Call>,
    /// For `tool` messages: the call this is the result of.
    pub call_id: Option<String>,
}

#[derive(Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<RawMsg>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// OpenAI-style effort: `"none"` turns thinking off, anything else turns it on.
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Alternative spellings some clients send: `{"effort": ...}` and DeepSeek's `{"type": ...}`.
    #[serde(default)]
    pub reasoning: Option<Value>,
    #[serde(default)]
    pub thinking: Option<Value>,
}

#[derive(Deserialize)]
pub struct RawMsg {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

impl ChatRequest {
    pub fn msgs(&self) -> Vec<Msg> {
        self.messages
            .iter()
            .map(|m| Msg {
                role: m.role.clone(),
                content: text_of(&m.content),
                calls: m.tool_calls.iter().flatten().filter_map(raw_call).collect(),
                call_id: m.tool_call_id.clone(),
            })
            .collect()
    }

    /// Whether the request explicitly turns thinking on or off, if it says anything.
    pub fn thinking_override(&self) -> Option<bool> {
        let from_type = |v: &Value| match v["type"].as_str()? {
            "enabled" => Some(true),
            "disabled" => Some(false),
            _ => None,
        };
        let from_effort = |e: &str| !matches!(e, "none" | "off" | "disabled" | "false");
        self.thinking
            .as_ref()
            .and_then(from_type)
            .or_else(|| self.reasoning_effort.as_deref().map(from_effort))
            .or_else(|| self.reasoning.as_ref().and_then(|r| r["effort"].as_str().map(from_effort)))
    }

    /// The `function` definitions the model may call. Empty when `tool_choice` is `none`.
    pub fn functions(&self) -> Vec<Value> {
        if self.tool_choice.as_ref().and_then(Value::as_str) == Some("none") {
            return Vec::new();
        }
        self.tools
            .iter()
            .flatten()
            .map(|t| t.get("function").unwrap_or(t).clone())
            .filter(|f| f["name"].is_string())
            .collect()
    }
}

fn raw_call(v: &Value) -> Option<Call> {
    let f = &v["function"];
    let arguments = match &f["arguments"] {
        Value::String(s) => s.clone(),
        Value::Null => "{}".into(),
        other => other.to_string(),
    };
    Some(Call {
        id: v["id"].as_str().unwrap_or_default().to_string(),
        name: f["name"].as_str()?.to_string(),
        arguments,
    })
}

/// `content` is a string or an array of parts; keep only the text parts.
fn text_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Models listed to clients: `(id, display name, description)`. The `-reasoner` names exist for
/// clients that cannot toggle thinking per request; they simply default it on.
pub const MODELS: [(&str, &str, &str); 4] = [
    ("deepseek-chat", "DeepSeek Chat", "Fast replies with thinking off. Send reasoning_effort to turn thinking on."),
    ("deepseek-reasoner", "DeepSeek Reasoner", "Same model as deepseek-chat with thinking on by default; reasoning is returned in reasoning_content."),
    ("deepseek-chat-search", "DeepSeek Chat + Search", "Web search on, thinking off. Send reasoning_effort to turn thinking on."),
    ("deepseek-reasoner-search", "DeepSeek Reasoner + Search", "Web search on and thinking on by default."),
];

/// Returns `(thinking, search)` for a request. Thinking is off unless the request turns it on,
/// except for the legacy `deepseek-reasoner*` names, which default it on.
pub fn model_flags(model: &str, thinking_override: Option<bool>) -> Option<(bool, bool)> {
    let (default_thinking, search) = match model {
        "deepseek-chat" => (false, false),
        "deepseek-chat-search" => (false, true),
        "deepseek-reasoner" => (true, false),
        "deepseek-reasoner-search" => (true, true),
        _ => return None,
    };
    Some((thinking_override.unwrap_or(default_thinking), search))
}

fn preamble(functions: &[Value], choice: Option<&Value>) -> String {
    let defs: Vec<String> = functions.iter().map(Value::to_string).collect();
    let example = render_call(&Call {
        id: String::new(),
        name: "FUNCTION_NAME".into(),
        arguments: json!({ "PARAM": "value" }).to_string(),
    });
    let mut s = format!(
        "# Function calling\n\
         You can call the functions below to take actions. Each is a JSON object with a name, a description and a JSON-schema `parameters`.\n\n\
         <functions>\n{}\n</functions>\n\n\
         To call functions, write a block in exactly this format (one `invoke` per call; use string=\"true\" for text values, string=\"false\" for numbers, booleans, arrays and objects written as JSON; write the value raw, with no escaping):\n\
         {example}\n\n\
         Rules:\n\
         - Calling a function is the only way you can read files, write files, run commands or otherwise act. Never claim you did something unless you called the function for it.\n\
         - You may write one short sentence before the block. After the block, stop. The results come back in the next turn inside a <tool_result> block. Never invent results.\n\
         - If no function is needed, answer normally.\n",
        defs.join("\n")
    );
    match choice {
        Some(Value::String(c)) if c == "required" => {
            s.push_str("- You MUST call at least one function in your next reply.\n");
        }
        Some(c) if c["function"]["name"].is_string() => {
            s.push_str(&format!(
                "- You MUST call the function `{}` in your next reply.\n",
                c["function"]["name"].as_str().unwrap_or_default()
            ));
        }
        _ => {}
    }
    s.push('\n');
    s
}

/// Render the conversation as one prompt. A lone plain user message is sent verbatim.
pub fn render(msgs: &[Msg], functions: &[Value], choice: Option<&Value>) -> String {
    if functions.is_empty() {
        if let [m] = msgs {
            if m.role == "user" {
                return m.content.clone();
            }
        }
    }
    let mut out = if functions.is_empty() { String::new() } else { preamble(functions, choice) };
    let names: HashMap<&str, &str> = msgs
        .iter()
        .flat_map(|m| m.calls.iter())
        .map(|c| (c.id.as_str(), c.name.as_str()))
        .collect();
    for m in msgs {
        match m.role.as_str() {
            "tool" => {
                let name = m.call_id.as_deref().and_then(|id| names.get(id)).copied().unwrap_or("");
                out.push_str(&format!("<tool_result name=\"{name}\">\n{}\n</tool_result>\n\n", m.content));
            }
            "assistant" => {
                out.push_str("Assistant:");
                if !m.content.is_empty() {
                    out.push_str(&format!(" {}", m.content));
                }
                for c in &m.calls {
                    out.push_str(&format!("\n{}", render_call(c)));
                }
                out.push_str("\n\n");
            }
            role => {
                let label = match role {
                    "system" | "developer" => "System",
                    "user" => "User",
                    other => other,
                };
                out.push_str(&format!("{label}: {}\n\n", m.content));
            }
        }
    }
    out.push_str("Assistant:");
    out
}

pub fn models_list() -> Value {
    json!({
        "object": "list",
        "data": MODELS.iter().map(|(id, name, description)| json!({
            "id": id, "object": "model", "created": 0, "owned_by": "deepseek",
            "name": name, "description": description,
        })).collect::<Vec<_>>(),
    })
}

fn tool_calls_json(calls: &[Call], with_index: bool) -> Value {
    Value::Array(
        calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut v = json!({
                    "id": c.id, "type": "function",
                    "function": { "name": c.name, "arguments": c.arguments },
                });
                if with_index {
                    v["index"] = json!(i);
                }
                v
            })
            .collect(),
    )
}

pub fn chunk(id: &str, model: &str, created: u64, delta: Value, finish: Option<&str>) -> Value {
    json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }],
    })
}

/// Streaming delta carrying complete tool calls.
pub fn calls_delta(calls: &[Call]) -> Value {
    json!({ "tool_calls": tool_calls_json(calls, true) })
}

pub fn completion(id: &str, model: &str, created: u64, content: &str, reasoning: &str, calls: &[Call]) -> Value {
    let mut message = json!({
        "role": "assistant",
        "content": if content.is_empty() && !calls.is_empty() { Value::Null } else { json!(content) },
    });
    if !reasoning.is_empty() {
        message["reasoning_content"] = json!(reasoning);
    }
    if !calls.is_empty() {
        message["tool_calls"] = tool_calls_json(calls, false);
    }
    json!({
        "id": id, "object": "chat.completion", "created": created, "model": model,
        "choices": [{
            "index": 0, "message": message,
            "finish_reason": if calls.is_empty() { "stop" } else { "tool_calls" },
        }],
        "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 },
    })
}

pub fn error(message: &str, kind: &str) -> Value {
    json!({ "error": { "message": message, "type": kind, "code": null } })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(role: &str, content: &str) -> Msg {
        Msg { role: role.into(), content: content.into(), ..Default::default() }
    }

    fn write_fn() -> Value {
        json!({ "name": "write", "description": "write a file", "parameters": { "type": "object" } })
    }

    #[test]
    fn renders_lone_user_message_verbatim() {
        assert_eq!(render(&[m("user", "hi")], &[], None), "hi");
    }

    #[test]
    fn renders_transcript() {
        let p = render(&[m("system", "be brief"), m("user", "hi")], &[], None);
        assert_eq!(p, "System: be brief\n\nUser: hi\n\nAssistant:");
    }

    #[test]
    fn tools_add_preamble_and_replay_calls_and_results() {
        let call = Call { id: "call_1".into(), name: "write".into(), arguments: "{\"path\":\"A.java\"}".into() };
        let msgs = [
            m("user", "make A.java"),
            Msg { role: "assistant".into(), calls: vec![call], ..Default::default() },
            Msg { role: "tool".into(), content: "ok".into(), call_id: Some("call_1".into()), ..Default::default() },
        ];
        let p = render(&msgs, &[write_fn()], None);
        assert!(p.starts_with("# Function calling"));
        assert!(p.contains("\"name\":\"write\""));
        assert!(p.contains("Assistant:\n<｜｜DSML｜｜ calls>"));
        assert!(p.contains("parameter name=\"path\" string=\"true\">A.java</"));
        assert!(p.contains("<tool_result name=\"write\">\nok\n</tool_result>"));
        assert!(p.ends_with("Assistant:"));
    }

    #[test]
    fn tool_choice_none_hides_functions_and_required_is_stated() {
        let req: ChatRequest = serde_json::from_value(json!({
            "model": "deepseek-chat", "messages": [{"role": "user", "content": "x"}],
            "tools": [{"type": "function", "function": write_fn()}], "tool_choice": "none"
        }))
        .unwrap();
        assert!(req.functions().is_empty());
        let p = render(&[m("user", "x")], &[write_fn()], Some(&json!("required")));
        assert!(p.contains("MUST call at least one function"));
    }

    #[test]
    fn parses_assistant_tool_calls_with_null_content() {
        let req: ChatRequest = serde_json::from_value(json!({
            "model": "deepseek-chat",
            "messages": [{"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "write", "arguments": "{\"a\":1}"}}]}]
        }))
        .unwrap();
        let msgs = req.msgs();
        assert_eq!(msgs[0].calls, vec![Call { id: "c1".into(), name: "write".into(), arguments: "{\"a\":1}".into() }]);
    }

    #[test]
    fn models_list_keeps_standard_fields_and_adds_descriptions() {
        let v = models_list();
        let ids: Vec<&str> = v["data"].as_array().unwrap().iter().filter_map(|m| m["id"].as_str()).collect();
        assert_eq!(ids, ["deepseek-chat", "deepseek-reasoner", "deepseek-chat-search", "deepseek-reasoner-search"]);
        for m in v["data"].as_array().unwrap() {
            assert_eq!(m["object"], "model");
            assert!(m["created"].is_number() && m["owned_by"].is_string());
            assert!(!m["description"].as_str().unwrap().is_empty());
            assert!(model_flags(m["id"].as_str().unwrap(), None).is_some(), "every listed model must be accepted");
        }
    }

    #[test]
    fn model_flags_default_and_overrides() {
        assert_eq!(model_flags("deepseek-chat", None), Some((false, false)));
        assert_eq!(model_flags("deepseek-chat-search", None), Some((false, true)));
        assert_eq!(model_flags("deepseek-chat", Some(true)), Some((true, false)));
        assert_eq!(model_flags("deepseek-chat-search", Some(true)), Some((true, true)));
        // Legacy names default thinking on, but an explicit "off" still wins.
        assert_eq!(model_flags("deepseek-reasoner", None), Some((true, false)));
        assert_eq!(model_flags("deepseek-reasoner-search", Some(false)), Some((false, true)));
        assert_eq!(model_flags("gpt-4", None), None);
    }

    fn req(extra: Value) -> ChatRequest {
        let mut v = json!({ "model": "deepseek-chat", "messages": [{"role": "user", "content": "x"}] });
        v.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn thinking_override_reads_all_spellings() {
        assert_eq!(req(json!({})).thinking_override(), None);
        assert_eq!(req(json!({"reasoning_effort": "high"})).thinking_override(), Some(true));
        assert_eq!(req(json!({"reasoning_effort": "none"})).thinking_override(), Some(false));
        assert_eq!(req(json!({"reasoning": {"effort": "low"}})).thinking_override(), Some(true));
        assert_eq!(req(json!({"thinking": {"type": "enabled"}})).thinking_override(), Some(true));
        assert_eq!(req(json!({"thinking": {"type": "disabled"}, "reasoning_effort": "high"})).thinking_override(), Some(false));
        assert_eq!(req(json!({"thinking": {"type": "auto"}})).thinking_override(), None);
    }

    #[test]
    fn content_parts_are_joined() {
        let r: ChatRequest = serde_json::from_value(json!({
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]
        }))
        .unwrap();
        assert_eq!(r.msgs()[0].content, "a\nb");
    }
}
