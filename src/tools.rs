//! Tool-call markup shared by the prompt (what we ask the model to write) and the
//! parser (turning the model's streamed text back into OpenAI tool calls).
//!
//! Two formats are accepted: DeepSeek's native DSML, which the web model prefers, and a
//! plain `<tool_call>{json}</tool_call>` form.

use serde_json::{Map, Value};

use crate::openai::Call;

const BAR: &str = "｜｜";

fn tag(close: bool, name: &str) -> String {
    format!("<{}{BAR}DSML{BAR} {name}", if close { "/" } else { "" })
}

pub fn dsml_open() -> String {
    format!("{}>", tag(false, "calls"))
}

fn dsml_close() -> String {
    format!("{}>", tag(true, "calls"))
}

const JSON_OPEN: &str = "<tool_call>";
const JSON_CLOSE: &str = "</tool_call>";

#[derive(Clone, Copy, PartialEq)]
enum Fmt {
    Json,
    Dsml,
}

impl Fmt {
    fn open(self) -> String {
        match self {
            Fmt::Json => JSON_OPEN.into(),
            Fmt::Dsml => dsml_open(),
        }
    }
    fn close(self) -> String {
        match self {
            Fmt::Json => JSON_CLOSE.into(),
            Fmt::Dsml => dsml_close(),
        }
    }
}

/// Render a call the way we ask the model to write it (used when replaying history).
pub fn render_call(c: &Call) -> String {
    let args: Map<String, Value> = serde_json::from_str(&c.arguments).unwrap_or_default();
    let mut s = format!("{}\n{} name=\"{}\">\n", dsml_open(), tag(false, "invoke"), c.name);
    for (k, v) in &args {
        let (raw, is_str) = match v {
            Value::String(x) => (x.clone(), true),
            other => (other.to_string(), false),
        };
        s.push_str(&format!(
            "{} name=\"{k}\" string=\"{is_str}\">{raw}</{BAR}DSML{BAR} parameter>\n",
            tag(false, "parameter")
        ));
    }
    s.push_str(&format!("{}>\n{}", tag(true, "invoke"), dsml_close()));
    s
}

/// Splits streamed model text into plain text and tool calls.
/// With no known functions it passes text through untouched.
pub struct Splitter {
    known: Vec<String>,
    buf: String,
    in_call: Option<Fmt>,
    calls: Vec<Call>,
}

impl Splitter {
    pub fn new(known: Vec<String>) -> Self {
        Splitter { known, buf: String::new(), in_call: None, calls: Vec::new() }
    }

    /// Feed a chunk; returns the text that is safe to show now.
    pub fn feed(&mut self, s: &str) -> String {
        if self.known.is_empty() {
            return s.to_string();
        }
        self.buf.push_str(s);
        let mut out = String::new();
        loop {
            if let Some(fmt) = self.in_call {
                // A closing tag can also appear inside an argument (e.g. file contents), so
                // only accept the first one whose body parses; otherwise keep waiting.
                let close = fmt.close();
                let (mut from, mut done) = (0, None);
                while let Some(off) = self.buf[from..].find(&close) {
                    let i = from + off;
                    let parsed = self.parse(fmt, &self.buf[..i]);
                    if !parsed.is_empty() {
                        done = Some((i, parsed));
                        break;
                    }
                    from = i + close.len();
                }
                let Some((i, parsed)) = done else { break };
                self.buf.drain(..i + close.len());
                self.in_call = None;
                self.calls.extend(parsed);
            } else if let Some((i, fmt)) = self.find_open() {
                out.push_str(&self.buf[..i]);
                self.buf.drain(..i + fmt.open().len());
                self.in_call = Some(fmt);
            } else {
                // Hold back a trailing fragment that might be the start of an opening tag.
                let cut = self.buf.len() - self.held_back();
                out.push_str(&self.buf[..cut]);
                self.buf.drain(..cut);
                break;
            }
        }
        self.quiet(out)
    }

    /// End of stream: flush what is left and return all calls found.
    pub fn finish(mut self) -> (String, Vec<Call>) {
        if self.known.is_empty() {
            return (String::new(), Vec::new());
        }
        let mut text = String::new();
        if let Some(fmt) = self.in_call {
            // Unterminated block: accept it if it parses, otherwise show it as text.
            let parsed = self.parse(fmt, &self.buf);
            if parsed.is_empty() {
                text = format!("{}{}", fmt.open(), self.buf);
            } else {
                self.calls.extend(parsed);
            }
        } else {
            text = std::mem::take(&mut self.buf);
        }
        let text = self.quiet(text);
        (text, self.calls)
    }

    /// Earliest opening tag in the buffer.
    fn find_open(&self) -> Option<(usize, Fmt)> {
        [Fmt::Json, Fmt::Dsml]
            .into_iter()
            .filter_map(|f| self.buf.find(&f.open()).map(|i| (i, f)))
            .min_by_key(|(i, _)| *i)
    }

    /// Bytes at the end of the buffer that are a proper prefix of an opening tag.
    fn held_back(&self) -> usize {
        [Fmt::Json, Fmt::Dsml]
            .into_iter()
            .map(|f| {
                let open = f.open();
                (1..open.len())
                    .rev()
                    .filter(|&k| open.is_char_boundary(k))
                    .find(|&k| self.buf.ends_with(&open[..k]))
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0)
    }

    /// Whitespace between or after call blocks is not content.
    fn quiet(&self, text: String) -> String {
        if !self.calls.is_empty() && text.trim().is_empty() { String::new() } else { text }
    }

    fn parse(&self, fmt: Fmt, body: &str) -> Vec<Call> {
        let found = match fmt {
            Fmt::Json => parse_json(body).into_iter().collect(),
            // A block cut short by an early close tag must not count as a complete call.
            Fmt::Dsml if body.trim_end().ends_with(&format!("{}>", tag(true, "invoke"))) => parse_dsml(body),
            Fmt::Dsml => Vec::new(),
        };
        found
            .into_iter()
            .filter(|(name, _)| self.known.iter().any(|k| k == name))
            .map(|(name, arguments)| Call {
                id: format!("call_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]),
                name,
                arguments,
            })
            .collect()
    }
}

fn parse_json(body: &str) -> Option<(String, String)> {
    let v: Value = serde_json::from_str(body.trim())
        .or_else(|_| serde_json::from_str(&escape_raw_newlines(body.trim())))
        .ok()?;
    let name = v["name"].as_str()?.to_string();
    let args = if v["arguments"].is_null() { &v["parameters"] } else { &v["arguments"] };
    let arguments = match args {
        Value::String(s) => s.clone(),
        Value::Null => "{}".into(),
        other => other.to_string(),
    };
    Some((name, arguments))
}

/// `<invoke name="f"><parameter name="p" string="true|false">value</parameter></invoke>`, repeated.
fn parse_dsml(body: &str) -> Vec<(String, String)> {
    let (inv_open, inv_close) = (format!("{} name=\"", tag(false, "invoke")), format!("{}>", tag(true, "invoke")));
    let (par_open, par_close) = (format!("{} name=\"", tag(false, "parameter")), format!("{}>", tag(true, "parameter")));
    let mut calls = Vec::new();
    let mut rest = body;
    while let Some(i) = rest.find(&inv_open) {
        rest = &rest[i + inv_open.len()..];
        let Some(q) = rest.find('"') else { break };
        let name = rest[..q].to_string();
        let end = rest.find(&inv_close).unwrap_or(rest.len());
        let mut inv = &rest[q..end];
        let mut args = Map::new();
        while let Some(j) = inv.find(&par_open) {
            inv = &inv[j + par_open.len()..];
            let Some(q2) = inv.find('"') else { break };
            let pname = inv[..q2].to_string();
            let Some(gt) = inv[q2..].find('>') else { break };
            let is_json = inv[q2..q2 + gt].contains("string=\"false\"");
            let vstart = q2 + gt + 1;
            let vend = inv[vstart..].find(&par_close).map_or(inv.len(), |x| vstart + x);
            let raw = &inv[vstart..vend];
            let value = if is_json {
                serde_json::from_str(raw.trim()).unwrap_or_else(|_| Value::String(raw.into()))
            } else {
                Value::String(raw.into())
            };
            args.insert(pname, value);
            inv = &inv[vend..];
        }
        calls.push((name, Value::Object(args).to_string()));
        rest = &rest[end..];
    }
    calls
}

/// Models often put literal newlines inside JSON strings (e.g. file contents); escape them.
fn escape_raw_newlines(s: &str) -> String {
    let (mut out, mut in_str, mut esc) = (String::with_capacity(s.len()), false, false);
    for c in s.chars() {
        match (in_str, esc, c) {
            (true, true, _) => {
                esc = false;
                out.push(c);
            }
            (true, false, '\\') => {
                esc = true;
                out.push(c);
            }
            (true, false, '"') => {
                in_str = false;
                out.push(c);
            }
            (true, false, '\n') => out.push_str("\\n"),
            (true, false, '\r') => out.push_str("\\r"),
            (true, false, '\t') => out.push_str("\\t"),
            (false, _, '"') => {
                in_str = true;
                out.push(c);
            }
            _ => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn splitter() -> Splitter {
        Splitter::new(vec!["write".into(), "bash".into()])
    }

    fn run(chunks: &[&str]) -> (String, Vec<Call>) {
        let mut s = splitter();
        let mut text = String::new();
        for c in chunks {
            text.push_str(&s.feed(c));
        }
        let (rest, calls) = s.finish();
        (text + &rest, calls)
    }

    /// Characters, one per chunk: the worst case for tag splitting and UTF-8 boundaries.
    fn run_per_char(s: &str) -> (String, Vec<Call>) {
        let chunks: Vec<String> = s.chars().map(String::from).collect();
        run(&chunks.iter().map(String::as_str).collect::<Vec<_>>())
    }

    /// The exact text the live model produced for a Java file request.
    fn live_dsml() -> String {
        let b = BAR;
        format!(
            "I'll create it.\n\n<{b}DSML{b} calls>\n<{b}DSML{b} invoke name=\"write\">\n\
             <{b}DSML{b} parameter name=\"path\" string=\"true\">/tmp/x/HelloWorld.java</{b}DSML{b} parameter>\n\
             <{b}DSML{b} parameter name=\"content\" string=\"true\">public class HelloWorld {{\n    void m() {{ System.out.println(\"hi\"); }}\n}}\n</{b}DSML{b} parameter>\n\
             </{b}DSML{b} invoke>\n</{b}DSML{b} calls>"
        )
    }

    #[test]
    fn passes_plain_text_through() {
        let (t, c) = run(&["Hello ", "there <b>friend</b>"]);
        assert_eq!((t.as_str(), c.len()), ("Hello there <b>friend</b>", 0));
    }

    #[test]
    fn without_known_functions_nothing_is_interpreted() {
        let mut s = Splitter::new(vec![]);
        assert_eq!(s.feed("<tool_call>{}</tool_call>"), "<tool_call>{}</tool_call>");
    }

    #[test]
    fn parses_live_dsml_even_when_split_one_char_at_a_time() {
        let (t, c) = run_per_char(&live_dsml());
        assert_eq!(t, "I'll create it.\n\n");
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].name, "write");
        let args: Value = serde_json::from_str(&c[0].arguments).unwrap();
        assert_eq!(args["path"], "/tmp/x/HelloWorld.java");
        assert_eq!(args["content"], "public class HelloWorld {\n    void m() { System.out.println(\"hi\"); }\n}\n");
    }

    #[test]
    fn dsml_multiple_invokes_and_typed_parameters() {
        let b = BAR;
        let s = format!(
            "<{b}DSML{b} calls><{b}DSML{b} invoke name=\"bash\"><{b}DSML{b} parameter name=\"command\" string=\"true\">ls</{b}DSML{b} parameter>\
             <{b}DSML{b} parameter name=\"timeout\" string=\"false\">30</{b}DSML{b} parameter></{b}DSML{b} invoke>\
             <{b}DSML{b} invoke name=\"write\"><{b}DSML{b} parameter name=\"path\">a</{b}DSML{b} parameter></{b}DSML{b} invoke></{b}DSML{b} calls>"
        );
        let (_, c) = run(&[&s]);
        assert_eq!(c.len(), 2);
        let a: Value = serde_json::from_str(&c[0].arguments).unwrap();
        assert_eq!((a["command"].clone(), a["timeout"].clone()), (Value::from("ls"), Value::from(30)));
        assert_eq!(c[1].name, "write");
    }

    #[test]
    fn partial_dsml_prefix_is_released_when_it_is_not_a_tag() {
        let b = BAR;
        let (t, c) = run_per_char(&format!("a <{b}x b"));
        assert_eq!((t, c.len()), (format!("a <{b}x b"), 0));
    }

    #[test]
    fn json_format_still_works_split_across_chunks() {
        let (t, c) = run(&["Creating it.\n<tool", "_call>{\"name\":\"wri", "te\",\"arguments\":{\"path\":\"A.java\"}}</tool_", "call>"]);
        assert_eq!(t, "Creating it.\n");
        assert_eq!((c[0].name.as_str(), c[0].arguments.as_str()), ("write", "{\"path\":\"A.java\"}"));
        assert!(c[0].id.starts_with("call_"));
    }

    #[test]
    fn extracts_multiple_json_calls_and_ignores_whitespace_between() {
        let (t, c) = run(&["<tool_call>{\"name\":\"bash\",\"arguments\":{}}</tool_call>\n<tool_call>{\"name\":\"write\",\"arguments\":{}}</tool_call>\n"]);
        assert_eq!((t.as_str(), c.len()), ("", 2));
    }

    #[test]
    fn held_back_prefix_is_released_when_it_is_not_a_tag() {
        let (t, _) = run(&["a <tool", "box> b"]);
        assert_eq!(t, "a <toolbox> b");
    }

    #[test]
    fn unknown_function_stays_as_text() {
        let (t, c) = run(&["<tool_call>{\"name\":\"rm_rf\",\"arguments\":{}}</tool_call>"]);
        assert_eq!(c.len(), 0);
        assert!(t.contains("rm_rf"));
    }

    #[test]
    fn repairs_raw_newlines_inside_json_strings() {
        let (_, c) = run(&["<tool_call>{\"name\":\"write\",\"arguments\":{\"content\":\"class A {\n}\n\"}}</tool_call>"]);
        let args: Value = serde_json::from_str(&c[0].arguments).unwrap();
        assert_eq!(args["content"], "class A {\n}\n");
    }

    #[test]
    fn accepts_unterminated_blocks_at_end() {
        let (_, c) = run(&["<tool_call>{\"name\":\"bash\",\"arguments\":{\"command\":\"ls\"}}"]);
        assert_eq!(c.len(), 1);
        let unterminated = live_dsml().replace(&dsml_close(), "");
        assert_eq!(run(&[&unterminated]).1.len(), 1);
    }

    #[test]
    fn close_tag_inside_an_argument_does_not_end_the_call() {
        let (t, c) = run(&["<tool_call>{\"name\":\"write\",\"arguments\":{\"content\":\"a </tool_call> b\"}}</tool_call>"]);
        assert_eq!(t, "");
        let args: Value = serde_json::from_str(&c[0].arguments).unwrap();
        assert_eq!(args["content"], "a </tool_call> b");

        let b = BAR;
        let dsml = format!(
            "<{b}DSML{b} calls><{b}DSML{b} invoke name=\"write\"><{b}DSML{b} parameter name=\"content\" string=\"true\">x </{b}DSML{b} calls> y</{b}DSML{b} parameter></{b}DSML{b} invoke></{b}DSML{b} calls>"
        );
        let (_, c) = run_per_char(&dsml);
        assert_eq!(c.len(), 1);
        let args: Value = serde_json::from_str(&c[0].arguments).unwrap();
        assert_eq!(args["content"], format!("x </{b}DSML{b} calls> y"));
    }

    #[test]
    fn unparseable_block_is_returned_as_text() {
        let (t, c) = run(&["<tool_call>not json</tool_call>"]);
        assert_eq!(c.len(), 0);
        assert_eq!(t, "<tool_call>not json</tool_call>");
    }

    #[test]
    fn rendered_calls_parse_back_to_the_same_call() {
        let call = Call { id: "c".into(), name: "write".into(), arguments: "{\"path\":\"a\",\"n\":3}".into() };
        let (_, c) = run(&[&render_call(&call)]);
        assert_eq!(c.len(), 1);
        let (a, b): (Value, Value) = (serde_json::from_str(&c[0].arguments).unwrap(), serde_json::from_str(&call.arguments).unwrap());
        assert_eq!(a, b);
    }
}
