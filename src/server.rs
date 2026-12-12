//! OpenAI-compatible HTTP surface. Every request uses its own DeepSeek chat, deleted afterwards.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response, Sse, sse::Event},
    routing::{get, post},
};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::deepseek::{self, Client, Ev};
use crate::openai::{self, Call, ChatRequest};
use crate::tools::Splitter;

type Shared = Arc<Client>;
type Events = mpsc::Receiver<Result<Ev, deepseek::Error>>;

pub fn router(client: Shared) -> Router {
    Router::new()
        .route("/v1/models", get(|| async { Json(openai::models_list()) }))
        .route("/v1/chat/completions", post(chat))
        .with_state(client)
}

fn fail(status: StatusCode, msg: &str, kind: &str) -> Response {
    (status, Json(openai::error(msg, kind))).into_response()
}

fn upstream(e: deepseek::Error) -> Response {
    match e {
        deepseek::Error::Unauthorized => fail(StatusCode::UNAUTHORIZED, &e.to_string(), "authentication_error"),
        deepseek::Error::RateLimited(_) => fail(StatusCode::TOO_MANY_REQUESTS, &e.to_string(), "rate_limit_error"),
        e => fail(StatusCode::BAD_GATEWAY, &e.to_string(), "upstream_error"),
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

async fn chat(State(client): State<Shared>, body: Result<Json<ChatRequest>, axum::extract::rejection::JsonRejection>) -> Response {
    let req = match body {
        Ok(Json(r)) => r,
        Err(e) => return fail(StatusCode::BAD_REQUEST, &e.body_text(), "invalid_request_error"),
    };
    let Some((thinking, search)) = openai::model_flags(&req.model, req.thinking_override()) else {
        return fail(StatusCode::NOT_FOUND, &format!("model `{}` not found", req.model), "invalid_request_error");
    };
    let msgs = req.msgs();
    if msgs.last().is_none_or(|m| m.role != "user" && m.role != "tool") {
        return fail(StatusCode::BAD_REQUEST, "the last message must have role `user` or `tool`", "invalid_request_error");
    }
    let functions = req.functions();
    let known: Vec<String> = functions.iter().filter_map(|f| f["name"].as_str().map(String::from)).collect();
    let prompt = openai::render(&msgs, &functions, req.tool_choice.as_ref());

    let mut rx = match start(client, prompt, thinking, search).await {
        Ok(rx) => rx,
        Err(e) => return upstream(e),
    };
    // DeepSeek reports refusals (e.g. rate limits) inside a 200 stream. Catch them before a
    // streaming response is committed, so the client gets a real error status.
    let mut first = Vec::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            Err(e) => return upstream(e),
            Ok(Ev::Meta(_)) => first.push(ev),
            Ok(_) => {
                first.push(ev);
                break;
            }
        }
    }
    let rx = replay(first, rx);
    let id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    if req.stream {
        stream(rx, Splitter::new(known), id, req.model).into_response()
    } else {
        collect(rx, Splitter::new(known), &id, &req.model).await
    }
}

/// Put already-read events back in front of the rest of the stream.
fn replay(first: Vec<Result<Ev, deepseek::Error>>, mut rest: Events) -> Events {
    let (tx, rx) = mpsc::channel(64);
    tokio::spawn(async move {
        for ev in first {
            if tx.send(ev).await.is_err() {
                return;
            }
        }
        while let Some(ev) = rest.recv().await {
            if tx.send(ev).await.is_err() {
                return; // dropping `rest` tells the relay task to clean up
            }
        }
    });
    rx
}

/// Run one request in its own chat, deleted afterwards. All of it happens in a spawned task,
/// so a client that disconnects (cancelling the handler) can never skip the delete.
async fn start(client: Shared, prompt: String, thinking: bool, search: bool) -> Result<Events, deepseek::Error> {
    let (tx, rx) = mpsc::channel(64);
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let session = match client.create_session().await {
            Ok(id) => id,
            Err(e) => return drop(ready_tx.send(Err(e))),
        };
        match client.completion(&session, None, &prompt, thinking, search).await {
            Ok(mut upstream) => {
                let _ = ready_tx.send(Ok(()));
                loop {
                    tokio::select! {
                        ev = upstream.recv() => match ev {
                            Some(ev) => {
                                if tx.send(ev).await.is_err() {
                                    break;
                                }
                            }
                            None => break,
                        },
                        _ = tx.closed() => break, // caller went away
                    }
                }
            }
            Err(e) => drop(ready_tx.send(Err(e))),
        }
        client.delete_session(&session).await;
    });
    match ready_rx.await {
        Ok(Ok(())) => Ok(rx),
        Ok(Err(e)) => Err(e),
        Err(_) => Err(deepseek::Error::Api("request task ended unexpectedly".into())),
    }
}

async fn collect(mut rx: Events, mut split: Splitter, id: &str, model: &str) -> Response {
    let (mut text, mut think) = (String::new(), String::new());
    while let Some(ev) = rx.recv().await {
        match ev {
            Ok(Ev::Text(t)) => text.push_str(&split.feed(&t)),
            Ok(Ev::Think(t)) => think.push_str(&t),
            Ok(Ev::Meta(_)) => {}
            Err(e) => return upstream(e),
        }
    }
    let (rest, calls) = split.finish();
    text.push_str(&rest);
    Json(openai::completion(id, model, now(), &text, &think, &calls)).into_response()
}

fn stream(mut rx: Events, mut split: Splitter, id: String, model: String) -> impl IntoResponse {
    let (tx, out) = mpsc::channel::<Result<Event, Infallible>>(64);
    tokio::spawn(async move {
        let created = now();
        let send = |delta: Value, finish: Option<&str>| {
            tx.send(Ok(Event::default().data(openai::chunk(&id, &model, created, delta, finish).to_string())))
        };
        if send(json!({ "role": "assistant", "content": "" }), None).await.is_err() {
            return;
        }
        while let Some(ev) = rx.recv().await {
            let delta = match ev {
                Ok(Ev::Text(t)) => {
                    let shown = split.feed(&t);
                    if shown.is_empty() {
                        continue;
                    }
                    json!({ "content": shown })
                }
                Ok(Ev::Think(t)) => json!({ "reasoning_content": t }),
                Ok(Ev::Meta(_)) => continue,
                Err(e) => {
                    let _ = tx.send(Ok(Event::default().data(openai::error(&e.to_string(), "upstream_error").to_string()))).await;
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                    return;
                }
            };
            if send(delta, None).await.is_err() {
                return;
            }
        }
        let (rest, calls): (String, Vec<Call>) = split.finish();
        if !rest.is_empty() && send(json!({ "content": rest }), None).await.is_err() {
            return;
        }
        let finish = if calls.is_empty() {
            "stop"
        } else {
            if send(openai::calls_delta(&calls), None).await.is_err() {
                return;
            }
            "tool_calls"
        };
        let _ = send(json!({}), Some(finish)).await;
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });
    Sse::new(ReceiverStream::new(out)).keep_alive(axum::response::sse::KeepAlive::default())
}
