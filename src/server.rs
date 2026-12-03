//! OpenAI-compatible HTTP server.
//!
//! Endpoints:
//!   GET  /health
//!   GET  /v1/models
//!   POST /v1/completions        (raw prompt → continuation; used for HumanEval)
//!   POST /v1/chat/completions   (messages → chat template → reply)
//! Both POST endpoints support `"stream": true` (server-sent events).
//!
//! Architecture:
//!
//!   HTTP handlers (tokio, many) ──Job──▶ engine thread (one, owns the model)
//!          ▲                                    │
//!          └────── Event::Text / Done ──────────┘   (one channel per request)
//!
//! The model runs on a single dedicated OS thread, not inside tokio: a forward
//! pass is seconds of CPU work and would block the async runtime (ch. 3 makes
//! the same argument for keeping the dispatch loop out of async). Requests are
//! served one at a time, first come first served. There is no batching yet.
//! If a client disconnects, its event channel closes, the engine's next send
//! fails, and generation stops (ch. 23: notice cancellation promptly).

use crate::chat::{ChatTemplate, Message};
use crate::config::Config;
use crate::engine::{self, Finish, GenParams};
use crate::model::{LoadOptions, Model};
use crate::sampler::SamplerConfig;
use crate::weights::{self, Weights};
use anyhow::{Result, anyhow};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::ReceiverStream;

pub const MODEL_NAME: &str = "Maincoder-1B";

// ---------- engine thread ----------

struct Job {
    prompt_ids: Vec<u32>,
    params: GenParams,
    events: mpsc::Sender<Event>,
}

enum Event {
    Text(String),
    Done { finish: Finish, prompt_tokens: usize, completion_tokens: usize },
    Error(String),
}

fn spawn_engine(model_dir: PathBuf, tokenizer: Tokenizer, opts: LoadOptions) -> Result<std::sync::mpsc::Sender<Job>> {
    let (job_tx, job_rx) = std::sync::mpsc::channel::<Job>();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<()>>();

    std::thread::Builder::new().name("engine".into()).spawn(move || {
        // The mmap, parsed weights and model all live on this thread's stack
        // for the life of the server, so the borrowed views stay valid.
        let load = || -> Result<_> {
            let cfg = Config::load(&model_dir.join("config.json"))?;
            let mmap = weights::mmap_file(&model_dir.join("model.safetensors"), opts.lock && !opts.int8)?;
            Ok((cfg, mmap))
        };
        let (cfg, mmap) = match load() {
            Ok(x) => x,
            Err(e) => return drop(ready_tx.send(Err(e))),
        };
        let model = match Weights::parse(&mmap).and_then(|w| Model::load(cfg, &w, opts)) {
            Ok(m) => m,
            Err(e) => return drop(ready_tx.send(Err(e))),
        };
        let _ = ready_tx.send(Ok(()));

        for job in job_rx {
            let started = Instant::now();
            let events = job.events.clone();
            let result = engine::generate(&model, &tokenizer, &job.prompt_ids, job.params, |piece| {
                events.blocking_send(Event::Text(piece.to_string())).is_ok()
            });
            match result {
                Ok(out) => {
                    let n = out.token_ids.len();
                    let decode: f64 = out.step_secs.iter().sum();
                    eprintln!(
                        "request: {} prompt tokens, {} generated, prefill {:.2}s, decode {:.2} tok/s, total {:.2}s, finish {:?}",
                        out.prompt_tokens,
                        n,
                        out.prefill_secs,
                        out.step_secs.len() as f64 / decode.max(1e-9),
                        started.elapsed().as_secs_f64(),
                        out.finish
                    );
                    let _ = job.events.blocking_send(Event::Done {
                        finish: out.finish,
                        prompt_tokens: out.prompt_tokens,
                        completion_tokens: n,
                    });
                }
                Err(e) => {
                    let _ = job.events.blocking_send(Event::Error(format!("{e:#}")));
                }
            }
        }
    })?;

    ready_rx.recv().map_err(|_| anyhow!("engine thread died during load"))??;
    Ok(job_tx)
}

// ---------- HTTP layer ----------

struct AppState {
    jobs: std::sync::mpsc::Sender<Job>,
    tokenizer: Tokenizer,
    template: ChatTemplate,
    eos: u32,
    im_end: u32,
    max_ctx: usize,
    next_id: AtomicU64,
    /// Requests admitted and not yet finished (running + queued).
    in_flight: AtomicUsize,
    max_in_flight: usize,
}

type Shared = Arc<AppState>;

/// Counts a request as in flight until dropped (when the response, or the SSE
/// stream task, finishes).
struct Admitted(Shared);

impl Drop for Admitted {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

pub async fn serve(model_dir: PathBuf, addr: String, opts: LoadOptions, max_in_flight: usize) -> Result<()> {
    let cfg = Config::load(&model_dir.join("config.json"))?;
    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| anyhow!("loading tokenizer: {e}"))?;
    let template = ChatTemplate::load(&model_dir.join("chat_template.jinja"), &tokenizer)?;
    let im_end = tokenizer.token_to_id("<|im_end|>").ok_or_else(|| anyhow!("no <|im_end|> token"))?;

    let jobs = {
        let (dir, tok) = (model_dir.clone(), tokenizer.clone());
        tokio::task::spawn_blocking(move || spawn_engine(dir, tok, opts)).await??
    };
    let state = Arc::new(AppState {
        jobs,
        tokenizer,
        template,
        eos: cfg.eos_token_id,
        im_end,
        max_ctx: cfg.max_position_embeddings,
        next_id: AtomicU64::new(1),
        in_flight: AtomicUsize::new(0),
        max_in_flight,
    });

    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/models", get(models))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    eprintln!("serving {MODEL_NAME} on http://{addr} ({}, kernel {:?})", if opts.int8 { "int8" } else { "bf16" }, opts.kernel);
    axum::serve(listener, app).await?;
    Ok(())
}

/// Fields shared by both request types (OpenAI names and defaults).
#[derive(Deserialize)]
struct SamplingFields {
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default = "default_temperature")]
    temperature: f32,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default)]
    stop: Option<StringOrList>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    n: Option<usize>,
}

fn default_max_tokens() -> usize {
    256
}
fn default_temperature() -> f32 {
    1.0 // OpenAI's default; HumanEval sends 0
}
fn default_top_p() -> f32 {
    1.0
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StringOrList {
    One(String),
    Many(Vec<String>),
}

impl StringOrList {
    fn into_vec(self) -> Vec<String> {
        match self {
            StringOrList::One(s) => vec![s],
            StringOrList::Many(v) => v,
        }
    }
}

#[derive(Deserialize)]
struct CompletionRequest {
    prompt: StringOrList,
    #[serde(flatten)]
    sampling: SamplingFields,
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<Message>,
    #[serde(flatten)]
    sampling: SamplingFields,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Completion,
    Chat,
}

async fn models() -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{ "id": MODEL_NAME, "object": "model", "owned_by": "Maincode" }],
    }))
}

async fn completions(State(st): State<Shared>, Json(req): Json<CompletionRequest>) -> Response {
    let prompt = match req.prompt {
        StringOrList::One(p) => p,
        StringOrList::Many(mut v) if v.len() == 1 => v.remove(0),
        StringOrList::Many(_) => return bad_request("only a single prompt per request is supported"),
    };
    let ids = match engine::encode(&st.tokenizer, &prompt) {
        Ok(ids) => ids,
        Err(e) => return bad_request(&e.to_string()),
    };
    run(st.clone(), Kind::Completion, ids, req.sampling, vec![st.eos]).await
}

async fn chat_completions(State(st): State<Shared>, Json(req): Json<ChatRequest>) -> Response {
    let ids = match st.template.encode(&req.messages) {
        Ok(ids) => ids,
        Err(e) => return bad_request(&e.to_string()),
    };
    // A chat turn ends with <|im_end|>; <|endoftext|> also stops.
    run(st.clone(), Kind::Chat, ids, req.sampling, vec![st.eos, st.im_end]).await
}

async fn run(st: Shared, kind: Kind, prompt_ids: Vec<u32>, s: SamplingFields, stop_ids: Vec<u32>) -> Response {
    if s.n.unwrap_or(1) != 1 {
        return bad_request("only n = 1 is supported");
    }
    if prompt_ids.is_empty() {
        return bad_request("prompt is empty");
    }
    if prompt_ids.len() >= st.max_ctx {
        return bad_request(&format!("prompt is {} tokens; the context limit is {}", prompt_ids.len(), st.max_ctx));
    }
    if !(s.temperature >= 0.0) || !(s.top_p > 0.0 && s.top_p <= 1.0) {
        return bad_request("temperature must be >= 0 and top_p in (0, 1]");
    }

    // Admission control (ch. 38): there is one engine and requests run one at
    // a time, so a deep queue only turns overload into everyone timing out.
    // Beyond the limit, refuse promptly with 429 and Retry-After.
    if st.in_flight.fetch_add(1, Ordering::SeqCst) >= st.max_in_flight {
        st.in_flight.fetch_sub(1, Ordering::SeqCst);
        let mut resp = error(StatusCode::TOO_MANY_REQUESTS, &format!("server busy: {} requests in flight", st.max_in_flight));
        resp.headers_mut().insert("retry-after", axum::http::HeaderValue::from_static("10"));
        return resp;
    }
    let admitted = Admitted(st.clone());

    let n_id = st.next_id.fetch_add(1, Ordering::Relaxed);
    let id = match kind {
        Kind::Completion => format!("cmpl-{n_id}"),
        Kind::Chat => format!("chatcmpl-{n_id}"),
    };
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);

    let (tx, mut rx) = mpsc::channel::<Event>(64);
    let job = Job {
        prompt_ids,
        params: GenParams {
            max_tokens: s.max_tokens,
            sampler: SamplerConfig { temperature: s.temperature, top_p: s.top_p, seed: s.seed.unwrap_or(0) },
            stop: s.stop.map(StringOrList::into_vec).unwrap_or_default(),
            stop_ids,
            use_cache: true,
        },
        events: tx,
    };
    if st.jobs.send(job).is_err() {
        return error(StatusCode::INTERNAL_SERVER_ERROR, "engine thread has stopped");
    }

    if !s.stream {
        let _admitted = admitted;
        let mut text = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                Event::Text(t) => text += &t,
                Event::Error(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, &e),
                Event::Done { finish, prompt_tokens, completion_tokens } => {
                    let choice = match kind {
                        Kind::Completion => json!({ "index": 0, "text": text, "logprobs": null, "finish_reason": finish.as_openai() }),
                        Kind::Chat => json!({ "index": 0, "message": { "role": "assistant", "content": text }, "finish_reason": finish.as_openai() }),
                    };
                    let object = if kind == Kind::Chat { "chat.completion" } else { "text_completion" };
                    return Json(json!({
                        "id": id, "object": object, "created": created, "model": MODEL_NAME,
                        "choices": [choice],
                        "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                                   "total_tokens": prompt_tokens + completion_tokens },
                    }))
                    .into_response();
                }
            }
        }
        return error(StatusCode::INTERNAL_SERVER_ERROR, "engine dropped the request");
    }

    // Streaming: translate engine events into OpenAI-shaped SSE chunks.
    let (sse_tx, sse_rx) = mpsc::channel::<String>(64);
    tokio::spawn(async move {
        let _admitted = admitted; // released when streaming ends
        let object = if kind == Kind::Chat { "chat.completion.chunk" } else { "text_completion" };
        let chunk = |choice: Value| json!({ "id": id, "object": object, "created": created, "model": MODEL_NAME, "choices": [choice] }).to_string();
        if kind == Kind::Chat {
            let first = chunk(json!({ "index": 0, "delta": { "role": "assistant", "content": "" }, "finish_reason": null }));
            if sse_tx.send(first).await.is_err() {
                return; // client gone; dropping `rx` cancels generation
            }
        }
        while let Some(ev) = rx.recv().await {
            let data = match ev {
                Event::Text(t) => match kind {
                    Kind::Completion => chunk(json!({ "index": 0, "text": t, "logprobs": null, "finish_reason": null })),
                    Kind::Chat => chunk(json!({ "index": 0, "delta": { "content": t }, "finish_reason": null })),
                },
                Event::Done { finish, .. } => match kind {
                    Kind::Completion => chunk(json!({ "index": 0, "text": "", "logprobs": null, "finish_reason": finish.as_openai() })),
                    Kind::Chat => chunk(json!({ "index": 0, "delta": {}, "finish_reason": finish.as_openai() })),
                },
                Event::Error(e) => json!({ "error": { "message": e, "type": "server_error" } }).to_string(),
            };
            if sse_tx.send(data).await.is_err() {
                return;
            }
        }
        let _ = sse_tx.send("[DONE]".to_string()).await;
    });

    let stream = ReceiverStream::new(sse_rx).map(|data| Ok::<_, std::convert::Infallible>(SseEvent::default().data(data)));
    Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
}

fn bad_request(msg: &str) -> Response {
    error(StatusCode::BAD_REQUEST, msg)
}

fn error(status: StatusCode, msg: &str) -> Response {
    let kind = match status {
        StatusCode::BAD_REQUEST => "invalid_request_error",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        _ => "server_error",
    };
    (status, Json(json!({ "error": { "message": msg, "type": kind } }))).into_response()
}
