// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Single-chat Qwen4 PP4. The stage coordinator owns a single reusable slot.
// The ordinary server's admission, auth, body limits and shutdown still apply.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, TryLockError};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use onecat_engine::pp4_rounds::{Answer, Cancelled, InvalidRequest, LocalEngine};
use onecat_engine::{FinishReason, SamplingParams};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::net::TcpListener;
use uuid::Uuid;

use crate::chat_template::{ChatTemplateRenderer, RenderOptions, TemplateMessage};
use crate::json_extract::ApiJson;
use crate::openai::openai_prompt::{
    ReasoningParse, merge_chat_template_kwargs, resolve_reasoning_parse,
};
use crate::openai_types::{CompletionLogprobsParam, StreamOptions, openai_error};
use crate::ops_middleware::{OpsState, apply_ops_layers, health_status, ready_response};
use crate::parsers::{ParserFamily, parse_complete_with_finish};
use crate::sampling_defaults::{
    DefaultSamplingConfig, SamplingInput, SamplingValidationInput,
    build_sampling_params_with_defaults, validate_sampling_input,
};
use crate::{ModelCard, ModelListResponse, ServeMetrics, ServeOpsConfig, serve_listener, unix_now};

#[path = "pp4_stream.rs"]
mod stream;
use stream::{Batch, Sink, run};

#[cfg(test)]
#[path = "pp4_tests.rs"]
mod tests;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: Value,
    reasoning_content: Option<String>,
}

// Check the part kinds before invoking the ordinary text extractor.
// A request containing an image must never become a text-only request.
fn text_content(content: &Value) -> Result<String, String> {
    match content {
        Value::String(text) => return Ok(text.clone()),
        Value::Array(parts) if !parts.is_empty() => {
            for part in parts {
                if part.is_string() {
                    continue;
                }
                match part.get("type").and_then(Value::as_str) {
                    Some("text" | "input_text" | "output_text") => {}
                    Some("image_url" | "input_image" | "image") => {
                        return Err("PP4 does not support pictures. Send text only".into());
                    }
                    _ => return Err("PP4 supports only text content parts".into()),
                }
            }
        }
        _ => return Err("PP4 needs a string or a nonempty array of text parts".into()),
    }
    let (text, media) = crate::media_parse::try_extract_content_and_media(Some(content))?;
    if !media.is_empty() {
        return Err("PP4 does not support pictures or other media".into());
    }
    Ok(text)
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: Option<String>,
    prompt: Option<String>,
    messages: Option<Vec<Message>>,
    #[serde(alias = "max_completion_tokens")]
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    seed: Option<u64>,
    logprobs: Option<CompletionLogprobsParam>,
    top_logprobs: Option<usize>,
    #[serde(default)]
    return_token_ids: bool,
    stream_options: Option<StreamOptions>,
    n: Option<usize>,
    #[serde(default)]
    stream: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<String>,
    chat_template_kwargs: Option<Map<String, Value>>,
}

enum Endpoint {
    Chat,
    Raw,
}

enum Format {
    Chat(ReasoningParse),
    Raw,
}

struct Job {
    prompt: String,
    sampling: SamplingParams,
    format: Format,
    stream: Option<StreamOptions>,
    return_token_ids: bool,
}

fn validate_thinking(
    kwargs: Option<&Map<String, Value>>,
    effort: Option<&str>,
) -> Result<(), String> {
    let valid = |s: &str| matches!(s, "none" | "off" | "low" | "high" | "xhigh");
    if effort.is_some_and(|s| !valid(s)) {
        return Err("PP4 reasoning_effort must be none, off, low, high or xhigh".into());
    }
    if let Some(kwargs) = kwargs {
        if kwargs.len() > 1 {
            return Err(
                "PP4 takes one chat template control, enable_thinking or reasoning_effort".into(),
            );
        }
        for (key, value) in kwargs {
            match key.as_str() {
                "enable_thinking" if value.is_boolean() => {}
                "reasoning_effort" if value.as_str().is_some_and(valid) => {}
                _ => return Err(format!("unsupported PP4 chat_template_kwargs entry {key}")),
            }
        }
    }
    Ok(())
}

impl Request {
    fn prepare(
        self,
        endpoint: Endpoint,
        renderer: &ChatTemplateRenderer,
        model: &str,
        ops: &ServeOpsConfig,
        defaults: &DefaultSamplingConfig,
    ) -> Result<Job, String> {
        if self.model.as_deref().is_some_and(|name| name != model) {
            return Err(format!("PP4 serves only model {model}"));
        }
        if self.n.is_some_and(|n| n != 1) {
            return Err("PP4 supports only n=1".into());
        }
        if !matches!(
            self.logprobs,
            None | Some(CompletionLogprobsParam::Bool(false))
        ) || self.top_logprobs.is_some_and(|n| n != 0)
        {
            return Err("PP4 does not support logprobs or top_logprobs".into());
        }
        if !self.stream && self.stream_options.is_some() {
            return Err("stream_options requires stream=true".into());
        }
        let stream = self.stream.then(|| {
            let mut options = self.stream_options.unwrap_or_default();
            options.include_usage |= ops.force_include_usage;
            options
        });
        let limit = self.max_tokens.or(ops.default_max_tokens).unwrap_or(128);
        validate_sampling_input(&SamplingValidationInput {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            max_tokens: Some(limit),
            ..Default::default()
        })?;
        let sampling = build_sampling_params_with_defaults(
            defaults,
            SamplingInput {
                temperature: self.temperature,
                top_p: self.top_p,
                top_k: self.top_k,
                min_p: self.min_p,
                seed: self.seed,
                max_tokens: limit,
                ..Default::default()
            },
        );
        if matches!(endpoint, Endpoint::Raw) {
            if self.messages.is_some()
                || self.enable_thinking.is_some()
                || self.reasoning_effort.is_some()
                || self.chat_template_kwargs.is_some()
            {
                return Err("use /v1/chat/completions for messages and template options".into());
            }
            let prompt = self
                .prompt
                .filter(|s| !s.is_empty())
                .ok_or("PP4 needs one nonempty text prompt")?;
            return Ok(Job {
                prompt,
                sampling,
                format: Format::Raw,
                stream,
                return_token_ids: self.return_token_ids,
            });
        }
        if self.prompt.is_some() {
            return Err("use /v1/completions for a raw prompt".into());
        }
        let messages = self
            .messages
            .filter(|m| !m.is_empty())
            .ok_or("messages must not be empty")?;
        let mut turns = Vec::with_capacity(messages.len());
        for msg in messages {
            if !matches!(
                msg.role.as_str(),
                "system" | "developer" | "user" | "assistant"
            ) || (msg.reasoning_content.is_some() && msg.role != "assistant")
            {
                return Err(
                    "PP4 supports text from system, developer, user and assistant only".into(),
                );
            }
            let mut turn = TemplateMessage::simple(msg.role, text_content(&msg.content)?);
            turn.reasoning_content = msg.reasoning_content;
            turns.push(turn);
        }
        if (self.enable_thinking.is_some() || self.reasoning_effort.is_some())
            && self
                .chat_template_kwargs
                .as_ref()
                .is_some_and(|m| !m.is_empty())
        {
            return Err(
                "send thinking controls once, at top level or in chat_template_kwargs".into(),
            );
        }
        let kwargs = merge_chat_template_kwargs(
            ops.default_chat_template_kwargs.as_ref(),
            self.chat_template_kwargs,
            self.enable_thinking.is_some(),
            self.reasoning_effort.is_some(),
        );
        validate_thinking(kwargs.as_ref(), self.reasoning_effort.as_deref())?;
        let effort = self
            .reasoning_effort
            .as_deref()
            .or_else(|| kwargs.as_ref()?.get("reasoning_effort")?.as_str());
        let thinking = self
            .enable_thinking
            .or_else(|| kwargs.as_ref()?.get("enable_thinking")?.as_bool());
        if effort.is_some() && thinking.is_some() {
            return Err("send either enable_thinking or reasoning_effort".into());
        }
        let enable_thinking = thinking.or_else(|| effort.map(|s| !matches!(s, "none" | "off")));
        let rendered = renderer.render(
            &turns,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking,
                reasoning_effort: effort,
                tools: None,
                extra_kwargs: kwargs.as_ref(),
            },
        )?;
        let parse = resolve_reasoning_parse(enable_thinking, ParserFamily::Qwen4, &rendered);
        Ok(Job {
            prompt: rendered.text,
            sampling,
            format: Format::Chat(parse),
            stream,
            return_token_ids: self.return_token_ids,
        })
    }
}

fn chat_message(mode: ReasoningParse, text: &str, finish: FinishReason) -> Value {
    let parsed = parse_complete_with_finish(
        ParserFamily::Qwen4,
        text,
        mode.implicit_thinking,
        mode.parse_reasoning,
        false,
        finish,
    );
    json!({"role":"assistant", "content":parsed.content, "reasoning_content":parsed.reasoning})
}

fn completion(model: &str, format: Format, answer: Answer, return_ids: bool) -> Response {
    let finish = if answer.stop {
        FinishReason::Stop
    } else {
        FinishReason::Length
    };
    let (prefix, object, mut choice) = match format {
        Format::Raw => ("cmpl", "text_completion", json!({"text":answer.text})),
        Format::Chat(mode) => (
            "chatcmpl",
            "chat.completion",
            json!({"message":chat_message(mode, &answer.text, finish)}),
        ),
    };
    if return_ids {
        choice["token_ids"] = json!(answer.ids);
    }
    choice["index"] = json!(0);
    choice["finish_reason"] = json!(finish.as_openai_str());
    let rounds: Vec<_> = answer
        .rounds
        .iter()
        .map(|r| {
            json!({
                "accepted": r.accepted, "emitted": r.emitted
            })
        })
        .collect();
    Json(json!({
        "id": format!("{prefix}-{}", Uuid::new_v4().simple()),
        "object": object,
        "created": unix_now(),
        "model": model,
        "choices": [choice],
        "usage": if answer.cached_tokens==0 {
            json!({"prompt_tokens":answer.prompt_tokens,"completion_tokens":answer.ids.len(),
                "total_tokens":answer.prompt_tokens+answer.ids.len()})
        } else {json!(crate::openai_types::Usage::with_cache(answer.prompt_tokens,answer.cached_tokens,answer.ids.len()))},
        "pp4": {"ids": answer.ids, "rounds": rounds}
    }))
    .into_response()
}

struct Server {
    model: ModelCard,
    renderer: ChatTemplateRenderer,
    defaults: DefaultSamplingConfig,
    engine: Arc<Mutex<LocalEngine>>,
    alive: Arc<AtomicBool>,
    ops: Arc<OpsState>,
}

// Axum drops the handler on disconnect and forced drain. The blocking task
// retains the slot until the coordinator has undone every stage's tentative work.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

impl Server {
    fn generate(&self, request: Request, endpoint: Endpoint, sink: Sink) -> Batch {
        let job = match request.prepare(
            endpoint,
            &self.renderer,
            &self.model.id,
            &self.ops.config,
            &self.defaults,
        ) {
            Ok(job) => job,
            Err(message) => return Batch::Http(bad_request(message)),
        };
        let mut engine = match self.engine.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::WouldBlock) => {
                return Batch::Http(openai_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "PP4 has one active chat",
                ));
            }
            Err(TryLockError::Poisoned(_)) => {
                self.alive.store(false, Ordering::Release);
                return Batch::Http(unavailable());
            }
        };
        if !self.alive.load(Ordering::Acquire) {
            return Batch::Http(unavailable());
        }
        match sink.generate(&self.model, &mut engine, job) {
            Ok(answer) => answer,
            Err(e) if e.is::<InvalidRequest>() => Batch::Http(bad_request(e.to_string())),
            Err(e) if e.is::<Cancelled>() => Batch::Http(openai_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "cancelled",
                "PP4 request cancelled",
            )),
            Err(e) => {
                self.alive.store(false, Ordering::Release);
                tracing::error!("fatal PP4 generation error: {e:#}");
                Batch::Http(unavailable())
            }
        }
    }
}

fn unavailable() -> Response {
    openai_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "engine_unavailable",
        "PP4 engine stopped",
    )
}

fn bad_request(message: String) -> Response {
    openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", message)
}

async fn chat(State(server): State<Arc<Server>>, ApiJson(request): ApiJson<Request>) -> Response {
    run(server, request, Endpoint::Chat).await
}

async fn raw(State(server): State<Arc<Server>>, ApiJson(request): ApiJson<Request>) -> Response {
    run(server, request, Endpoint::Raw).await
}

async fn models(State(server): State<Arc<Server>>) -> Json<ModelListResponse> {
    Json(ModelListResponse {
        object: "list",
        data: vec![server.model.clone()],
    })
}

async fn ready(State(server): State<Arc<Server>>) -> Response {
    ready_response(&server.ops, &server.model.id)
}

async fn health(State(server): State<Arc<Server>>) -> Response {
    let (code, status) = health_status(&server.ops);
    (code, Json(json!({"status":status,"model":server.model.id}))).into_response()
}

pub async fn serve(
    pack: &Path,
    name: String,
    context: usize,
    host: &str,
    port: u16,
    config: ServeOpsConfig,
) -> anyhow::Result<()> {
    validate_thinking(config.default_chat_template_kwargs.as_ref(), None)
        .map_err(anyhow::Error::msg)?;
    let renderer = ChatTemplateRenderer::from_model_paths(pack, pack, "qwen4", &name)
        .map_err(anyhow::Error::msg)?;
    let defaults = if config.default_greedy {
        DefaultSamplingConfig::default()
    } else {
        // A missing or damaged pack configuration must not turn sampling off.
        let file = std::fs::File::open(pack.join("generation_config.json"))?;
        let defaults = DefaultSamplingConfig::from_json(&serde_json::from_reader(file)?);
        anyhow::ensure!(
            defaults.temperature.is_some() && defaults.top_p.is_some() && defaults.top_k.is_some(),
            "missing Qwen4 sampling defaults in generation_config.json"
        );
        defaults
    };
    let engine = Arc::new(Mutex::new(LocalEngine::open(pack, context)?));
    let alive = Arc::new(AtomicBool::new(true));
    let probe = Arc::clone(&alive);
    // A disconnected caller can no longer observe its JoinError. A panic in
    // that task still poisons the slot and must take readiness down.
    let slot = Arc::clone(&engine);
    let ops = Arc::new(
        OpsState::new(config, Arc::new(ServeMetrics::new())).with_engine_alive_probe(Arc::new(
            move || probe.load(Ordering::Acquire) && !slot.is_poisoned(),
        )),
    );
    let state = Arc::new(Server {
        defaults: defaults.clone(),
        model: ModelCard {
            id: name.clone(),
            object: "model",
            created: unix_now(),
            owned_by: "1cat",
            max_model_len: context,
            input_modalities: vec!["text"],
        },
        renderer,
        engine,
        alive,
        ops: Arc::clone(&ops),
    });
    let router = Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(raw))
        .fallback(|| async {
            bad_request(
                "PP4 supports /v1/models, /v1/chat/completions and /v1/completions only".into(),
            )
        })
        .with_state(state);
    let listener = TcpListener::bind((host, port)).await?;
    println!(
        "[1Cat-vLLM PP4 SERVE] listening on http://{} (model={name}, one text chat, streaming, fixed seven guesses, int8, context={context}, default_max_tokens={}, sampling={defaults:?})",
        listener.local_addr()?,
        ops.config.default_max_tokens.unwrap_or(128)
    );
    serve_listener(listener, apply_ops_layers(router, Arc::clone(&ops)), ops).await
}
