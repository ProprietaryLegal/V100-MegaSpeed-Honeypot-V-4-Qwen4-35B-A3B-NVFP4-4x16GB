// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! The blocking coordinator emits committed tokens into a bounded channel.
//! Wait for the first batch or the task result before sending HTTP headers.
//! A disconnect during admission, prefill or streaming cancels the same job.

use super::{
    CancelOnDrop, Cancelled, Endpoint, FinishReason, Format, Job, LocalEngine, ModelCard,
    ParserFamily, Request, Response, Server, completion, unavailable, unix_now,
};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, ensure};
use axum::response::IntoResponse;
use axum::response::sse::{Event, KeepAlive, Sse};
use futures::stream;
use onecat_engine::{TokenOutput, scheduler::IncrementalDecoder};
use serde_json::json;
use tokio::sync::mpsc;
use tokio::time::{Instant, timeout_at};
use uuid::Uuid;

use crate::openai::ChatSseDriver;
use crate::openai_types::{CompletionChoice, CompletionResponse, StreamOptions, Usage};
use crate::ops_middleware::gateway_timeout_error;
use crate::parsers::OutputStreamParser;
use crate::progress_timeout::with_sse_headers;

struct Raw {
    model: String,
    id: String,
    created: u64,
    options: StreamOptions,
    token_ids: bool,
}

impl Raw {
    fn push(&self, token: TokenOutput) -> Result<Vec<String>> {
        let finish_reason = token.finish_reason.map(FinishReason::as_openai_str);
        let make_usage = || {
            Usage::with_cache(
                token.prompt_tokens,
                token.cached_tokens,
                token.completion_tokens,
            )
        };
        let mut frame = CompletionResponse {
            id: self.id.clone(),
            model: self.model.clone(),
            created: self.created,
            object: "text_completion",
            choices: vec![CompletionChoice {
                index: 0,
                text: token.text_delta,
                logprobs: None,
                token_ids: self.token_ids.then(|| vec![token.token_id]),
                finish_reason,
            }],
            usage: self.options.continuous_usage_stats.then(make_usage),
        };
        let mut out = vec![serde_json::to_string(&frame)?];
        if finish_reason.is_some()
            && self.options.include_usage
            && !self.options.continuous_usage_stats
        {
            frame.choices.clear();
            frame.usage = Some(make_usage());
            out.push(serde_json::to_string(&frame)?);
        }
        Ok(out)
    }
}

enum Output {
    Complete(Format, String),
    Chat(Box<ChatSseDriver>),
    Raw(Raw),
}

impl Output {
    fn new(model: &ModelCard, format: Format, options: Option<StreamOptions>, ids: bool) -> Self {
        let Some(options) = options else {
            return Self::Complete(format, String::new());
        };
        let name = model.id.clone();
        let created = unix_now();
        let suffix = Uuid::new_v4().simple();
        match format {
            Format::Raw => Self::Raw(Raw {
                model: name,
                id: format!("cmpl-{suffix}"),
                created,
                options,
                token_ids: ids,
            }),
            Format::Chat(mode) => {
                let parser = OutputStreamParser::new(
                    ParserFamily::Qwen4,
                    mode.implicit_thinking,
                    mode.parse_reasoning,
                    false,
                );
                let driver = ChatSseDriver::new(
                    format!("chatcmpl-{suffix}"),
                    name,
                    created,
                    options.include_usage,
                    0,
                    parser,
                )
                .with_return_token_ids(ids)
                .with_continuous_usage_stats(options.continuous_usage_stats)
                .with_max_context(model.max_model_len);
                Self::Chat(Box::new(driver))
            }
        }
    }

    fn push(&mut self, token: TokenOutput) -> Result<Vec<String>> {
        match self {
            Self::Complete(_, text) => {
                text.push_str(&token.text_delta);
                Ok(Vec::new())
            }
            Self::Chat(driver) => Ok(driver.push_token_full(
                &token.text_delta,
                token.finish_reason,
                token.prompt_tokens,
                token.cached_tokens,
                token.completion_tokens,
                None,
                Some(token.token_id),
            )),
            Self::Raw(raw) => raw.push(token),
        }
    }
}

pub(super) enum Batch {
    Http(Response),
    Delta(Vec<String>),
    Last(Vec<String>),
}

pub(super) struct Sink {
    tx: mpsc::Sender<Vec<String>>,
    deadline: Instant,
    cancel: Arc<AtomicBool>,
}

impl Sink {
    fn send(&self, frames: Vec<String>) -> Result<()> {
        if frames.is_empty() {
            return Ok(());
        }
        // Bound both queued memory and the time a slow client can occupy
        // the only slot, even when the HTTP body stops being polled.
        let sent = tokio::runtime::Handle::current()
            .block_on(async { timeout_at(self.deadline, self.tx.send(frames)).await });
        if !matches!(sent, Ok(Ok(()))) {
            self.cancel.store(true, Ordering::Release);
            return Err(Cancelled.into());
        }
        Ok(())
    }

    pub(super) fn generate(
        self,
        model: &ModelCard,
        engine: &mut LocalEngine,
        job: Job,
    ) -> Result<Batch> {
        let mut output = Output::new(model, job.format, job.stream, job.return_token_ids);
        let tokenizer = engine.tokenizer().clone();
        let mut delivered = 0usize;
        let mut decoder = None;
        let limit = job.sampling.max_tokens;
        let mut answer = engine.generate_with(
            &job.prompt,
            &job.sampling,
            &self.cancel,
            &mut |prompt_len, cached, ids| {
                let dec = decoder.get_or_insert_with(|| IncrementalDecoder::new(prompt_len));
                let mut frames = Vec::new();
                for &id in ids {
                    delivered += 1;
                    ensure!(delivered <= limit, "PP4 emitted beyond request limit");
                    // Keep the length-ending token until the worker acknowledges
                    // the commit. EOS itself arrives only in the final answer.
                    if delivered < limit {
                        let mut token = dec.push(&tokenizer, id, None)?;
                        token.cached_tokens = cached;
                        frames.extend(output.push(token)?);
                    }
                }
                self.send(frames)
            },
        )?;
        ensure!(
            delivered + usize::from(answer.stop) == answer.ids.len()
                && (answer.stop || delivered == limit),
            "PP4 stream length disagrees with committed answer"
        );
        let last = answer.ids.last().copied().context("empty PP4 answer")?;
        let finish = if answer.stop {
            FinishReason::Stop
        } else {
            FinishReason::Length
        };
        let decoder = decoder.get_or_insert_with(|| IncrementalDecoder::new(answer.prompt_tokens));
        let mut last = decoder.push(&tokenizer, last, Some(finish))?;
        last.cached_tokens = answer.cached_tokens;
        ensure!(
            last.completion_tokens == answer.ids.len()
                && last.prompt_tokens == answer.prompt_tokens,
            "PP4 streaming token accounting error"
        );
        let frames = output.push(last)?;
        match output {
            Output::Complete(format, text) => {
                answer.text = text;
                Ok(Batch::Http(completion(
                    &model.id,
                    format,
                    answer,
                    job.return_token_ids,
                )))
            }
            _ => Ok(Batch::Last(frames)),
        }
    }
}

struct Session {
    guard: CancelOnDrop,
    deadline: Instant,
    timeout_secs: u64,
    alive: Arc<AtomicBool>,
    rx: mpsc::Receiver<Vec<String>>,
    task: tokio::task::JoinHandle<Batch>,
    pending: VecDeque<String>,
    finished: bool,
}

impl Session {
    async fn next(&mut self) -> Batch {
        let wait = async {
            if let Some(frames) = self.rx.recv().await {
                return Batch::Delta(frames);
            }
            // The sender has been dropped. Join before any successful
            // terminal frame so panics and failed releases reach the client.
            match (&mut self.task).await {
                Ok(batch) => batch,
                Err(error) => {
                    self.alive.store(false, Ordering::Release);
                    tracing::error!("PP4 blocking task failed: {error}");
                    Batch::Http(unavailable())
                }
            }
        };
        match timeout_at(self.deadline, wait).await {
            Ok(batch) => batch,
            Err(_) => {
                self.guard.0.store(true, Ordering::Release);
                Batch::Http(gateway_timeout_error(self.timeout_secs))
            }
        }
    }

    fn queue(&mut self, batch: Batch) {
        match batch {
            Batch::Delta(frames) => {
                self.pending.extend(frames);
                return;
            }
            Batch::Last(frames) => self.pending.extend(frames),
            Batch::Http(error) => {
                let (kind, message) = if error.status() == axum::http::StatusCode::GATEWAY_TIMEOUT {
                    ("timeout_error", "request exceeded configured timeout")
                } else {
                    ("engine_unavailable", "PP4 generation did not finish")
                };
                self.pending
                    .push_back(json!({"error":{"type":kind,"message":message}}).to_string());
            }
        }
        self.pending.push_back("[DONE]".into());
        self.finished = true;
    }

    async fn response(mut self) -> Response {
        match self.next().await {
            Batch::Http(response) => return response,
            first => self.queue(first),
        }
        let events = stream::unfold(self, |mut state| async move {
            loop {
                if let Some(frame) = state.pending.pop_front() {
                    return Some((Ok::<_, Infallible>(Event::default().data(frame)), state));
                }
                if state.finished {
                    return None;
                }
                let batch = state.next().await;
                state.queue(batch);
            }
        });
        with_sse_headers(
            Sse::new(events)
                .keep_alive(KeepAlive::default())
                .into_response(),
        )
    }
}

pub(super) async fn run(server: Arc<Server>, request: Request, endpoint: Endpoint) -> Response {
    let guard = CancelOnDrop(Arc::new(AtomicBool::new(false)));
    let Some(deadline) = Instant::now().checked_add(server.ops.request_timeout()) else {
        return super::bad_request("PP4 request timeout is outside the server clock range".into());
    };
    let (tx, rx) = mpsc::channel(8);
    let sink = Sink {
        tx,
        deadline,
        cancel: Arc::clone(&guard.0),
    };
    let worker = Arc::clone(&server);
    let task = tokio::task::spawn_blocking(move || worker.generate(request, endpoint, sink));
    Session {
        guard,
        deadline,
        timeout_secs: server.ops.config.request_timeout_secs,
        alive: Arc::clone(&server.alive),
        rx,
        task,
        pending: VecDeque::new(),
        finished: false,
    }
    .response()
    .await
}

#[cfg(test)]
#[path = "pp4_stream_tests.rs"]
mod tests;
