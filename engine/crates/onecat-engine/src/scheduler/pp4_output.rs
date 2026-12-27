// SPDX-License-Identifier: LicenseRef-MITNC-1.0

//! Deliver local PP4 tokens through the same UTF-8 and stop-string state as
//! ContinuousScheduler. No speculative token reaches the parser until commit.
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use tokio::sync::mpsc;

use super::detokenizer::{DeferredToken, SeqDetokState, emit_deferred_token};
use crate::pp4_rounds::Cancelled;
use crate::request::{FinishReason, GenerateRequest, TokenLogprobInfo, TokenOutput};
use crate::tokenizer::TokenizerDecode;

#[cfg(test)]
#[path = "pp4_output_tests.rs"]
mod tests;

pub(crate) const DRAFTS: usize = 7;

pub(crate) enum Progress {
    Prefill {
        cached: usize,
        wall: Duration,
    },
    Decode {
        wall: Duration,
    },
    Verify {
        accepted: usize,
        delivered: usize,
        wall: Duration,
    },
}

struct Round {
    accepted: usize,
    delivered: usize,
}

pub(crate) struct Stream<'a> {
    req: &'a GenerateRequest,
    tokenizer: &'a dyn TokenizerDecode,
    eos: &'a [i32],
    context: usize,
    detok: SeqDetokState,
    output: mpsc::UnboundedReceiver<TokenOutput>,
    terminal: Option<TokenOutput>,
    ids: Vec<i32>,
    round: Option<Round>,
    finished: bool,
    started: Instant,
    observe: &'a mut dyn FnMut(Progress),
}

impl<'a> Stream<'a> {
    pub(crate) fn new(
        req: &'a GenerateRequest,
        tokenizer: &'a dyn TokenizerDecode,
        eos: &'a [i32],
        context: usize,
        observe: &'a mut dyn FnMut(Progress),
    ) -> Self {
        let (tx, output) = mpsc::unbounded_channel();
        let detok = SeqDetokState::new(
            req.prompt_tokens.len(),
            0,
            req.sampling.stop_strings.clone(),
            tx,
        );
        Self {
            req,
            tokenizer,
            eos,
            context,
            started: detok.scheduled_at,
            detok,
            output,
            terminal: None,
            ids: Vec::new(),
            round: None,
            finished: false,
            observe,
        }
    }

    pub(crate) fn queued_at(&mut self, queued: Instant) {
        self.detok.queued_at = queued;
    }

    pub(crate) fn prefix(&self) -> &str {
        match self.req.token_mask.as_deref() {
            Some(mask) => self.detok.mask_prefix(mask),
            None => &self.detok.decoded_text,
        }
    }

    /// Publish the terminal event only when the controller owns the
    /// released slot and can match the next turn against its sealed prefix.
    pub(crate) fn take_terminal(&mut self) -> Result<TokenOutput> {
        self.terminal.take().context("PP4 missing terminal token")
    }

    pub(crate) fn counts(&self) -> (usize, usize) {
        (self.detok.cached_tokens, self.ids.len())
    }

    /// The producer supplies the untrimmed number of accepted drafts on
    /// the first committed token of each verify round. Return true to stop
    /// immediately, even when more tokens in that round were accepted.
    pub(crate) fn push(
        &mut self,
        id: i32,
        cached: usize,
        logprob_info: Option<TokenLogprobInfo>,
        round_accepted: Option<usize>,
    ) -> Result<bool> {
        ensure!(!self.finished, "PP4 token after completion");
        if self.req.cancel.is_cancelled() || self.req.tx.is_closed() {
            return Err(Cancelled.into());
        }
        ensure!(id >= 0, "negative PP4 output ID");
        let params = &self.req.sampling;
        ensure!(
            !params.logprobs || logprob_info.is_some(),
            "PP4 missing requested logprobs"
        );
        if self.ids.is_empty() {
            ensure!(
                cached <= self.detok.prompt_len && round_accepted.is_none(),
                "invalid PP4 prefill metadata"
            );
            self.detok.cached_tokens = cached;
        } else {
            ensure!(
                cached == self.detok.cached_tokens,
                "PP4 cached count changed"
            );
        }
        if let Some(accepted) = round_accepted {
            ensure!(
                self.round.is_none() && accepted <= DRAFTS,
                "invalid PP4 verify metadata"
            );
            self.detok.record_spec_round(DRAFTS, accepted);
            self.round = Some(Round {
                accepted,
                delivered: 0,
            });
        }

        let is_eos =
            (!params.ignore_eos && self.eos.contains(&id)) || params.stop_token_ids.contains(&id);
        self.ids.push(id);
        if let Some(mask) = self.req.token_mask.as_deref() {
            mask.on_token_committed(id);
        }
        let n = self.ids.len();
        let finish_reason = if is_eos {
            Some(FinishReason::Stop)
        } else if n >= params.max_tokens
            || n + self.detok.prompt_len >= self.context
            || (!params.ignore_eos
                && self.req.token_mask.is_none()
                && super::loop_guard::check_verbatim_loop(&self.ids).is_some())
        {
            Some(FinishReason::Length)
        } else {
            None
        };
        let token = DeferredToken {
            seq_id: self.req.id,
            token_id: id,
            is_eos,
            finish_reason,
            completion_tokens: n,
            logprob_info,
        };
        self.finished = emit_deferred_token(&mut self.detok, &token, self.tokenizer);
        self.account();
        let token = self
            .output
            .try_recv()
            .context("PP4 missing detokenized output")?;
        if self.finished {
            self.terminal = Some(token);
        } else if self.req.tx.send(token).is_err() {
            return Err(Cancelled.into());
        }
        Ok(self.finished)
    }

    fn account(&mut self) {
        let wall = self.started.elapsed();
        let event = if self.ids.len() == 1 {
            Progress::Prefill {
                cached: self.detok.cached_tokens,
                wall,
            }
        } else if let Some(round) = self.round.as_mut() {
            round.delivered += 1;
            if !self.finished && round.delivered <= round.accepted {
                return;
            }
            let event = Progress::Verify {
                accepted: round.accepted,
                delivered: round.delivered,
                wall,
            };
            self.round = None;
            event
        } else {
            Progress::Decode { wall }
        };
        (self.observe)(event);
        self.started = Instant::now();
    }
}
