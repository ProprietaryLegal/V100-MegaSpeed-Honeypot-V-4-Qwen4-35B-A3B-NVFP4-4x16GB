// SPDX-License-Identifier: LicenseRef-MITNC-1.0

use super::*;
use crate::request::{CancellationToken, SamplingParams, TokenOutput};
use tokio::sync::mpsc;

const EOS: i32 = 248046;

// Qwen4 tokenizer IDs for the digits in 17 * 23 and the chat control tokens.
fn tokenizer() -> Result<tokenizers::Tokenizer> {
    tokenizers::Tokenizer::from_bytes(br#"{
        "added_tokens":[
            {"id":248046,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":248058,"content":"<tool_call>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":248059,"content":"</tool_call>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":248068,"content":"<think>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":248069,"content":"</think>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
        ],
        "model":{"type":"BPE","vocab":{"1":16,"3":18,"9":24,
        "<|im_end|>":248046,"<tool_call>":248058,"</tool_call>":248059,
        "<think>":248068,"</think>":248069},"merges":[]},
        "decoder":{"type":"Fuse"}
    }"#).map_err(anyhow::Error::from_boxed)
}

fn request() -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    (
        GenerateRequest {
            lora_adapter: None,
            id: 1,
            prompt_tokens: vec![248045, 18, 24, 16],
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams::default(),
            token_mask: None,
            prefix_leader_id: None,
            cancel: CancellationToken::new(),
            tx,
        },
        rx,
    )
}

#[test]
fn pp4_output_stop_spanning_two_ids_cuts_a_verify_round() -> Result<()> {
    let mut events = Vec::new();
    let mut observe = |event| events.push(event);
    let tok = tokenizer()?;
    let (mut req, mut rx) = request();
    req.sampling.stop_strings.push("91".into());
    req.sampling.max_tokens = 3;
    let mut stream = Stream::new(&req, &tok, &[EOS], 4096, &mut observe);
    assert!(!stream.push(18, 2, None, None)?);
    assert_eq!(rx.try_recv()?.text_delta, "3");
    assert!(!stream.push(24, 2, None, Some(5))?);
    assert_eq!(rx.try_recv()?.text_delta, "");
    assert!(stream.push(16, 2, None, None)?);
    assert!(rx.try_recv().is_err());
    let last = stream.take_terminal()?;
    assert_eq!(last.text_delta, "");
    assert_eq!(last.matched_stop.as_deref(), Some("91"));
    assert_eq!(last.finish_reason, Some(FinishReason::Stop));
    assert_eq!(
        (
            last.prompt_tokens,
            last.cached_tokens,
            last.completion_tokens
        ),
        (4, 2, 3)
    );
    let t = last
        .telemetry
        .ok_or_else(|| anyhow::anyhow!("missing usage"))?;
    assert_eq!(
        (
            t.num_spec_steps,
            t.num_draft_tokens,
            t.num_accepted_draft_tokens
        ),
        (1, 7, 5)
    );
    assert!(stream.push(EOS, 2, None, None).is_err());
    assert!(rx.try_recv().is_err());
    assert!(matches!(
        events.as_slice(),
        [
            Progress::Prefill { cached: 2, .. },
            Progress::Verify {
                accepted: 5,
                delivered: 2,
                ..
            }
        ]
    ));
    Ok(())
}

#[test]
fn pp4_output_chat_tags_and_eos() -> Result<()> {
    let tok = tokenizer()?;
    let (req, mut rx) = request();
    let mut observe = |_| {};
    let mut stream = Stream::new(&req, &tok, &[EOS], 4096, &mut observe);
    assert_eq!(
        tok.decode_ids(&[248068, 18, 248069, 248058, 24, 248059], true)?,
        "39"
    );
    let mut text = String::new();
    for id in [248068, 18, 248069, 248058, 24, 248059] {
        assert!(!stream.push(id, 0, None, None)?);
        text.push_str(&rx.try_recv()?.text_delta);
    }
    assert_eq!(text, "<think>3</think><tool_call>9</tool_call>");
    assert!(stream.push(EOS, 0, None, None)?);
    assert!(rx.try_recv().is_err());
    let last = stream.take_terminal()?;
    assert_eq!(last.finish_reason, Some(FinishReason::Stop));
    assert_eq!(last.text_delta, "");
    Ok(())
}

#[test]
fn pp4_output_rejects_inconsistent_cache_and_cancelled_tokens() -> Result<()> {
    let tok = tokenizer()?;
    let (req, mut rx) = request();
    let mut observe = |_| {};
    let mut stream = Stream::new(&req, &tok, &[EOS], 4096, &mut observe);
    assert!(!stream.push(18, 2, None, None)?);
    assert_eq!(rx.try_recv()?.text_delta, "3");
    assert!(stream.push(24, 1, None, None).is_err());
    req.cancel.cancel();
    assert!(stream.push(24, 2, None, None).is_err());
    assert!(rx.try_recv().is_err());
    Ok(())
}

#[test]
fn pp4_output_ignore_eos_respects_explicit_stop_ids_and_length() -> Result<()> {
    let tok = tokenizer()?;
    for explicit in [false, true] {
        let (mut req, mut rx) = request();
        req.sampling.max_tokens = 2;
        req.sampling.ignore_eos = true;
        if explicit {
            req.sampling.stop_token_ids.push(24);
        }
        let mut observe = |_| {};
        let mut stream = Stream::new(&req, &tok, &[18], 4096, &mut observe);
        assert!(!stream.push(18, 0, None, None)?);
        assert_eq!(rx.try_recv()?.text_delta, "3");
        assert!(stream.push(24, 0, None, Some(0))?);
        assert!(rx.try_recv().is_err());
        let last = stream.take_terminal()?;
        if explicit {
            assert_eq!(last.finish_reason, Some(FinishReason::Stop));
            assert_eq!(last.text_delta, "");
        } else {
            assert_eq!(last.finish_reason, Some(FinishReason::Length));
            assert_eq!(last.text_delta, "9");
        }
    }
    Ok(())
}

#[test]
fn pp4_output_partial_stop_flushes_at_eos() -> Result<()> {
    let tok = tokenizer()?;
    let (mut req, mut rx) = request();
    req.sampling.stop_strings.push("391".into());
    let mut observe = |_| {};
    let mut stream = Stream::new(&req, &tok, &[EOS], 4096, &mut observe);
    assert!(!stream.push(18, 0, None, None)?);
    assert_eq!(rx.try_recv()?.text_delta, "");
    assert!(!stream.push(24, 0, None, Some(1))?);
    assert_eq!(rx.try_recv()?.text_delta, "");
    assert!(stream.push(EOS, 0, None, None)?);
    assert!(rx.try_recv().is_err());
    let last = stream.take_terminal()?;
    assert_eq!(last.finish_reason, Some(FinishReason::Stop));
    assert_eq!(last.matched_stop, None);
    assert_eq!(last.text_delta, "39");
    Ok(())
}

#[test]
fn pp4_output_mask_commits_once_per_visible_id_with_requested_logprobs() -> Result<()> {
    use crate::request::TokenMaskProvider;
    use parking_lot::Mutex;
    use std::sync::Arc;

    #[derive(Default)]
    struct Mask {
        committed: Mutex<Vec<i32>>,
        pending: Mutex<Vec<Vec<u32>>>,
    }

    impl TokenMaskProvider for Mask {
        fn allowed_token_mask(&self, prefix: &str, vocab: usize) -> Option<Vec<u8>> {
            let mut mask = vec![0; vocab];
            let expected = if prefix.is_empty() { 18 } else { 24 };
            *mask.get_mut(expected)? = 1;
            Some(mask)
        }

        fn set_pending_tokens(&self, tokens: &[u32]) {
            self.pending.lock().push(tokens.to_vec());
        }

        fn on_token_committed(&self, id: i32) {
            self.committed.lock().push(id);
        }
    }

    let tok = tokenizer()?;
    let (mut req, mut rx) = request();
    let mask = Arc::new(Mask::default());
    req.token_mask = Some(mask.clone());
    req.sampling.logprobs = true;
    req.sampling.top_logprobs = 1;
    req.sampling.max_tokens = 2;
    let mut observe = |_| {};
    let mut stream = Stream::new(&req, &tok, &[EOS], 4096, &mut observe);
    let forced = |id| {
        Some(TokenLogprobInfo {
            logprob: 0.0,
            top_logprobs: vec![(id, 0.0)],
        })
    };
    assert!(stream.push(18, 0, None, None).is_err());
    assert_eq!(stream.prefix(), "");
    assert!(!stream.push(18, 0, forced(18), None)?);
    assert_eq!(
        rx.try_recv()?
            .logprob_info
            .context("missing first logprob")?
            .top_logprobs,
        [(18, 0.0)]
    );
    assert_eq!(stream.prefix(), "3");
    assert!(stream.push(24, 0, forced(24), None)?);
    assert!(rx.try_recv().is_err());
    let last = stream.take_terminal()?;
    assert_eq!(last.finish_reason, Some(FinishReason::Length));
    assert_eq!(
        last.logprob_info
            .context("missing second logprob")?
            .top_logprobs,
        [(24, 0.0)]
    );
    assert_eq!(*mask.committed.lock(), [18, 24]);
    assert_eq!(*mask.pending.lock(), [Vec::<u32>::new(), Vec::new()]);
    Ok(())
}
