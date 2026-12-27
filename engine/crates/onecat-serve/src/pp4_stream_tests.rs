// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::*;
use crate::openai::openai_prompt::ReasoningParse;
use axum::body::to_bytes;
use onecat_engine::OnecatTokenizer;
use serde_json::Value;
use std::time::Duration;

// These seven entries and decoder settings are from the Qwen4-35B-A3B
// tokenizer. Feed the two byte IDs for é separately to exercise holdback.
fn tokenizer() -> Result<OnecatTokenizer> {
    let data = json!({
        "version":"1.0",
        "model":{"type":"BPE","merges":[],"ignore_merges":true,
            "vocab":{"1":16,"3":18,"9":24,"©":102,"Ã":127,"<|im_end|>":248046,"</think>":248069}},
        "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
        "added_tokens":[
            {"id":248046,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":248069,"content":"</think>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
        ]
    });
    let tok = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&data)?)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(OnecatTokenizer::from_hf(tok))
}

fn model() -> ModelCard {
    ModelCard {
        id: "q4".to_owned(),
        object: "model",
        created: unix_now(),
        owned_by: "1cat",
        max_model_len: 262144,
        input_modalities: vec!["text"],
    }
}

fn session<F>(run: F) -> (Arc<AtomicBool>, Session)
where
    F: FnOnce(Sink) -> Batch + Send + 'static,
{
    let cancel = Arc::new(AtomicBool::new(false));
    let deadline = Instant::now() + Duration::from_secs(5);
    let (tx, rx) = mpsc::channel(8);
    let sink = Sink {
        tx,
        cancel: cancel.clone(),
        deadline,
    };
    let task = tokio::task::spawn_blocking(move || run(sink));
    (
        cancel.clone(),
        Session {
            guard: CancelOnDrop(cancel),
            deadline,
            timeout_secs: 5,
            alive: Arc::new(AtomicBool::new(true)),
            rx,
            task,
            pending: VecDeque::new(),
            finished: false,
        },
    )
}

#[tokio::test]
async fn pp4_stream_keeps_split_bytes_reasoning_and_eos_ids() -> Result<()> {
    let tok = tokenizer()?;
    for chat in [false, true] {
        let format = if chat {
            Format::Chat(ReasoningParse {
                parse_reasoning: true,
                implicit_thinking: true,
            })
        } else {
            Format::Raw
        };
        let mut output = Output::new(
            &model(),
            format,
            Some(StreamOptions {
                include_usage: true,
                continuous_usage_stats: false,
            }),
            true,
        );
        let mut decoder = IncrementalDecoder::new(39);
        let ids = if chat {
            vec![127, 102, 248069, 18, 24, 16, 248046]
        } else {
            vec![127, 102, 18, 24, 16, 248046]
        };
        let mut deltas = Vec::new();
        for &id in &ids[..ids.len() - 1] {
            deltas.extend(output.push(decoder.push(&tok, id, None)?)?);
        }
        assert!(!deltas.is_empty());
        let last = output.push(decoder.push(&tok, 248046, Some(FinishReason::Stop))?)?;
        let (_, s) = session(move |sink| {
            sink.send(deltas).unwrap();
            Batch::Last(last)
        });
        let response = s.response().await;
        assert_eq!(response.headers()["x-accel-buffering"], "no");
        let bytes = to_bytes(response.into_body(), 65536).await?;
        let data = std::str::from_utf8(&bytes)?;
        let mut rows = data
            .lines()
            .filter_map(|s| s.strip_prefix("data: "))
            .collect::<Vec<_>>();
        assert_eq!(rows.pop(), Some("[DONE]"));
        let frames = rows
            .into_iter()
            .map(serde_json::from_str::<Value>)
            .collect::<serde_json::Result<Vec<_>>>()?;
        let usage = frames.last().context("missing usage")?;
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["prompt_tokens"], 39);
        assert_eq!(usage["usage"]["completion_tokens"], ids.len());
        assert_eq!(
            frames[frames.len() - 2]["choices"][0]["finish_reason"],
            "stop"
        );
        let emitted = frames
            .iter()
            .filter_map(|f| f["choices"][0]["token_ids"].as_array())
            .flatten()
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(json!(emitted), json!(ids));
        let column = |path: &str| {
            frames
                .iter()
                .filter_map(|f| f.pointer(path).and_then(Value::as_str))
                .collect::<String>()
        };
        if chat {
            assert_eq!(column("/choices/0/delta/reasoning_content"), "é");
            assert_eq!(column("/choices/0/delta/content"), "391");
        } else {
            assert_eq!(column("/choices/0/text"), "é391");
        }
    }
    Ok(())
}

#[tokio::test]
async fn pp4_stream_drop_releases_waiting_sender() -> Result<()> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let (result, done) = tokio::sync::oneshot::channel();
    let (cancel, s) = session(move |sink| {
        sink.send(vec!["391".into()]).unwrap();
        rx.blocking_recv().unwrap();
        let error = sink.send(vec!["391".into()]).unwrap_err();
        result.send(error.is::<Cancelled>()).unwrap();
        Batch::Http(unavailable())
    });
    let response = s.response().await;
    assert!(!cancel.load(Ordering::Acquire));
    drop(response);
    assert!(cancel.load(Ordering::Acquire));
    tx.send(()).unwrap();
    assert!(done.await?);
    Ok(())
}
