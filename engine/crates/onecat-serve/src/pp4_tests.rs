// SPDX-License-Identifier: LicenseRef-MITNC-1.0

use super::*;
use crate::chat_template::TemplateFamily;

const QUESTION: &str = "What is 17 times 23? Answer with the number only.";

fn prepare(value: Value, endpoint: Endpoint) -> Result<Job, String> {
    let renderer = ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::Qwen4)?;
    let request: Request = serde_json::from_value(value).map_err(|e| e.to_string())?;
    // Actual generation_config.json profile of Qwen4-35B-A3B.
    let defaults = DefaultSamplingConfig::from_json(
        &json!({"do_sample":true,"temperature":1.0,"top_p":0.95,"top_k":20}),
    );
    request.prepare(
        endpoint,
        &renderer,
        "q4",
        &ServeOpsConfig::default(),
        &defaults,
    )
}

#[test]
fn pp4_chat_uses_qwen4_text_template_and_raw_keeps_bytes() -> Result<(), String> {
    let chat = prepare(
        json!({
            "model": "q4", "messages": [{"role": "user", "content": QUESTION}],
            "max_tokens": 2000, "temperature": 0, "stream": false,
            "chat_template_kwargs": {"enable_thinking": false}
        }),
        Endpoint::Chat,
    )?;
    assert_eq!(chat.sampling.max_tokens, 2000);
    assert!(chat.sampling.is_pure_greedy());
    assert_eq!(
        chat.prompt,
        format!(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{QUESTION}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
    );
    let raw = prepare(
        json!({"model":"q4", "prompt": &chat.prompt, "max_tokens": 3}),
        Endpoint::Raw,
    )?;
    assert_eq!(raw.prompt, chat.prompt);
    assert_eq!(raw.sampling.max_tokens, 3);
    Ok(())
}

#[test]
fn pp4_thinking_chat_separates_reasoning_from_the_visible_answer() -> Result<(), String> {
    let chat = prepare(
        json!({"messages": [{"role":"user","content":QUESTION}]}),
        Endpoint::Chat,
    )?;
    let Format::Chat(mode) = chat.format else {
        return Err("chat was treated as raw text".into());
    };
    assert!(chat.prompt.ends_with("<|im_start|>assistant\n<think>"));
    let message = chat_message(mode, "17 × 23 = 391</think>391", FinishReason::Stop);
    assert_eq!(message["content"], "391");
    assert_eq!(message["reasoning_content"], "17 × 23 = 391");
    Ok(())
}

#[test]
fn pp4_refuses_unsupported_requests_before_admission() {
    for (key, value) in [
        ("model", json!("other")),
        ("max_tokens", json!(0)),
        ("temperature", json!(-0.3)),
        ("n", json!(2)),
        ("stream", json!("true")),
        ("stop", json!("391")),
        ("tools", json!([])),
        ("logprobs", json!(true)),
        ("top_p", json!(0.0)),
        ("top_p", json!(1.2)),
        ("top_k", json!(-2)),
        ("min_p", json!(1.01)),
        ("chat_template_kwargs", json!({"tools": []})),
    ] {
        let mut input = json!({"messages": [{"role": "user", "content": QUESTION}]});
        input[key] = value;
        assert!(prepare(input, Endpoint::Chat).is_err(), "{key}");
    }
    for input in [
        json!({"messages":[]}),
        json!({"prompt":QUESTION}),
        json!({"messages":[{"role":"tool","content":QUESTION}]}),
        json!({"messages":[{"role":"user","content":[{"type":"image_url"}]}]}),
        json!({"messages":[{"role":"user","content":QUESTION,"tool_calls":[]}]}),
        json!({"messages":[{"role":"user","content":QUESTION}],
            "enable_thinking":true, "chat_template_kwargs":{"enable_thinking":false}}),
    ] {
        assert!(prepare(input, Endpoint::Chat).is_err());
    }
    for input in [
        json!({"prompt":""}),
        json!({"prompt":[QUESTION]}),
        json!({"prompt":QUESTION,"enable_thinking":true}),
        json!({"prompt":QUESTION,"messages":[]}),
    ] {
        assert!(prepare(input, Endpoint::Raw).is_err());
    }
}

#[test]
fn pp4_dropped_request_signals_the_active_generation() {
    let cancel = Arc::new(AtomicBool::new(false));
    let guard = CancelOnDrop(Arc::clone(&cancel));
    assert!(!cancel.load(Ordering::Acquire));
    drop(guard);
    assert!(cancel.load(Ordering::Acquire));
}

#[test]
fn pp4_client_raw_sampled_stream() -> Result<(), String> {
    let raw = prepare(
        json!({"model":"q4", "prompt":QUESTION, "max_tokens": 16,
            "stream":true, "stream_options":{"include_usage":true},
            "seed":42, "temperature":0.8, "top_p":0.9, "top_k":32, "min_p":0.03, "return_token_ids":true}),
        Endpoint::Raw,
    )?;
    assert_eq!(raw.prompt, QUESTION);
    assert_eq!(raw.sampling.seed, 42);
    assert_eq!(
        (
            raw.sampling.temperature,
            raw.sampling.top_p,
            raw.sampling.top_k,
            raw.sampling.min_p
        ),
        (0.8, 0.9, 32, 0.03)
    );
    assert_eq!(raw.sampling.max_tokens, 16);
    assert!(raw.stream.is_some_and(|s| s.include_usage));
    assert!(raw.return_token_ids);
    Ok(())
}

#[test]
fn pp4_client_chat_text_parts() -> Result<(), String> {
    let chat = prepare(
        json!({"messages":[{"role":"user","content":[{"type":"text","text":QUESTION}]}],
            "stream":true, "enable_thinking":false, "seed":42}),
        Endpoint::Chat,
    )?;
    assert!(chat.stream.is_some());
    assert_eq!(
        (
            chat.sampling.temperature,
            chat.sampling.top_p,
            chat.sampling.top_k,
            chat.sampling.seed
        ),
        (1.0, 0.95, 20, 42)
    );
    assert_eq!(
        chat.prompt,
        format!(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{QUESTION}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
    );
    Ok(())
}

#[test]
fn pp4_client_missing_features_are_explicit() {
    for (input, why) in [
        (
            json!({"messages":[{"role":"user", "content":[{"type":"image_url"}]}]}),
            "picture",
        ),
        (
            json!({"messages":[{"role":"user", "content":QUESTION}],"logprobs":true}),
            "does not support logprobs",
        ),
    ] {
        let Err(msg) = prepare(input, Endpoint::Chat) else {
            panic!("accepted {why}");
        };
        assert!(msg.contains(why), "{msg}");
    }
}
