// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;
use crate::chat_template::try_extract_content_and_media;
use serde_json::json;

// The same small, valid PNG used by the packaged HTTP check.
const PNG: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

#[test]
fn pp4_all_three_image_forms_refuse_before_decode() -> Result<()> {
    let data = format!("data:image/png;base64,{PNG}");
    for part in [
        json!({"type":"image_url","image_url":{"url":data}}),
        json!({"type":"input_image","image_url":data}),
        json!({"type":"image","source":{"type":"base64","media_type":"image/png","data":PNG}}),
    ] {
        let input = json!([{"type":"text","text":"What is 17 times 23?"},part]);
        let (_, media) = try_extract_content_and_media(Some(&input)).map_err(anyhow::Error::msg)?;
        assert_eq!(media.len(), 1);
        let err = validate_request_media(&media, false, "qwen4", true).unwrap_err();
        assert_eq!(
            err.to_string(),
            "vision_unsupported: Qwen4 PP4 serves text only. Remove images and videos from this request."
        );
        assert!(validate_request_media(&media, true, "qwen4", false).is_ok());
        assert_eq!(
            validate_request_media(&media, false, "qwen4", false)
                .unwrap_err()
                .to_string(),
            validate_media_support(&media, false, "qwen4")
                .unwrap_err()
                .to_string()
        );
    }
    validate_request_media(&[], false, "qwen4", true)
}
