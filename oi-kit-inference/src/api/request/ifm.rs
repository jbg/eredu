//! Recognition from rendered IFM protocol behavior and tokenizer properties.

use oi_kit_inference_text::tokenizer::{ModelChatTemplate, Tokenizer};
use serde_json::{json, Map, Value};

use super::{ChatCapabilityRejection, ChatRequestError, ChatTemplateRequest, TextModelError};
use crate::runtime::chat::{
    dialect::{DialectParameters, DECLARATIVE_DIALECT},
    ifm, PreparedFormatProfile, ReasoningEffortControl,
};

pub(super) fn recognize(
    tokenizer: &mut Tokenizer,
    template: &ModelChatTemplate,
    model_id: &str,
    request: &ChatTemplateRequest,
) -> Result<Option<PreparedFormatProfile>, TextModelError> {
    if super::resolve_structural_tokens(
        tokenizer,
        &["<|ifm|im_start|>".into(), "<|ifm|im_end|>".into()],
    )
    .is_err()
    {
        return Ok(None);
    }
    let user = json!({"role": "user", "content": "__oi_kit_inference_ifm_probe__"});
    // Establish the protocol independently of model names or source text.
    for &(effort, prefix, _) in &ifm::REASONING {
        let kwargs = Map::from_iter([("reasoning_effort".into(), json!(effort))]);
        let rendered = tokenizer.apply_chat_template_json(
            template.clone(),
            [vec![user.clone()]],
            Some(&[]),
            model_id,
            true,
            Some(&kwargs),
        );
        if !rendered
            .ok()
            .and_then(|v| v.into_iter().next())
            .is_some_and(|text| {
                text.contains("<|ifm|im_start|>user\n__oi_kit_inference_ifm_probe__<|ifm|im_end|>")
                    && text.ends_with(&format!("<|ifm|im_start|>assistant\n{prefix}"))
            })
        {
            return Ok(None);
        }
    }
    let mut kwargs = request.extra_template_kwargs.clone();
    if let Some(effort) = &request.reasoning_effort {
        kwargs.insert("reasoning_effort".into(), json!(effort));
    }
    if let Some(enabled) = request.enable_thinking {
        kwargs.insert("enable_thinking".into(), json!(enabled));
    }
    let effort = kwargs
        .get("reasoning_effort")
        .map_or(Some("high"), Value::as_str)
        .filter(|effort| ["high", "medium", "low"].contains(effort))
        .ok_or_else(|| ChatRequestError::InvalidOption {
            field: "reasoning_effort".into(),
            reason: "must be high, medium, or low".into(),
        })?;
    let format = kwargs
        .get("tool_call_format")
        .map_or(Some("xml"), Value::as_str)
        .filter(|format| ["json", "xml", "xml_typed"].contains(format))
        .ok_or_else(|| ChatRequestError::InvalidOption {
            field: "tool_call_format".into(),
            reason: "must be json, xml, or xml_typed".into(),
        })?;
    let disabled = kwargs.get("enable_thinking") == Some(&Value::Bool(false));
    if disabled {
        let rendered = tokenizer.apply_chat_template_json(
            template.clone(),
            [vec![user.clone()]],
            Some(&[]),
            model_id,
            true,
            Some(&kwargs),
        )?;
        if !rendered[0].ends_with("<ifm|think>\n</ifm|think>\n") {
            return Err(ChatCapabilityRejection::ReasoningControl {
                control: "enable_thinking".into(),
                reason: "The selected IFM template does not expose a reasoning-disable control"
                    .into(),
            }
            .into());
        }
    }
    let prefilled = request.add_generation_prompt;
    let spec = ifm::spec(format, effort, prefilled, disabled).expect("validated IFM controls");
    let mut profile = super::prepare_format_profile("");
    profile.identity = Some("ifm.channels.v1".into());
    profile.dialect = Some(&DECLARATIVE_DIALECT);
    profile.dialect_parameters = Some(DialectParameters::Declarative(spec));

    profile.required_structural_tokens = vec!["<|ifm|im_start|>".into(), "<|ifm|im_end|>".into()];
    for &(_, opening, closing) in &ifm::REASONING {
        for marker in [opening.trim_end(), closing] {
            if super::resolve_structural_tokens(tokenizer, &[marker.into()]).is_ok() {
                profile.required_structural_tokens.push(marker.into());
            }
        }
    }
    profile.stop_sequences = vec!["<|ifm|im_end|>".into()];
    profile.reasoning_effort_control = Some(ReasoningEffortControl {
        kwarg: "reasoning_effort",
        supported: &["high", "medium", "low"],
    });
    profile.native_tool_unavailable_reason = Some(
        "IFM reasoning was recognized, but tool rendering or tokens were not established".into(),
    );

    let tools = vec![json!({"type": "function", "function": {
        "name": "oi_kit_inference_ifm_probe", "description": "Probe", "parameters": {
            "type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]
        }
    }})];
    let messages = vec![
        user,
        json!({"role": "assistant", "think": "__oi_kit_inference_think_probe__", "content": "", "tool_calls": [{
            "type": "function", "id": "probe", "function": {"name": "oi_kit_inference_ifm_probe", "arguments": {"value": "__oi_kit_inference_value_probe__"}}
        }]}),
        json!({"role": "tool", "tool_call_id": "probe", "content": "__oi_kit_inference_result_probe__"}),
    ];
    let rendered = tokenizer
        .apply_chat_template_json(
            template.clone(),
            [messages],
            Some(&tools),
            model_id,
            true,
            Some(&kwargs),
        )
        .ok()
        .and_then(|rendered| rendered.into_iter().next());
    let expected_call = match format {
        "json" => "<ifm|tool_call>{\"name\": \"oi_kit_inference_ifm_probe\", \"arguments\": {\"value\": \"__oi_kit_inference_value_probe__\"}}</ifm|tool_call>",
        "xml" => "<ifm|tool_call>oi_kit_inference_ifm_probe\n<ifm|arg_key>value</ifm|arg_key>\n<ifm|arg_value>__oi_kit_inference_value_probe__</ifm|arg_value>\n</ifm|tool_call>",
        "xml_typed" => "<ifm|tool_call>oi_kit_inference_ifm_probe\n<ifm|arg_key>value</ifm|arg_key>\n<ifm|arg_type>string</ifm|arg_type>\n<ifm|arg_value>__oi_kit_inference_value_probe__</ifm|arg_value>\n</ifm|tool_call>",
        _ => unreachable!(),
    };
    let tool_rendering = rendered.as_deref().is_some_and(|text| {
        text.contains(expected_call)
            && text
                .contains("<|ifm|im_start|>tool\n__oi_kit_inference_result_probe__<|ifm|im_end|>")
            && text.contains("<ifm|think>\n__oi_kit_inference_think_probe__")
            && text.contains("</ifm|think>")
            && text.contains("<ifm|tool_calls>\n")
            && text.contains("\n</ifm|tool_calls>")
    });
    if tool_rendering {
        if let Some(tools) = super::recognized_tool_profile(
            tokenizer,
            "ifm.tools.v1",
            &DECLARATIVE_DIALECT,
            DialectParameters::Declarative(spec),
            true,
            false,
        ) {
            profile.identity = tools.identity;
            profile.tool_dialect = tools.tool_dialect;
            profile.tool_dialect_parameters = tools.tool_dialect_parameters;
            profile.tool_required_structural_tokens = tools.tool_required_structural_tokens;
            profile.supports_mapping_tool_arguments = true;
            profile.supports_tool_input_rendering = true;
            profile.native_tool_unavailable_reason = None;
        }
    }
    if format != "json" {
        super::validate_tagged_history(&request.messages, "</ifm|arg_value>", "IFM")?;
    }
    Ok(Some(profile))
}
