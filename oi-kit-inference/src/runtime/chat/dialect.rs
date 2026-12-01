//! Internal format-dialect implementations.

mod snapshot;

use std::{
    any::Any,
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use llguidance::api::TopLevelGrammar;
use serde_json::Value;

use crate::{
    runtime::chat::constraints::{parse_tools, tool_call_bounds, tool_call_schema},
    runtime::chat::{ParallelToolCallPolicy, ToolChoice},
    runtime::generation::streaming::{JsonFragmentBuffer, ProtocolParser, SemanticEventSink},
};

/// How a dialect wants the checkpoint template's generation prompt handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GenerationPromptBehavior {
    /// Honor the caller's `add_generation_prompt` request.
    HonorRequest,
    /// Always render the checkpoint generation prompt.
    Always,
}

impl GenerationPromptBehavior {
    pub(crate) fn resolve(self, requested: bool) -> bool {
        match self {
            Self::HonorRequest => requested,
            Self::Always => true,
        }
    }
}

/// Opaque, registry-owned parameters passed to a reusable dialect.
#[derive(Clone, Copy)]
pub(crate) enum DialectParameters {
    Declarative(&'static DeclarativeDialectSpec),
    BoundDeclarative(&'static DeclarativeDialectSpec, ReasoningFraming),
    Custom(&'static (dyn Any + Send + Sync)),
}

impl DialectParameters {
    pub(crate) fn custom<T: Any + Send + Sync>(&self) -> Result<&'static T, String> {
        match self {
            Self::Custom(parameters) => parameters
                .downcast_ref()
                .ok_or_else(|| "custom dialect received parameters of the wrong type".into()),
            Self::Declarative(_) | Self::BoundDeclarative(..) => {
                Err("custom dialect received declarative dialect parameters".into())
            }
        }
    }

    pub(crate) fn ptr_eq(self, other: Self) -> bool {
        match (self, other) {
            (Self::Declarative(left), Self::Declarative(right)) => std::ptr::eq(left, right),
            (Self::BoundDeclarative(left, a), Self::BoundDeclarative(right, b)) => {
                std::ptr::eq(left, right) && a == b
            }
            (Self::Custom(left), Self::Custom(right)) => std::ptr::eq(left, right),
            _ => false,
        }
    }
}

impl fmt::Debug for DialectParameters {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Declarative(spec) => formatter.debug_tuple("Declarative").field(spec).finish(),
            Self::BoundDeclarative(spec, framing) => formatter
                .debug_tuple("BoundDeclarative")
                .field(spec)
                .field(framing)
                .finish(),
            Self::Custom(_) => formatter.write_str("Custom(..)"),
        }
    }
}

/// A complete grammar ready for tokenizer-specific compilation.
#[derive(Debug, Clone)]
pub(crate) struct ConstraintConfiguration {
    pub(crate) grammar: TopLevelGrammar,
}

/// Internal contract shared by declarative and custom format dialects.
pub(crate) trait FormatDialect: fmt::Debug + Send + Sync {
    /// Restrictions in addition to the shared wire-name validation.
    fn tool_name_constraint(
        &self,
        _parameters: DialectParameters,
    ) -> Result<ToolNameConstraint, String> {
        Ok(ToolNameConstraint::Any)
    }

    fn generation_prompt_behavior(
        &self,
        parameters: DialectParameters,
    ) -> Result<GenerationPromptBehavior, String>;

    fn reasoning_template_kwarg(
        &self,
        _parameters: DialectParameters,
    ) -> Result<&'static str, String> {
        Ok("enable_thinking")
    }

    fn supports_reasoning_parsing(&self, _parameters: DialectParameters) -> bool {
        false
    }

    fn supports_tool_reasoning(&self, _parameters: DialectParameters) -> Result<bool, String> {
        Ok(true)
    }

    fn constraint_configuration(
        &self,
        parameters: DialectParameters,
        tools: &[Value],
        tool_choice: ToolChoice,
        parallel_tool_calls: ParallelToolCallPolicy,
        resolved_structural_token_ids: &[u32],
    ) -> Result<ConstraintConfiguration, String>;

    fn auto_activation_trigger(
        &self,
        parameters: DialectParameters,
    ) -> Result<Option<&'static str>, String>;

    fn required_structural_tokens(
        &self,
        parameters: DialectParameters,
    ) -> Result<&'static [&'static str], String>;

    fn stop_sequences(
        &self,
        parameters: DialectParameters,
    ) -> Result<&'static [&'static str], String>;

    fn incremental_parser_state(
        &self,
        parameters: DialectParameters,
    ) -> Result<Box<dyn ProtocolParser<Error = String>>, String>;

    /// Builds response framing with optional native-tool parsing and schemas.
    /// Delimiters for tool envelopes are active only for a requested tool surface;
    /// reasoning and visible-text framing remain available independently.
    fn incremental_parser_state_for_request(
        &self,
        parameters: DialectParameters,
        _tools: &[Value],
        _tool_surface: bool,
    ) -> Result<Box<dyn ProtocolParser<Error = String>>, String> {
        self.incremental_parser_state(parameters)
    }
}

/// An exact prefix/suffix pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExactEnvelope {
    pub(crate) prefix: &'static str,
    pub(crate) suffix: &'static str,
}

/// A delimited semantic text channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DelimitedChannel {
    pub(crate) prefix: &'static str,
    pub(crate) suffix: &'static str,
    /// Whether the channel must occur before a tool-call collection.
    pub(crate) required: bool,
    /// Whether the template's generation prompt has already emitted `prefix`.
    pub(crate) prefix_in_prompt: bool,
}

/// Request-bound reasoning for a declarative tool envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReasoningFraming {
    pub(crate) channel: Option<DelimitedChannel>,
    pub(crate) special_tokens: [Option<(&'static str, u32)>; 2],
}

fn delimiter_parts(delimiter: &str) -> (&str, &str, &str) {
    let marker = delimiter.trim_matches('\n');
    let (before, after) = delimiter
        .split_once(marker)
        .expect("delimiter contains marker");
    (before, marker, after)
}

fn framing_newlines(input: &str, newlines: &str, final_input: bool) -> Option<usize> {
    if input.starts_with(newlines) {
        Some(newlines.len())
    } else if !final_input && newlines.starts_with(input) {
        None
    } else {
        Some(0)
    }
}

/// Exact JSON syntax and semantic fields for one function call.
///
/// The JSON object validated against the selected function schema may be bare
/// or surrounded by exact syntax such as an outer wrapper object. Protocol
/// call markers remain in [`DeclarativeDialectSpec::call`], so XML, channel,
/// collection, and stop handling stay shared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct JsonFunctionEnvelope {
    pub(crate) envelope: ExactEnvelope,
    pub(crate) name_field: &'static str,
    pub(crate) arguments_field: &'static str,
    pub(crate) call_id: Option<DeclarativeCallId>,
}

/// JSON payload shape emitted by the dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeclarativePayloadShape {
    /// Every call envelope contains one JSON object.
    JsonObject,
    /// One call envelope contains a JSON list of call objects.
    JsonList,
    /// Every call envelope contains an exact tool name followed by one JSON
    /// argument object.
    NamedJsonArguments(NamedJsonArgumentsEncoding),
    /// Every call names a function and emits one tagged block per top-level
    /// argument. String values are raw; all other values remain JSON.
    TaggedParameters(TaggedParametersEncoding),
    /// Every call envelope contains an exact name marker, a declared tool
    /// name, and one structurally quoted JSON argument object.
    StructuralObject(StructuralObjectEncoding),
}

/// Tag delimiters for individually tagged parameters. XML whitespace is allowed
/// between structural tags. A single LF or CRLF framing each parameter value is
/// optional; matching framing line breaks are removed and other bytes preserved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TaggedParametersEncoding {
    pub(crate) function_prefix: &'static str,
    pub(crate) function_name_suffix: &'static str,
    pub(crate) parameter_prefix: &'static str,
    pub(crate) parameter_name_suffix: &'static str,
    /// Optional compact JSON-schema type annotation between name and value.
    pub(crate) parameter_type: Option<ExactEnvelope>,
    /// Separate opening value tag, or empty when the name delimiter opens it.
    pub(crate) parameter_value_prefix: &'static str,
    /// Remove optional paired LF/CRLF framing around raw values.
    pub(crate) strip_value_framing: bool,
    pub(crate) parameter_suffix: &'static str,
    pub(crate) function_suffix: &'static str,
}

/// Exact syntax around a tool name followed by a JSON argument object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NamedJsonArgumentsEncoding {
    /// Exact delimiter between the tool name and its JSON arguments.
    pub(crate) name_suffix: &'static str,
    /// Exact syntax between the JSON argument object and the call suffix.
    pub(crate) arguments_suffix: &'static str,
    /// Protocol-level restriction on names exposed to the model.
    pub(crate) name_constraint: ToolNameConstraint,
    /// Optional protocol-native identifier surrounding the selected tool name.
    pub(crate) call_id: Option<NamedCallIdEncoding>,
}

/// Syntax for a protocol identifier such as `functions.get_weather:0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NamedCallIdEncoding {
    /// Exact prefix before the declared function name.
    pub(crate) prefix: &'static str,
    /// Exact delimiter before a nonnegative decimal call index.
    pub(crate) index_separator: &'static str,
}

/// Restrictions imposed on function names by a tool output protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToolNameConstraint {
    /// Any non-empty tool name accepted by the shared tool-schema parser.
    Any,
    /// ASCII letters, digits, underscores, and dashes up to an exact maximum.
    AsciiAlphanumericUnderscoreDash { max_length: usize },
    /// An ASCII Python function identifier, excluding Python keywords.
    PythonIdentifier,
}

impl ToolNameConstraint {
    pub(super) fn validate(self, name: &str) -> Result<(), String> {
        match self {
            Self::Any => Ok(()),
            Self::PythonIdentifier => super::lfm2::validate_function_name(name),
            Self::AsciiAlphanumericUnderscoreDash { max_length } => {
                if max_length == 0 {
                    return Err("declarative tool-name limit must be positive".into());
                }
                if name.len() > max_length
                    || !name
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
                {
                    return Err(format!(
                        "tool function name {name:?} must contain at most {max_length} ASCII letters, digits, underscores, or dashes"
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Exact surface syntax for a JSON object whose strings use a structural
/// delimiter and whose object keys are emitted without ordinary JSON quotes.
///
/// This remains JSON-valued: the incremental parser normalizes every accepted
/// object to canonical JSON before emitting tool argument events.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StructuralObjectEncoding {
    pub(crate) name_prefix: &'static str,
    pub(crate) string_delimiter: &'static str,
}

/// How parallel calls occupy call envelopes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParallelCallLayout {
    /// Each JSON object gets its own repeated call envelope.
    RepeatedEnvelopes,
    /// All call objects share one envelope as a JSON list.
    SingleEnvelope,
}

/// A protocol-owned identifier carried by every JSON call object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DeclarativeCallId {
    pub(crate) field: &'static str,
    /// Exact Unicode scalar-value length required by the protocol.
    pub(crate) length: Option<usize>,
}

/// A deliberately bounded description of a native output dialect.
///
/// This is not a parser language. It describes only exact framing, delimited
/// reasoning/text channels, and tool calls represented as JSON objects or as
/// one JSON list. Any shape outside those constraints needs a custom dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DeclarativeDialectSpec {
    pub(crate) generation_prompt_behavior: GenerationPromptBehavior,
    /// Template variable controlled by [`crate::runtime::chat::ChatTemplateRequest::enable_thinking`].
    pub(crate) reasoning_template_kwarg: &'static str,
    /// Whether the dialect preserves reasoning semantics while native tools are active.
    pub(crate) supports_tool_reasoning: bool,
    /// Optional exact prefix and suffix around the complete call collection.
    /// Both are empty when each call envelope stands on its own; either side
    /// may otherwise be empty for marker-only or terminal-only protocols.
    pub(crate) output: ExactEnvelope,
    pub(crate) call: ExactEnvelope,
    pub(crate) payload_shape: DeclarativePayloadShape,
    pub(crate) json_function: Option<&'static JsonFunctionEnvelope>,
    pub(crate) reasoning_channel: Option<DelimitedChannel>,
    pub(crate) text_channel: Option<DelimitedChannel>,
    /// Whether un-delimited visible assistant text may precede tool calls.
    pub(crate) raw_text_before_calls: bool,
    pub(crate) call_separator: &'static str,
    pub(crate) parallel_layout: ParallelCallLayout,
    /// Maximum number of function definitions exposed by the protocol.
    pub(crate) protocol_max_tools: Option<usize>,
    /// Protocol-level cap applied in addition to the caller's parallel policy.
    pub(crate) protocol_max_calls: Option<usize>,
    pub(crate) auto_activation_trigger: Option<&'static str>,
    pub(crate) required_structural_tokens: &'static [&'static str],
    pub(crate) stop_sequences: &'static [&'static str],
}

impl DeclarativeDialectSpec {
    fn validate(&self) -> Result<(), String> {
        if self.reasoning_template_kwarg.is_empty() {
            return Err("declarative reasoning template kwarg must be non-empty".into());
        }
        match self.payload_shape {
            DeclarativePayloadShape::JsonObject | DeclarativePayloadShape::JsonList => {
                let function = self.json_function.ok_or_else(|| {
                    "declarative JSON payloads require a function envelope".to_owned()
                })?;
                if function.name_field.is_empty() || function.arguments_field.is_empty() {
                    return Err("declarative name and arguments fields must be non-empty".into());
                }
                if function.name_field == function.arguments_field {
                    return Err("declarative name and arguments fields must be distinct".into());
                }
                if let Some(call_id) = function.call_id {
                    if call_id.field.is_empty() {
                        return Err("declarative call ID field must be non-empty".into());
                    }
                    if call_id.field == function.name_field
                        || call_id.field == function.arguments_field
                    {
                        return Err(
                            "declarative call ID, name, and arguments fields must be distinct"
                                .into(),
                        );
                    }
                }
            }
            DeclarativePayloadShape::NamedJsonArguments(encoding) => {
                if encoding.name_suffix.is_empty() {
                    return Err(
                        "declarative named JSON arguments require a non-empty name delimiter"
                            .into(),
                    );
                }
                encoding.name_constraint.validate("valid_name")?;
                if encoding.call_id.is_some_and(|call_id| {
                    call_id.prefix.is_empty() || call_id.index_separator.is_empty()
                }) {
                    return Err(
                        "declarative named call IDs require non-empty prefix and index delimiter"
                            .into(),
                    );
                }
                if self.json_function.is_some() {
                    return Err(
                        "declarative named JSON arguments cannot carry a JSON function envelope"
                            .into(),
                    );
                }
            }
            DeclarativePayloadShape::TaggedParameters(encoding) => {
                if [
                    encoding.function_name_suffix,
                    encoding.parameter_prefix,
                    encoding.parameter_name_suffix,
                    encoding.parameter_suffix,
                    encoding.function_suffix,
                ]
                .iter()
                .any(|delimiter| delimiter.is_empty())
                {
                    return Err("declarative tagged parameters require non-empty delimiters".into());
                }
                if encoding
                    .parameter_type
                    .is_some_and(|tag| tag.prefix.is_empty() || tag.suffix.is_empty())
                {
                    return Err(
                        "declarative parameter type tags require non-empty delimiters".into(),
                    );
                }
                if self.json_function.is_some() {
                    return Err(
                        "declarative tagged parameters cannot carry a JSON function envelope"
                            .into(),
                    );
                }
            }
            DeclarativePayloadShape::StructuralObject(encoding) => {
                if encoding.name_prefix.is_empty() || encoding.string_delimiter.is_empty() {
                    return Err(
                        "declarative structural objects require non-empty name and string markers"
                            .into(),
                    );
                }
                if self.json_function.is_some() {
                    return Err(
                        "declarative structural objects cannot carry a JSON function envelope"
                            .into(),
                    );
                }
            }
        }
        if self
            .auto_activation_trigger
            .is_some_and(|trigger| trigger.is_empty())
        {
            return Err("declarative auto-activation trigger must be non-empty".into());
        }
        for (index, token) in self.required_structural_tokens.iter().enumerate() {
            if token.is_empty() {
                return Err("declarative structural token spelling must be non-empty".into());
            }
            if self
                .required_structural_tokens
                .iter()
                .take(index)
                .any(|other| token.contains(other) || other.contains(token))
            {
                return Err(
                    "declarative structural token spellings must not overlap each other".into(),
                );
            }
        }
        if self.output.prefix.is_empty()
            && (!matches!(
                self.payload_shape,
                DeclarativePayloadShape::JsonObject
                    | DeclarativePayloadShape::NamedJsonArguments(_)
                    | DeclarativePayloadShape::TaggedParameters(_)
                    | DeclarativePayloadShape::StructuralObject(_)
            ) || self.parallel_layout != ParallelCallLayout::RepeatedEnvelopes)
        {
            return Err(
                "only repeated object call envelopes may omit an outer output envelope".into(),
            );
        }
        let bare_json_object = self.payload_shape == DeclarativePayloadShape::JsonObject
            && self.call.prefix.is_empty()
            && self.call.suffix.is_empty()
            && self
                .json_function
                .is_some_and(|function| function.envelope.prefix.is_empty());
        let wrapped_json_object = self.payload_shape == DeclarativePayloadShape::JsonObject
            && self.call.prefix.is_empty()
            && self.call.suffix.is_empty()
            && self.json_function.is_some_and(|function| {
                !function.envelope.prefix.is_empty() && !function.envelope.suffix.is_empty()
            });
        if self.output.prefix.is_empty()
            && !bare_json_object
            && !wrapped_json_object
            && (self.call.prefix.is_empty() || self.call.suffix.is_empty())
        {
            return Err(
                "an unwrapped declarative output requires non-empty exact call delimiters".into(),
            );
        }
        let bare_json_activation = self
            .reasoning_channel
            .filter(|channel| channel.required)
            .or_else(|| self.text_channel.filter(|channel| channel.required))
            .map_or("{", |channel| channel.prefix);
        if bare_json_object && self.auto_activation_trigger != Some(bare_json_activation) {
            return Err(format!(
                "a bare JSON object must use {bare_json_activation:?} as its exact activation trigger"
            ));
        }
        for (name, channel) in [
            ("reasoning", self.reasoning_channel),
            ("text", self.text_channel),
        ] {
            if channel.is_some_and(|channel| channel.prefix.is_empty() || channel.suffix.is_empty())
            {
                return Err(format!(
                    "declarative {name} channel requires non-empty delimiters"
                ));
            }
            if name == "text" && channel.is_some_and(|channel| channel.prefix_in_prompt) {
                return Err(
                    "only declarative reasoning channels may begin in the generation prompt".into(),
                );
            }
        }
        match (self.payload_shape, self.parallel_layout) {
            (DeclarativePayloadShape::JsonObject, ParallelCallLayout::RepeatedEnvelopes)
            | (
                DeclarativePayloadShape::NamedJsonArguments(_),
                ParallelCallLayout::RepeatedEnvelopes,
            )
            | (
                DeclarativePayloadShape::TaggedParameters(_),
                ParallelCallLayout::RepeatedEnvelopes,
            )
            | (
                DeclarativePayloadShape::StructuralObject(_),
                ParallelCallLayout::RepeatedEnvelopes,
            )
            | (DeclarativePayloadShape::JsonList, ParallelCallLayout::SingleEnvelope) => {}
            _ => {
                return Err(
                    "JSON and structural objects require repeated envelopes and JSON lists require one envelope".into(),
                )
            }
        }
        if self.payload_shape == DeclarativePayloadShape::JsonList
            && self.call_separator.trim() != ","
        {
            return Err(
                "a JSON-list call separator must be exactly one comma plus whitespace".into(),
            );
        }
        if self.protocol_max_calls == Some(0) {
            return Err("declarative protocol call limit must be positive".into());
        }
        if self.protocol_max_tools == Some(0) {
            return Err("declarative protocol tool limit must be positive".into());
        }
        Ok(())
    }

    fn lark_grammar(
        &self,
        tools: &[Value],
        tool_choice: ToolChoice,
        parallel_tool_calls: ParallelToolCallPolicy,
        resolved_structural_token_ids: &[u32],
        framing: Option<ReasoningFraming>,
    ) -> Result<String, String> {
        self.validate()?;
        if self.required_structural_tokens.len() != resolved_structural_token_ids.len() {
            return Err(format!(
                "declarative dialect declares {} structural tokens but {} tokenizer IDs were resolved",
                self.required_structural_tokens.len(),
                resolved_structural_token_ids.len()
            ));
        }
        let literal = |text: &str| {
            structural_literal(
                text,
                self.required_structural_tokens,
                resolved_structural_token_ids,
            )
        };
        let reasoning_literal = |delimiter: &str| {
            let Some(framing) = framing else {
                return literal(delimiter);
            };
            let (before, marker, after) = delimiter_parts(delimiter);
            let mut rule = Vec::new();
            if !before.is_empty() {
                rule.push(format!("{}?", literal(before)?));
            }
            rule.push(
                framing
                    .special_tokens
                    .into_iter()
                    .flatten()
                    .find(|(token, _)| *token == marker)
                    .map_or_else(|| literal(marker), |(_, id)| Ok(format!("<[{id}]>")))?,
            );
            if !after.is_empty() {
                rule.push(format!("{}?", literal(after)?));
            }
            Ok::<_, String>(rule.join(" "))
        };
        if self
            .protocol_max_tools
            .is_some_and(|maximum| tools.len() > maximum)
        {
            return Err(format!(
                "declarative protocol accepts at most {} tools, received {}",
                self.protocol_max_tools.expect("checked maximum"),
                tools.len()
            ));
        }
        let (mut min_calls, mut max_calls) =
            tool_call_bounds(tool_choice, parallel_tool_calls, tools)?;
        if tool_choice == ToolChoice::Auto {
            // The grammar is inactive until the exact protocol trigger has
            // already been emitted. Once activated, Auto must complete a call.
            min_calls = 1;
        }
        if let Some(protocol_maximum) = self.protocol_max_calls {
            max_calls = Some(max_calls.map_or(protocol_maximum, |caller_maximum| {
                caller_maximum.min(protocol_maximum)
            }));
        }
        if max_calls.is_some_and(|maximum| maximum < min_calls) {
            return Err("format protocol cannot satisfy the requested tool choice".into());
        }
        if self.call_separator.is_empty()
            && (max_calls.is_none() || max_calls.is_some_and(|maximum| maximum > 1))
            && (self.call.prefix.is_empty() || self.call.suffix.is_empty())
            && self.payload_shape != DeclarativePayloadShape::JsonObject
        {
            return Err(
                "adjacent declarative calls require non-empty exact call delimiters".into(),
            );
        }

        let constrained_reasoning_channel = self
            .reasoning_channel
            .filter(|channel| !(channel.prefix_in_prompt && tool_choice == ToolChoice::Auto));
        let prefilled_with_text = framing.is_some()
            && constrained_reasoning_channel
                .is_some_and(|channel| channel.prefix_in_prompt && !channel.required)
            && self.text_channel.is_none()
            && self.raw_text_before_calls;
        let mut grammar = String::from("start: ");
        if prefilled_with_text {
            grammar.push_str("(reasoning raw_text?)? ");
        } else if let Some(channel) = constrained_reasoning_channel {
            grammar.push_str(if channel.required {
                "reasoning "
            } else {
                "reasoning? "
            });
        }
        if let Some(channel) = self.text_channel {
            grammar.push_str(if channel.required {
                "visible_text "
            } else {
                "visible_text? "
            });
        } else if self.raw_text_before_calls && !prefilled_with_text {
            grammar.push_str("raw_text? ");
        }
        grammar.push_str("tool_output\n");

        if let Some(channel) = constrained_reasoning_channel {
            grammar.push_str(&format!(
                "reasoning: {} channel_text {}\n",
                if channel.prefix_in_prompt {
                    literal("")?
                } else {
                    reasoning_literal(channel.prefix)?
                },
                reasoning_literal(channel.suffix)?
            ));
        }
        if let Some(channel) = self.text_channel {
            grammar.push_str(&format!(
                "visible_text: {} channel_text {}\n",
                literal(channel.prefix)?,
                literal(channel.suffix)?
            ));
        }
        if self.raw_text_before_calls {
            grammar.push_str("raw_text: RAW_TEXT_CHARACTER+\n");
            grammar.push_str("RAW_TEXT_CHARACTER: /[^<]/\n");
        }
        if constrained_reasoning_channel.is_some() || self.text_channel.is_some() {
            grammar.push_str("channel_text: CHANNEL_TEXT_CHARACTER*\n");
            grammar.push_str("CHANNEL_TEXT_CHARACTER: /[^<]/\n");
        }

        let separator = if matches!(
            self.payload_shape,
            DeclarativePayloadShape::TaggedParameters(_)
        ) {
            "tagged_ws".to_owned()
        } else {
            literal(self.call_separator)?
        };
        let calls = repeated_rule("call", &separator, min_calls, max_calls);
        match self.payload_shape {
            DeclarativePayloadShape::JsonObject => {
                let function = self
                    .json_function
                    .expect("validated JSON payload has a function envelope");
                let schema = tool_call_schema(
                    tools,
                    function.name_field,
                    function.arguments_field,
                    function.call_id,
                )?;
                let schema = serde_json::to_string(&schema).expect("JSON schema values serialize");
                if self.output.prefix.is_empty() {
                    grammar.push_str(&format!("tool_output: {calls}\n"));
                } else {
                    grammar.push_str(&format!(
                        "tool_output: {} {} {}\n",
                        literal(self.output.prefix)?,
                        calls,
                        literal(self.output.suffix)?
                    ));
                }
                grammar.push_str(&format!(
                    "call: {} {} call_json {} {}\n",
                    literal(self.call.prefix)?,
                    literal(function.envelope.prefix)?,
                    literal(function.envelope.suffix)?,
                    literal(self.call.suffix)?
                ));
                grammar.push_str(&format!("call_json: %json {schema}\n"));
            }
            DeclarativePayloadShape::JsonList => {
                let function = self
                    .json_function
                    .expect("validated JSON payload has a function envelope");
                let schema = tool_call_schema(
                    tools,
                    function.name_field,
                    function.arguments_field,
                    function.call_id,
                )?;
                let schema = serde_json::to_string(&schema).expect("JSON schema values serialize");
                grammar.push_str(&format!(
                    "tool_output: {} {} \"[\" {} \"]\" {} {}\n",
                    literal(self.output.prefix)?,
                    literal(self.call.prefix)?,
                    calls,
                    literal(self.call.suffix)?,
                    literal(self.output.suffix)?
                ));
                grammar.push_str(&format!(
                    "call: {} call_json {}\n",
                    literal(function.envelope.prefix)?,
                    literal(function.envelope.suffix)?
                ));
                grammar.push_str(&format!("call_json: %json {schema}\n"));
            }
            DeclarativePayloadShape::NamedJsonArguments(encoding) => {
                let tools = parse_tools(tools)?;
                let mut alternatives = Vec::with_capacity(tools.len());
                let mut argument_rules = String::new();
                for (index, tool) in tools.into_iter().enumerate() {
                    encoding.name_constraint.validate(&tool.name)?;
                    let schema = serde_json::to_string(
                        &crate::runtime::chat::tool_schema::arguments_schema(&tool.parameters, "")?,
                    )
                    .expect("JSON schema values serialize");
                    alternatives.push(if let Some(call_id) = encoding.call_id {
                        format!(
                            "{} {} {} /[0-9]+/ {} named_arguments_{index}",
                            literal(call_id.prefix)?,
                            literal(&tool.name)?,
                            literal(call_id.index_separator)?,
                            literal(encoding.name_suffix)?,
                        )
                    } else {
                        format!(
                            "{} {} named_arguments_{index}",
                            literal(&tool.name)?,
                            literal(encoding.name_suffix)?,
                        )
                    });
                    argument_rules.push_str(&format!("named_arguments_{index}: %json {schema}\n"));
                }
                if alternatives.is_empty() {
                    alternatives.push(
                        "\"__oi_kit_inference_unreachable_named_json_tool_call__\"".to_owned(),
                    );
                }
                if self.output.prefix.is_empty() {
                    grammar.push_str(&format!("tool_output: {calls}\n"));
                } else {
                    grammar.push_str(&format!(
                        "tool_output: {} {} {}\n",
                        literal(self.output.prefix)?,
                        calls,
                        literal(self.output.suffix)?
                    ));
                }
                grammar.push_str(&format!(
                    "call: {} named_json_call {} {}\n",
                    literal(self.call.prefix)?,
                    literal(encoding.arguments_suffix)?,
                    literal(self.call.suffix)?
                ));
                grammar.push_str(&format!("named_json_call: {}\n", alternatives.join(" | ")));
                grammar.push_str(&argument_rules);
            }
            DeclarativePayloadShape::TaggedParameters(encoding) => {
                if self.output.prefix.is_empty() {
                    grammar.push_str(&format!("tool_output: {calls}\n"));
                } else {
                    grammar.push_str(&format!(
                        "tool_output: {} {} {}\n",
                        literal(self.output.prefix)?,
                        calls,
                        literal(self.output.suffix)?
                    ));
                }
                grammar.push_str(&format!(
                    "call: {} tagged_ws tagged_call tagged_ws {}\n",
                    literal(self.call.prefix)?,
                    literal(self.call.suffix)?
                ));
                grammar.push_str(&tagged_parameters_grammar(tools, encoding)?);
            }
            DeclarativePayloadShape::StructuralObject(encoding) => {
                if self.output.prefix.is_empty() {
                    grammar.push_str(&format!("tool_output: {calls}\n"));
                } else {
                    grammar.push_str(&format!(
                        "tool_output: {} {} {}\n",
                        literal(self.output.prefix)?,
                        calls,
                        literal(self.output.suffix)?
                    ));
                }
                grammar.push_str(&format!(
                    "call: {} structural_call {}\n",
                    literal(self.call.prefix)?,
                    literal(self.call.suffix)?
                ));
                grammar.push_str(&structural_object_grammar(
                    tools,
                    encoding,
                    self.required_structural_tokens,
                    resolved_structural_token_ids,
                )?);
            }
        }
        Ok(grammar)
    }
}

fn tagged_parameters_grammar(
    tools: &[Value],
    encoding: TaggedParametersEncoding,
) -> Result<String, String> {
    let tools = parse_tools(tools)?;
    let mut rules = String::from("tagged_ws: /[ \\t\\r\\n]*/\n");
    if tools.is_empty() {
        rules.push_str("tagged_call: \"__oi_kit_inference_unreachable_tagged_tool_call__\"\n");
        return Ok(rules);
    }

    let mut tool_rules = Vec::with_capacity(tools.len());
    let mut next_value = 0usize;
    for (tool_index, tool) in tools.iter().enumerate() {
        let properties = tagged_properties(&tool.parameters);
        let required = tool
            .parameters
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect::<BTreeSet<_>>();
        let mut parameter_rules = Vec::with_capacity(properties.len());
        for (name, schema) in properties {
            validate_tagged_parameter_name(&name)?;
            let value_rule = format!("tagged_value_{next_value}");
            next_value += 1;
            let mut value_consumes_suffix = false;
            match tagged_value_kind(&schema)? {
                TaggedValueKind::RawStringOrJson => {
                    rules.push_str(&format!(
                        "{value_rule}[lazy]: /(?s:.)*/ {}\n",
                        literal(encoding.parameter_suffix)
                    ));
                    value_consumes_suffix = true;
                }
                TaggedValueKind::RawString => {
                    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
                        let alternatives = values
                            .iter()
                            .filter_map(Value::as_str)
                            .filter(|value| !value.contains(encoding.parameter_suffix))
                            .flat_map(|value| {
                                if !encoding.strip_value_framing {
                                    return vec![literal(value)];
                                }
                                let mut spellings = vec![
                                    literal(&format!("\n{value}\n")),
                                    literal(&format!("\r\n{value}\r\n")),
                                ];
                                if !value.starts_with('\n') && !value.starts_with("\r\n") {
                                    spellings.push(literal(value));
                                }
                                spellings
                            })
                            .collect::<Vec<_>>();
                        rules.push_str(&format!("{value_rule}: {}\n", alternatives.join(" | ")));
                    } else {
                        rules.push_str(&format!(
                            "{value_rule}[lazy]: /(?s:.)*/ {}\n",
                            literal(encoding.parameter_suffix)
                        ));
                        value_consumes_suffix = true;
                    }
                }
                TaggedValueKind::Json => {
                    let schema = serde_json::to_string(&schema)
                        .expect("validated tagged parameter schemas serialize");
                    rules.push_str(&format!(
                        "{value_rule}: tagged_ws {value_rule}_json tagged_ws\n{value_rule}_json: %json {schema}\n"
                    ));
                }
            }
            let parameter_rule = format!("tagged_parameter_{tool_index}_{}", parameter_rules.len());
            rules.push_str(&format!(
                "{parameter_rule}: {} {} {} {} {value_rule} {} tagged_ws\n",
                literal(encoding.parameter_prefix),
                literal(&name),
                literal(encoding.parameter_name_suffix),
                tagged_value_header_grammar(encoding, &schema),
                if value_consumes_suffix {
                    literal("")
                } else {
                    literal(encoding.parameter_suffix)
                },
            ));
            parameter_rules.push((name, parameter_rule));
        }
        let sequence =
            if !crate::runtime::chat::tool_schema::has_simple_properties(&tool.parameters) {
                let name = format!("tagged_any_parameter_{tool_index}");
                let value = format!("tagged_any_value_{tool_index}");
                rules.push_str(&format!(
                "{name}: {} /[^<>\\r\\n]+/ {} {} {value} tagged_ws\n{value}[lazy]: /(?s:.)*/ {}\n",
                literal(encoding.parameter_prefix),
                literal(encoding.parameter_name_suffix),
                tagged_value_header_grammar(encoding, &Value::Bool(true)),
                literal(encoding.parameter_suffix),
            ));
                format!("{name}*")
            } else {
                tagged_parameter_sequence(&parameter_rules, &required, 0)
            };
        let tool_rule = format!("tagged_tool_{tool_index}");
        rules.push_str(&format!(
            "{tool_rule}: {} {} {} tagged_ws {sequence} {}\n",
            literal(encoding.function_prefix),
            literal(&tool.name),
            literal(encoding.function_name_suffix),
            literal(encoding.function_suffix),
        ));
        tool_rules.push(tool_rule);
    }
    rules.push_str(&format!("tagged_call: {}\n", tool_rules.join(" | ")));
    Ok(rules)
}

fn discard_tagged_whitespace(pending: &mut String) {
    let length = pending.len() - pending.trim_start_matches([' ', '\t', '\r', '\n']).len();
    pending.drain(..length);
}

fn tagged_value_text(raw: &str) -> &str {
    // The opening line break determines framing. Matching it at the end
    // preserves a value's trailing CR when the template uses LF framing.
    for newline in ["\r\n", "\n"] {
        if let Some(value) = raw.strip_prefix(newline) {
            return value.strip_suffix(newline).unwrap_or(value);
        }
    }
    raw
}

fn tagged_parameter_sequence(
    fields: &[(String, String)],
    required: &BTreeSet<&str>,
    index: usize,
) -> String {
    let Some((name, rule)) = fields.get(index) else {
        return literal("");
    };
    let tail = tagged_parameter_sequence(fields, required, index + 1);
    let selected = format!("{rule} {tail}");
    if required.contains(name.as_str()) {
        selected
    } else {
        format!("({selected})?")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TaggedValueKind {
    RawString,
    Json,
    RawStringOrJson,
}

fn tagged_value_kind(schema: &Value) -> Result<TaggedValueKind, String> {
    if schema.get("type").and_then(Value::as_str) == Some("string") {
        return Ok(TaggedValueKind::RawString);
    }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        let strings = values.iter().filter(|value| value.is_string()).count();
        if strings == values.len() {
            return Ok(TaggedValueKind::RawString);
        }
        if strings != 0 {
            return Ok(TaggedValueKind::RawStringOrJson);
        }
    }
    if schema.get("type").and_then(Value::as_str).is_none() {
        return Ok(TaggedValueKind::RawStringOrJson);
    }
    Ok(TaggedValueKind::Json)
}

fn validate_tagged_parameter_name(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name
            .chars()
            .any(|character| matches!(character, '<' | '>' | '\r' | '\n'))
    {
        return Err(format!(
            "tagged parameter name {name:?} must be non-empty and cannot contain tag delimiters or newlines"
        ));
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct TaggedToolSchema {
    parameters: BTreeMap<String, Value>,
    required: BTreeSet<String>,
}

fn tagged_properties(root: &Value) -> serde_json::Map<String, Value> {
    // Resolve simple local references only for the raw-string/JSON wire choice.
    // Validation always uses the complete original schema and its proper scopes.
    fn resolve(schema: &Value, root: &Value, depth: usize) -> Value {
        if depth >= 64 {
            return schema.clone();
        }
        if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
            if let Some(target) = reference
                .strip_prefix('#')
                .and_then(|pointer| root.pointer(pointer))
            {
                return resolve(target, root, depth + 1);
            }
        }
        schema.clone()
    }
    let object = resolve(root, root, 0);
    object
        .get("properties")
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(|properties| properties.iter())
        .map(|(name, schema)| (name.clone(), resolve(schema, root, 0)))
        .collect()
}

fn tagged_tool_catalog(tools: &[Value]) -> Result<BTreeMap<String, TaggedToolSchema>, String> {
    parse_tools(tools)?
        .into_iter()
        .map(|tool| {
            let parameters = tagged_properties(&tool.parameters)
                .into_iter()
                .map(|(name, schema)| {
                    validate_tagged_parameter_name(&name)?;
                    tagged_value_kind(&schema)?;
                    Ok((name, schema))
                })
                .collect::<Result<BTreeMap<_, _>, String>>()?;
            let required = tool
                .parameters
                .get("required")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect();
            Ok((
                tool.name,
                TaggedToolSchema {
                    parameters,
                    required,
                },
            ))
        })
        .collect()
}

fn tagged_value_matches_schema(value: &Value, schema: &Value) -> bool {
    // References may be rooted in the complete tool schema. The sink validates
    // those with the correct scope once the argument object is complete.
    crate::runtime::chat::tool_schema::compile(schema)
        .map_or(true, |validator| validator.is_valid(value))
}

fn tagged_schema_has_union(schema: &Value) -> bool {
    schema
        .get("oneOf")
        .is_some_and(|v| v.as_array().is_some_and(|v| !v.is_empty()))
        || schema
            .get("anyOf")
            .is_some_and(|v| v.as_array().is_some_and(|v| !v.is_empty()))
        || schema
            .get("type")
            .and_then(Value::as_array)
            .is_some_and(|types| types.len() > 1)
        || schema.get("items").is_some_and(tagged_schema_has_union)
        || schema
            .get("properties")
            .and_then(Value::as_object)
            .is_some_and(|properties| properties.values().any(tagged_schema_has_union))
}

/// Compact JSON-schema type spelling used by tagged argument annotations.
/// A union (including nested unions) describes its actual JSON value type.
fn tagged_type_name(schema: &Value, value: Option<&Value>) -> String {
    if tagged_schema_has_union(schema) {
        if let Some(value) = value {
            return match value {
                Value::Null => "null",
                Value::Bool(_) => "boolean",
                Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
                Value::Number(_) => "number",
                Value::String(_) => "string",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
            }
            .into();
        }
    }
    let type_name = schema.get("type").and_then(|kind| {
        kind.as_str().or_else(|| {
            kind.as_array()
                .filter(|types| types.len() == 1)?
                .first()?
                .as_str()
        })
    });
    match type_name {
        Some("array") => format!(
            "array[{}]",
            schema
                .get("items")
                .map_or_else(|| "any".into(), |items| tagged_type_name(items, None))
        ),
        Some(name) => name.into(),
        None if schema.get("$ref").and_then(Value::as_str).is_some() => schema["$ref"]
            .as_str()
            .unwrap()
            .rsplit('/')
            .next()
            .unwrap()
            .into(),
        None if schema.get("properties").is_some() => "object".into(),
        None if schema.get("items").is_some() => {
            format!("array[{}]", tagged_type_name(&schema["items"], None))
        }
        None => "any".into(),
    }
}

fn tagged_value_header_grammar(encoding: TaggedParametersEncoding, schema: &Value) -> String {
    let mut header = String::new();
    if let Some(tag) = encoding.parameter_type {
        let types = if tagged_schema_has_union(schema) {
            [
                "null", "boolean", "integer", "number", "string", "array", "object",
            ]
            .map(literal)
            .join(" | ")
        } else {
            literal(&tagged_type_name(schema, None))
        };
        header = format!(
            "tagged_ws {} ({types}) {} ",
            literal(tag.prefix),
            literal(tag.suffix)
        );
    }
    if !encoding.parameter_value_prefix.is_empty() {
        header.push_str(&format!(
            "tagged_ws {}",
            literal(encoding.parameter_value_prefix)
        ));
    }
    header
}

fn literal(text: &str) -> String {
    serde_json::to_string(text).expect("strings serialize as JSON/Lark literals")
}

fn structural_literal(
    text: &str,
    structural_tokens: &[&str],
    resolved_structural_token_ids: &[u32],
) -> Result<String, String> {
    let mut sequence = Vec::new();
    let mut remaining = text;
    while !remaining.is_empty() {
        let Some((position, structural_index)) = structural_tokens
            .iter()
            .enumerate()
            .filter_map(|(index, token)| remaining.find(token).map(|position| (position, index)))
            .min_by_key(|(position, index)| (*position, *index))
        else {
            sequence.push(literal(remaining));
            break;
        };
        if position > 0 {
            sequence.push(literal(&remaining[..position]));
        }
        sequence.push(format!(
            "<[{}]>",
            resolved_structural_token_ids[structural_index]
        ));
        remaining = &remaining[position + structural_tokens[structural_index].len()..];
    }
    if sequence.is_empty() {
        sequence.push(literal(""));
    }
    Ok(sequence.join(" "))
}

fn repeated_rule(item: &str, separator: &str, minimum: usize, maximum: Option<usize>) -> String {
    if maximum == Some(0) {
        return String::new();
    }
    let tail = if separator == literal("") {
        format!("({item})")
    } else {
        format!("({separator} {item})")
    };
    if minimum == 0 {
        return match maximum {
            Some(1) => format!("{item}?"),
            Some(maximum) => format!("({item} {tail}{{0,{}}})?", maximum - 1),
            None => format!("({item} {tail}*)?"),
        };
    }

    let required = std::iter::once(item.to_owned())
        .chain(std::iter::repeat_n(tail.clone(), minimum - 1))
        .collect::<Vec<_>>()
        .join(" ");
    match maximum {
        Some(maximum) if maximum == minimum => required,
        Some(maximum) => format!("{required} {tail}{{0,{}}}", maximum - minimum),
        None => format!("{required} {tail}*"),
    }
}

fn structural_object_grammar(
    tools: &[Value],
    encoding: StructuralObjectEncoding,
    structural_tokens: &[&str],
    resolved_structural_token_ids: &[u32],
) -> Result<String, String> {
    let tools = parse_tools(tools)?;
    if tools.is_empty() {
        return Ok(
            "structural_call: \"__oi_kit_inference_unreachable_structural_tool_call__\"\n".into(),
        );
    }

    let resolver = StructuralLiteralResolver {
        structural_tokens,
        resolved_structural_token_ids,
    };
    let mut builder = StructuralGrammarBuilder::new(encoding, &resolver);
    let alternatives = tools
        .iter()
        .map(|tool| {
            let arguments = builder.object_rule(&tool.parameters)?;
            Ok(format!(
                "{} {} {arguments}",
                resolver.resolve(encoding.name_prefix)?,
                resolver.resolve(&tool.name)?
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut grammar = format!("structural_call: {}\n", alternatives.join(" | "));
    let any_string = builder.schema_rule(&serde_json::json!({"type": "string"}))?;
    grammar.push_str(&builder.rules);
    grammar.push_str(&format!(r#"structural_value: {any_string} | STRUCTURAL_NUMBER | "true" | "false" | "null" | structural_any_object | structural_any_array
structural_any_object: "{{" (structural_pair ("," structural_pair)*)? "}}"
structural_pair: /[^{{}}\[\],:\s<>][^{{}}\[\],:<>]*/ ":" structural_value
structural_any_array: "[" (structural_value ("," structural_value)*)? "]"
"#));
    grammar.push_str("STRUCTURAL_INTEGER: /-?(0|[1-9][0-9]*)/\n");
    grammar.push_str("STRUCTURAL_NUMBER: /-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?/\n");
    grammar.push_str("STRUCTURAL_STRING_CHARACTER: /[^<]/\n");
    Ok(grammar)
}

struct StructuralLiteralResolver<'a> {
    structural_tokens: &'a [&'a str],
    resolved_structural_token_ids: &'a [u32],
}

impl StructuralLiteralResolver<'_> {
    fn resolve(&self, text: &str) -> Result<String, String> {
        structural_literal(
            text,
            self.structural_tokens,
            self.resolved_structural_token_ids,
        )
    }
}

struct StructuralGrammarBuilder<'a> {
    encoding: StructuralObjectEncoding,
    literal: &'a StructuralLiteralResolver<'a>,
    next_rule: usize,
    rules: String,
}

impl<'a> StructuralGrammarBuilder<'a> {
    fn new(encoding: StructuralObjectEncoding, literal: &'a StructuralLiteralResolver<'a>) -> Self {
        Self {
            encoding,
            literal,
            next_rule: 0,
            rules: String::new(),
        }
    }

    fn rule_name(&mut self, stem: &str) -> String {
        let name = format!("{stem}_{}", self.next_rule);
        self.next_rule += 1;
        name
    }

    fn schema_rule(&mut self, schema: &Value) -> Result<String, String> {
        if let Some(values) = schema.get("enum").and_then(Value::as_array) {
            return values
                .iter()
                .map(|value| self.value_literal(value))
                .collect::<Result<Vec<_>, _>>()
                .map(|values| format!("({})", values.join(" | ")));
        }
        match schema.get("type").and_then(Value::as_str) {
            Some("object") => self.object_rule(schema),
            Some("array") => self.array_rule(schema),
            Some("string") => {
                let rule = self.rule_name("structural_string");
                let text_rule = self.rule_name("structural_string_text");
                self.rules.push_str(&format!(
                    "{rule}: {} {text_rule} {}\n",
                    self.literal.resolve(self.encoding.string_delimiter)?,
                    self.literal.resolve(self.encoding.string_delimiter)?
                ));
                self.rules
                    .push_str(&format!("{text_rule}: STRUCTURAL_STRING_CHARACTER*\n"));
                Ok(rule)
            }
            Some("integer") => Ok("STRUCTURAL_INTEGER".into()),
            Some("number") => Ok("STRUCTURAL_NUMBER".into()),
            Some("boolean") => Ok("(\"true\" | \"false\")".into()),
            Some("null") => Ok("\"null\"".into()),
            _ => Ok("structural_value".into()),
        }
    }

    fn object_rule(&mut self, schema: &Value) -> Result<String, String> {
        if !crate::runtime::chat::tool_schema::has_simple_properties(schema) {
            return Ok("structural_any_object".into());
        }
        let object_rule = self.rule_name("structural_object");
        let first_rule = self.rule_name("structural_first");
        let properties = schema
            .get("properties")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let required = schema
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect::<std::collections::BTreeSet<_>>();
        let fields = properties.into_iter().collect::<Vec<_>>();

        if fields.is_empty() {
            self.rules
                .push_str(&format!("{object_rule}: \"{{\" \"}}\"\n"));
            return Ok(object_rule);
        }

        let field_rules = fields
            .iter()
            .map(|(name, schema)| {
                let value = self.schema_rule(schema)?;
                Ok(format!("{} \":\" {value}", self.literal.resolve(name)?))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let suffix_rules = (0..fields.len())
            .map(|_| self.rule_name("structural_suffix"))
            .collect::<Vec<_>>();

        let first = self.field_sequence(&fields, &field_rules, &suffix_rules, &required, 0, false);
        self.rules.push_str(&format!("{first_rule}: {first}\n"));
        for index in 0..fields.len() {
            let suffix =
                self.field_sequence(&fields, &field_rules, &suffix_rules, &required, index, true);
            self.rules
                .push_str(&format!("{}: {suffix}\n", suffix_rules[index]));
        }
        self.rules
            .push_str(&format!("{object_rule}: \"{{\" {first_rule} \"}}\"\n"));
        Ok(object_rule)
    }

    fn field_sequence(
        &self,
        fields: &[(String, Value)],
        field_rules: &[String],
        suffix_rules: &[String],
        required: &std::collections::BTreeSet<&str>,
        index: usize,
        comma: bool,
    ) -> String {
        if index >= fields.len() {
            return literal("");
        }
        let prefix = if comma { "\",\"" } else { "" };
        let tail = suffix_rules
            .get(index + 1)
            .map(String::as_str)
            .unwrap_or("");
        let selected = format!("{prefix} {} {tail}", field_rules[index]);
        if required.contains(fields[index].0.as_str()) {
            selected
        } else {
            let skipped = self.field_sequence(
                fields,
                field_rules,
                suffix_rules,
                required,
                index + 1,
                comma,
            );
            format!("{selected} | {skipped}")
        }
    }

    fn array_rule(&mut self, schema: &Value) -> Result<String, String> {
        let rule = self.rule_name("structural_array");
        let item = self.schema_rule(schema.get("items").unwrap_or(&Value::Bool(true)))?;
        let minimum = schema.get("minItems").and_then(Value::as_u64).unwrap_or(0) as usize;
        let maximum = schema
            .get("maxItems")
            .and_then(Value::as_u64)
            .map(|value| value as usize);
        if minimum > 4096 || maximum.is_some_and(|max| minimum > max || max > 4096) {
            return Ok("structural_any_array".into());
        }
        let items = repeated_rule(&item, "\",\"", minimum, maximum);
        self.rules
            .push_str(&format!("{rule}: \"[\" {items} \"]\"\n"));
        Ok(rule)
    }

    fn value_literal(&self, value: &Value) -> Result<String, String> {
        match value {
            Value::String(value) => Ok(format!(
                "{} {} {}",
                self.literal.resolve(self.encoding.string_delimiter)?,
                self.literal.resolve(value)?,
                self.literal.resolve(self.encoding.string_delimiter)?
            )),
            Value::Array(values) => values
                .iter()
                .map(|value| self.value_literal(value))
                .collect::<Result<Vec<_>, _>>()
                .map(|values| format!("\"[\" {} \"]\"", values.join(" \",\" "))),
            Value::Object(values) => values
                .iter()
                .map(|(key, value)| {
                    Ok(format!(
                        "{} \":\" {}",
                        self.literal.resolve(key)?,
                        self.value_literal(value)?
                    ))
                })
                .collect::<Result<Vec<_>, String>>()
                .map(|values| format!("\"{{\" {} \"}}\"", values.join(" \",\" "))),
            _ => Ok(literal(&value.to_string())),
        }
    }
}

/// The single reusable implementation for all bounded declarative specs.
#[derive(Debug)]
pub(crate) struct DeclarativeDialect;

pub(crate) static DECLARATIVE_DIALECT: DeclarativeDialect = DeclarativeDialect;

impl DeclarativeDialect {
    fn spec(parameters: DialectParameters) -> Result<DeclarativeDialectSpec, String> {
        let spec = match parameters {
            DialectParameters::Declarative(spec) => *spec,
            DialectParameters::BoundDeclarative(spec, framing) => DeclarativeDialectSpec {
                reasoning_channel: framing.channel,
                ..*spec
            },
            DialectParameters::Custom(_) => {
                return Err("declarative dialect received custom parameters".into());
            }
        };
        spec.validate()?;
        Ok(spec)
    }
}

impl FormatDialect for DeclarativeDialect {
    fn tool_name_constraint(
        &self,
        parameters: DialectParameters,
    ) -> Result<ToolNameConstraint, String> {
        Ok(match Self::spec(parameters)?.payload_shape {
            DeclarativePayloadShape::NamedJsonArguments(encoding) => encoding.name_constraint,
            _ => ToolNameConstraint::Any,
        })
    }

    fn generation_prompt_behavior(
        &self,
        parameters: DialectParameters,
    ) -> Result<GenerationPromptBehavior, String> {
        Ok(Self::spec(parameters)?.generation_prompt_behavior)
    }

    fn reasoning_template_kwarg(
        &self,
        parameters: DialectParameters,
    ) -> Result<&'static str, String> {
        Ok(Self::spec(parameters)?.reasoning_template_kwarg)
    }

    fn supports_reasoning_parsing(&self, parameters: DialectParameters) -> bool {
        Self::spec(parameters)
            .ok()
            .is_some_and(|spec| spec.reasoning_channel.is_some())
    }

    fn supports_tool_reasoning(&self, parameters: DialectParameters) -> Result<bool, String> {
        Ok(Self::spec(parameters)?.supports_tool_reasoning)
    }

    fn constraint_configuration(
        &self,
        parameters: DialectParameters,
        tools: &[Value],
        tool_choice: ToolChoice,
        parallel_tool_calls: ParallelToolCallPolicy,
        resolved_structural_token_ids: &[u32],
    ) -> Result<ConstraintConfiguration, String> {
        let grammar = Self::spec(parameters)?.lark_grammar(
            tools,
            tool_choice,
            parallel_tool_calls,
            resolved_structural_token_ids,
            match parameters {
                DialectParameters::BoundDeclarative(_, framing) => Some(framing),
                _ => None,
            },
        )?;
        Ok(ConstraintConfiguration {
            grammar: TopLevelGrammar::from_lark(grammar),
        })
    }

    fn auto_activation_trigger(
        &self,
        parameters: DialectParameters,
    ) -> Result<Option<&'static str>, String> {
        Ok(Self::spec(parameters)?.auto_activation_trigger)
    }

    fn required_structural_tokens(
        &self,
        parameters: DialectParameters,
    ) -> Result<&'static [&'static str], String> {
        Ok(Self::spec(parameters)?.required_structural_tokens)
    }

    fn stop_sequences(
        &self,
        parameters: DialectParameters,
    ) -> Result<&'static [&'static str], String> {
        Ok(Self::spec(parameters)?.stop_sequences)
    }

    fn incremental_parser_state(
        &self,
        parameters: DialectParameters,
    ) -> Result<Box<dyn ProtocolParser<Error = String>>, String> {
        self.incremental_parser_state_for_request(parameters, &[], true)
    }

    fn incremental_parser_state_for_request(
        &self,
        parameters: DialectParameters,
        tools: &[Value],
        tool_surface: bool,
    ) -> Result<Box<dyn ProtocolParser<Error = String>>, String> {
        Ok(Box::new(DeclarativeParser::new_with_tools(
            Self::spec(parameters)?,
            tools,
            tool_surface,
            matches!(parameters, DialectParameters::BoundDeclarative(..)),
        )?))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChannelKind {
    Reasoning,
    Text,
}

#[derive(Debug, Clone)]
enum DeclarativeParserState {
    GeneratedReasoning(DelimitedChannel),
    PrefilledChannelOrTool {
        kind: ChannelKind,
        suffix: &'static str,
    },
    Outside,
    Channel {
        kind: ChannelKind,
        suffix: &'static str,
    },
    ToolStart,
    JsonEnvelopeStart,
    JsonPayload(IncrementalJsonCall),
    NamedJsonName,
    NamedJsonPayload {
        json: JsonFragmentBuffer,
        emitted: usize,
    },
    TaggedFunctionPrefix,
    TaggedFunctionName,
    TaggedParameterOrEnd {
        tool: String,
        arguments: serde_json::Map<String, Value>,
    },
    TaggedParameterName {
        tool: String,
        arguments: serde_json::Map<String, Value>,
    },
    TaggedParameterValue {
        tool: String,
        parameter: String,
        arguments: serde_json::Map<String, Value>,
        header_consumed: bool,
        declared_type: Option<String>,
    },
    StructuralName {
        prefix_consumed: bool,
    },
    StructuralPayload {
        normalizer: StructuralObjectNormalizer,
    },
    AfterPayload,
    AfterEnvelope,
    ListItemOrEnd {
        allow_end: bool,
    },
    ToolSuffix,
}

#[derive(Debug, Clone)]
struct DeclarativeParser {
    spec: DeclarativeDialectSpec,
    tagged_tools: BTreeMap<String, TaggedToolSchema>,
    tool_surface: bool,
    bound_reasoning: bool,
    state: DeclarativeParserState,
    pending: String,
}

impl DeclarativeParser {
    fn new_with_tools(
        spec: DeclarativeDialectSpec,
        tools: &[Value],
        tool_surface: bool,
        bound_reasoning: bool,
    ) -> Result<Self, String> {
        let tagged_tools = if tool_surface
            && matches!(
                spec.payload_shape,
                DeclarativePayloadShape::TaggedParameters(_)
            ) {
            tagged_tool_catalog(tools)?
        } else {
            BTreeMap::new()
        };
        Ok(Self {
            spec,
            tagged_tools,
            tool_surface,
            bound_reasoning,
            state: match spec.reasoning_channel {
                Some(channel) if channel.prefix_in_prompt => {
                    if tool_surface {
                        DeclarativeParserState::PrefilledChannelOrTool {
                            kind: ChannelKind::Reasoning,
                            suffix: channel.suffix,
                        }
                    } else {
                        DeclarativeParserState::Channel {
                            kind: ChannelKind::Reasoning,
                            suffix: channel.suffix,
                        }
                    }
                }
                Some(channel) if bound_reasoning => {
                    DeclarativeParserState::GeneratedReasoning(channel)
                }
                _ => DeclarativeParserState::Outside,
            },
            pending: String::new(),
        })
    }

    fn tool_start_delimiter(&self) -> &'static str {
        if !self.spec.output.prefix.is_empty() {
            self.spec.output.prefix
        } else if !self.spec.call.prefix.is_empty() {
            self.spec.call.prefix
        } else if let Some(prefix) = self
            .spec
            .json_function
            .map(|function| function.envelope.prefix)
            .filter(|prefix| !prefix.is_empty())
        {
            prefix
        } else {
            "{"
        }
    }

    fn tool_start_delimiter_is_json(&self) -> bool {
        self.spec.output.prefix.is_empty()
            && self.spec.call.prefix.is_empty()
            && self
                .spec
                .json_function
                .is_some_and(|function| function.envelope.prefix.is_empty())
    }

    fn outside_delimiters(&self) -> Vec<&'static str> {
        let mut delimiters = Vec::new();
        if let Some(channel) = self
            .spec
            .reasoning_channel
            .filter(|channel| !self.bound_reasoning && !channel.prefix_in_prompt)
        {
            delimiters.push(channel.prefix);
        }
        if let Some(channel) = self.spec.text_channel {
            delimiters.push(channel.prefix);
        }
        if self.tool_surface {
            delimiters.push(self.tool_start_delimiter());
        }
        delimiters
    }

    fn start_payload_state(&self) -> DeclarativeParserState {
        match self.spec.payload_shape {
            DeclarativePayloadShape::JsonObject | DeclarativePayloadShape::JsonList => {
                DeclarativeParserState::JsonPayload(IncrementalJsonCall::default())
            }
            DeclarativePayloadShape::NamedJsonArguments(_) => DeclarativeParserState::NamedJsonName,
            DeclarativePayloadShape::TaggedParameters(_) => {
                DeclarativeParserState::TaggedFunctionPrefix
            }
            DeclarativePayloadShape::StructuralObject(_) => {
                DeclarativeParserState::StructuralName {
                    prefix_consumed: false,
                }
            }
        }
    }

    fn start_call_payload_state(&self) -> DeclarativeParserState {
        match self.spec.payload_shape {
            DeclarativePayloadShape::JsonObject | DeclarativePayloadShape::JsonList => {
                if self
                    .spec
                    .json_function
                    .expect("JSON payload has a function envelope")
                    .envelope
                    .prefix
                    .is_empty()
                {
                    self.start_payload_state()
                } else {
                    DeclarativeParserState::JsonEnvelopeStart
                }
            }
            DeclarativePayloadShape::NamedJsonArguments(_)
            | DeclarativePayloadShape::TaggedParameters(_) => self.start_payload_state(),
            DeclarativePayloadShape::StructuralObject(_) => self.start_payload_state(),
        }
    }

    fn consume_exact(&mut self, expected: &str) -> Result<bool, String> {
        if expected.is_empty() {
            return Ok(true);
        }
        let common = self
            .pending
            .bytes()
            .zip(expected.bytes())
            .take_while(|(actual, expected)| actual == expected)
            .count();
        if common < self.pending.len().min(expected.len()) {
            return Err(format!("expected exact declarative delimiter {expected:?}"));
        }
        if self.pending.len() < expected.len() {
            return Ok(false);
        }
        self.pending.drain(..expected.len());
        Ok(true)
    }

    fn earliest_delimiter(&self, delimiters: &[&str]) -> Option<(usize, usize)> {
        delimiters
            .iter()
            .enumerate()
            .filter_map(|(index, delimiter)| {
                self.pending
                    .find(delimiter)
                    .map(|position| (position, index))
            })
            .min_by_key(|(position, index)| (*position, *index))
    }

    fn emit_before_partial_delimiter(
        &mut self,
        delimiters: &[&str],
        kind: ChannelKind,
        sink: &mut SemanticEventSink,
    ) {
        let retained = delimiters
            .iter()
            .map(|delimiter| {
                (1..=delimiter.len().min(self.pending.len()))
                    .rev()
                    .find(|&length| {
                        let start = self.pending.len() - length;
                        self.pending.is_char_boundary(start)
                            && delimiter.starts_with(&self.pending[start..])
                    })
                    .unwrap_or_default()
            })
            .max()
            .unwrap_or_default();
        let visible_len = self.pending.len() - retained;
        let visible = self.pending[..visible_len].to_owned();
        self.pending.drain(..visible_len);
        match kind {
            ChannelKind::Reasoning => sink.reasoning(visible),
            ChannelKind::Text => sink.text(visible),
        }
    }

    fn process(&mut self, sink: &mut SemanticEventSink, final_input: bool) -> Result<(), String> {
        loop {
            let tool_start_delimiter = self.tool_start_delimiter();
            match &mut self.state {
                DeclarativeParserState::GeneratedReasoning(channel) => {
                    let (_, marker, after) = delimiter_parts(channel.prefix);
                    if let Some(rest) = self.pending.strip_prefix(marker) {
                        let Some(trailing) = framing_newlines(rest, after, final_input) else {
                            return Ok(());
                        };
                        self.pending.drain(..marker.len() + trailing);
                        self.state = DeclarativeParserState::Channel {
                            kind: ChannelKind::Reasoning,
                            suffix: channel.suffix,
                        };
                    } else if !final_input && marker.starts_with(&self.pending) {
                        return Ok(());
                    } else {
                        self.state = DeclarativeParserState::Outside;
                    }
                }
                DeclarativeParserState::PrefilledChannelOrTool { kind, suffix } => {
                    if self.pending.is_empty() {
                        return Ok(());
                    }
                    if self.pending.starts_with(tool_start_delimiter) {
                        self.state = DeclarativeParserState::Outside;
                        continue;
                    }
                    if tool_start_delimiter.starts_with(&self.pending) {
                        return Ok(());
                    }
                    self.state = DeclarativeParserState::Channel {
                        kind: *kind,
                        suffix,
                    };
                }
                DeclarativeParserState::Outside => {
                    let delimiters = self.outside_delimiters();
                    let Some((position, index)) = self.earliest_delimiter(&delimiters) else {
                        self.emit_before_partial_delimiter(&delimiters, ChannelKind::Text, sink);
                        return Ok(());
                    };
                    sink.text(self.pending[..position].to_owned());
                    self.pending.drain(..position);
                    let generated_reasoning_channel = self
                        .spec
                        .reasoning_channel
                        .filter(|channel| !self.bound_reasoning && !channel.prefix_in_prompt);
                    let reasoning_index = generated_reasoning_channel.map(|_| 0);
                    let text_index = self
                        .spec
                        .text_channel
                        .map(|_| usize::from(generated_reasoning_channel.is_some()));
                    if reasoning_index == Some(index) {
                        self.pending.drain(..delimiters[index].len());
                        self.state = DeclarativeParserState::Channel {
                            kind: ChannelKind::Reasoning,
                            suffix: self
                                .spec
                                .reasoning_channel
                                .expect("reasoning channel")
                                .suffix,
                        };
                    } else if text_index == Some(index) {
                        self.pending.drain(..delimiters[index].len());
                        self.state = DeclarativeParserState::Channel {
                            kind: ChannelKind::Text,
                            suffix: self.spec.text_channel.expect("text channel").suffix,
                        };
                    } else {
                        let delimiter_is_json = self.tool_start_delimiter_is_json();
                        if !delimiter_is_json {
                            self.pending.drain(..delimiters[index].len());
                        }
                        self.state = if !self.spec.output.prefix.is_empty() {
                            DeclarativeParserState::ToolStart
                        } else if !self.spec.call.prefix.is_empty() {
                            self.start_call_payload_state()
                        } else if delimiter_is_json {
                            self.start_payload_state()
                        } else {
                            // The exact JSON wrapper prefix was the delimiter.
                            self.start_payload_state()
                        };
                    }
                }
                DeclarativeParserState::Channel { kind, suffix } => {
                    let channel_kind = *kind;
                    let channel_suffix = *suffix;
                    let (before, marker, after) =
                        if self.bound_reasoning && channel_kind == ChannelKind::Reasoning {
                            delimiter_parts(channel_suffix)
                        } else {
                            ("", channel_suffix, "")
                        };
                    let Some(position) = self.pending.find(marker) else {
                        self.emit_before_partial_delimiter(
                            &[channel_suffix, marker],
                            channel_kind,
                            sink,
                        );
                        return Ok(());
                    };
                    let end = position + marker.len();
                    let visible = self.pending[..position]
                        .strip_suffix(before)
                        .unwrap_or(&self.pending[..position])
                        .to_owned();
                    let trailing = framing_newlines(&self.pending[end..], after, final_input);
                    self.pending.drain(
                        ..if let Some(trailing) = trailing {
                            end + trailing
                        } else {
                            visible.len()
                        },
                    );
                    match channel_kind {
                        ChannelKind::Reasoning => sink.reasoning(visible),
                        ChannelKind::Text => sink.text(visible),
                    }
                    if trailing.is_none() {
                        return Ok(());
                    }
                    self.state = DeclarativeParserState::Outside;
                }
                DeclarativeParserState::ToolStart => {
                    if self.spec.payload_shape == DeclarativePayloadShape::JsonObject
                        && !self.spec.output.suffix.is_empty()
                    {
                        if self.pending.starts_with(self.spec.output.suffix) {
                            self.pending.drain(..self.spec.output.suffix.len());
                            self.state = DeclarativeParserState::Outside;
                            continue;
                        }
                        if self.spec.output.suffix.starts_with(&self.pending) {
                            return Ok(());
                        }
                    }
                    let expected = match self.spec.payload_shape {
                        DeclarativePayloadShape::JsonObject
                        | DeclarativePayloadShape::NamedJsonArguments(_)
                        | DeclarativePayloadShape::TaggedParameters(_)
                        | DeclarativePayloadShape::StructuralObject(_) => {
                            self.spec.call.prefix.to_owned()
                        }
                        DeclarativePayloadShape::JsonList => {
                            format!("{}[", self.spec.call.prefix)
                        }
                    };
                    if !self.consume_exact(&expected)? {
                        return Ok(());
                    }
                    if self.spec.payload_shape == DeclarativePayloadShape::JsonList {
                        self.state = DeclarativeParserState::ListItemOrEnd { allow_end: true };
                    } else {
                        self.state = self.start_call_payload_state();
                    }
                }
                DeclarativeParserState::JsonEnvelopeStart => {
                    let expected = self
                        .spec
                        .json_function
                        .expect("JSON envelope state requires JSON payload")
                        .envelope
                        .prefix;
                    if !self.consume_exact(expected)? {
                        return Ok(());
                    }
                    self.state = self.start_payload_state();
                }
                DeclarativeParserState::ListItemOrEnd { allow_end } => {
                    if self.pending.is_empty() {
                        return Ok(());
                    }
                    if self.pending.starts_with(']') {
                        if !*allow_end {
                            return Err(
                                "declarative JSON list cannot end after a call separator".into()
                            );
                        }
                        self.pending.drain(..1);
                        self.state = DeclarativeParserState::ToolSuffix;
                    } else {
                        self.state = self.start_call_payload_state();
                    }
                }
                DeclarativeParserState::JsonPayload(json) => {
                    if self.pending.is_empty() {
                        return Ok(());
                    }
                    let function = self
                        .spec
                        .json_function
                        .expect("JSON payload parser has a function envelope");
                    let (consumed, complete) = json.push(&self.pending, function, sink)?;
                    self.pending.drain(..consumed);
                    if !complete {
                        return Ok(());
                    }
                    self.state = DeclarativeParserState::AfterPayload;
                }
                DeclarativeParserState::NamedJsonName => {
                    let DeclarativePayloadShape::NamedJsonArguments(encoding) =
                        self.spec.payload_shape
                    else {
                        unreachable!("named JSON state requires named JSON encoding");
                    };
                    let Some(position) = self.pending.find(encoding.name_suffix) else {
                        return Ok(());
                    };
                    let raw_name = self.pending[..position].to_owned();
                    let (id, name) = if let Some(call_id) = encoding.call_id {
                        let header = raw_name.strip_prefix(call_id.prefix).ok_or_else(|| {
                            format!(
                                "declarative named call ID must begin with {:?}",
                                call_id.prefix
                            )
                        })?;
                        let (name, index) =
                            header.rsplit_once(call_id.index_separator).ok_or_else(|| {
                                format!(
                                    "declarative named call ID must contain {:?}",
                                    call_id.index_separator
                                )
                            })?;
                        if index.is_empty() || !index.bytes().all(|byte| byte.is_ascii_digit()) {
                            return Err(
                                "declarative named call index must be a nonnegative decimal integer"
                                    .into(),
                            );
                        }
                        (raw_name.clone(), name.to_owned())
                    } else {
                        (format!("call_{}", sink.next_tool_index()), raw_name.clone())
                    };
                    if name.is_empty() {
                        return Err("declarative named JSON tool name must be non-empty".into());
                    }
                    encoding.name_constraint.validate(&name)?;
                    self.pending.drain(..position + encoding.name_suffix.len());
                    sink.start_tool_call(id, name);
                    self.state = DeclarativeParserState::NamedJsonPayload {
                        json: JsonFragmentBuffer::default(),
                        emitted: 0,
                    };
                }
                DeclarativeParserState::NamedJsonPayload { json, emitted } => {
                    if self.pending.is_empty() {
                        return Ok(());
                    }
                    let (consumed, complete) = json
                        .push(&self.pending)
                        .map_err(|error| format!("invalid declarative JSON fragment: {error:?}"))?;
                    self.pending.drain(..consumed);
                    let fragment = json.fragment();
                    if fragment.len() > *emitted {
                        sink.tool_arguments(&fragment[*emitted..]);
                        *emitted = fragment.len();
                    }
                    if !complete {
                        return Ok(());
                    }
                    let arguments: Value =
                        serde_json::from_str(fragment.trim()).map_err(|error| {
                            format!("invalid declarative tool arguments JSON: {error}")
                        })?;
                    if !arguments.is_object() {
                        return Err(
                            "declarative named JSON tool arguments must be an object".into()
                        );
                    }
                    self.state = DeclarativeParserState::AfterPayload;
                }
                DeclarativeParserState::TaggedFunctionPrefix => {
                    let DeclarativePayloadShape::TaggedParameters(encoding) =
                        self.spec.payload_shape
                    else {
                        unreachable!("tagged-function state requires tagged parameters")
                    };
                    discard_tagged_whitespace(&mut self.pending);
                    if !self.consume_exact(encoding.function_prefix)? {
                        return Ok(());
                    }
                    self.state = DeclarativeParserState::TaggedFunctionName;
                }
                DeclarativeParserState::TaggedFunctionName => {
                    let DeclarativePayloadShape::TaggedParameters(encoding) =
                        self.spec.payload_shape
                    else {
                        unreachable!("tagged-function state requires tagged parameters")
                    };
                    let Some(position) = self.pending.find(encoding.function_name_suffix) else {
                        return Ok(());
                    };
                    let name = self.pending[..position].to_owned();
                    if !self.tagged_tools.contains_key(&name) {
                        return Err(format!("unknown tagged tool function {name:?}"));
                    }
                    self.pending
                        .drain(..position + encoding.function_name_suffix.len());
                    let id = format!("call_{}", sink.next_tool_index());
                    sink.start_tool_call(id, name.clone());
                    self.state = DeclarativeParserState::TaggedParameterOrEnd {
                        tool: name,
                        arguments: serde_json::Map::new(),
                    };
                }
                DeclarativeParserState::TaggedParameterOrEnd { tool, arguments } => {
                    let DeclarativePayloadShape::TaggedParameters(encoding) =
                        self.spec.payload_shape
                    else {
                        unreachable!("tagged-parameter state requires tagged parameters")
                    };
                    discard_tagged_whitespace(&mut self.pending);
                    if self.pending.starts_with(encoding.function_suffix) {
                        let schema = self
                            .tagged_tools
                            .get(tool)
                            .expect("selected tagged tool has a schema");
                        if let Some(missing) = schema
                            .required
                            .iter()
                            .find(|name| !arguments.contains_key(*name))
                        {
                            return Err(format!(
                                "tagged tool {tool:?} is missing required parameter {missing:?}"
                            ));
                        }
                        self.pending.drain(..encoding.function_suffix.len());
                        let arguments =
                            serde_json::to_string(&Value::Object(std::mem::take(arguments)))
                                .expect("tagged arguments serialize as JSON");
                        sink.tool_arguments(&arguments);
                        self.state = DeclarativeParserState::AfterPayload;
                    } else if self.pending.starts_with(encoding.parameter_prefix) {
                        self.pending.drain(..encoding.parameter_prefix.len());
                        self.state = DeclarativeParserState::TaggedParameterName {
                            tool: std::mem::take(tool),
                            arguments: std::mem::take(arguments),
                        };
                    } else if encoding.function_suffix.starts_with(&self.pending)
                        || encoding.parameter_prefix.starts_with(&self.pending)
                    {
                        return Ok(());
                    } else {
                        return Err(format!(
                            "expected tagged parameter or function closing delimiter for {tool:?}"
                        ));
                    }
                }
                DeclarativeParserState::TaggedParameterName { tool, arguments } => {
                    let DeclarativePayloadShape::TaggedParameters(encoding) =
                        self.spec.payload_shape
                    else {
                        unreachable!("tagged-parameter state requires tagged parameters")
                    };
                    let Some(position) = self.pending.find(encoding.parameter_name_suffix) else {
                        return Ok(());
                    };
                    let parameter = self.pending[..position].to_owned();
                    validate_tagged_parameter_name(&parameter)?;
                    if arguments.contains_key(&parameter) {
                        return Err(format!(
                            "tagged tool {tool:?} repeats parameter {parameter:?}"
                        ));
                    }
                    self.pending
                        .drain(..position + encoding.parameter_name_suffix.len());
                    self.state = DeclarativeParserState::TaggedParameterValue {
                        tool: std::mem::take(tool),
                        parameter,
                        arguments: std::mem::take(arguments),
                        header_consumed: false,
                        declared_type: None,
                    };
                }
                DeclarativeParserState::TaggedParameterValue {
                    tool,
                    parameter,
                    arguments,
                    header_consumed,
                    declared_type,
                } => {
                    let DeclarativePayloadShape::TaggedParameters(encoding) =
                        self.spec.payload_shape
                    else {
                        unreachable!("tagged-parameter state requires tagged parameters")
                    };
                    if !*header_consumed {
                        // Retain the complete header until it is available, so a
                        // split inside either tag cannot consume it twice.
                        let mut header = self.pending.as_str();
                        if let Some(tag) = encoding.parameter_type {
                            header = header.trim_start_matches([' ', '\t', '\r', '\n']);
                            let Some(tail) = header.strip_prefix(tag.prefix) else {
                                if tag.prefix.starts_with(header) {
                                    return Ok(());
                                }
                                return Err("expected tagged parameter type".into());
                            };
                            let Some(end) = tail.find(tag.suffix) else {
                                return Ok(());
                            };
                            *declared_type = Some(tail[..end].to_owned());
                            header = &tail[end + tag.suffix.len()..];
                        }
                        if !encoding.parameter_value_prefix.is_empty() {
                            header = header.trim_start_matches([' ', '\t', '\r', '\n']);
                            let Some(tail) = header.strip_prefix(encoding.parameter_value_prefix)
                            else {
                                if encoding.parameter_value_prefix.starts_with(header) {
                                    return Ok(());
                                }
                                return Err("expected tagged parameter value".into());
                            };
                            header = tail;
                        }
                        let consumed = self.pending.len() - header.len();
                        self.pending.drain(..consumed);
                        *header_consumed = true;
                    }
                    let Some(position) = self.pending.find(encoding.parameter_suffix) else {
                        return Ok(());
                    };
                    let raw = if encoding.strip_value_framing {
                        tagged_value_text(&self.pending[..position])
                    } else {
                        &self.pending[..position]
                    };
                    let schema = &self
                        .tagged_tools
                        .get(tool)
                        .expect("selected tagged tool has a schema")
                        .parameters
                        .get(parameter)
                        .unwrap_or(&Value::Bool(true));
                    let kind = match declared_type.as_deref() {
                        Some("string") => TaggedValueKind::RawString,
                        Some(_) if tagged_schema_has_union(schema) => TaggedValueKind::Json,
                        _ => tagged_value_kind(schema)?,
                    };
                    let value = match kind {
                        TaggedValueKind::RawString => Value::String(raw.to_owned()),
                        TaggedValueKind::RawStringOrJson => {
                            serde_json::from_str(raw).ok()
                                .filter(|value| tagged_value_matches_schema(value, schema))
                                .unwrap_or_else(|| Value::String(raw.to_owned()))
                        }
                        TaggedValueKind::Json => serde_json::from_str(raw).map_err(|error| {
                            format!(
                                "tagged tool {tool:?} parameter {parameter:?} contains invalid JSON: {error}"
                            )
                        })?,
                    };
                    if let Some(declared) = declared_type {
                        let expected = tagged_type_name(schema, Some(&value));
                        if *declared != expected {
                            return Err(format!("tagged parameter {parameter:?} declares type {declared:?}; expected {expected:?}"));
                        }
                    }
                    if !tagged_value_matches_schema(&value, schema) {
                        return Err(format!(
                            "tagged tool {tool:?} parameter {parameter:?} has the wrong type or value"
                        ));
                    }
                    arguments.insert(parameter.clone(), value);
                    self.pending
                        .drain(..position + encoding.parameter_suffix.len());
                    self.state = DeclarativeParserState::TaggedParameterOrEnd {
                        tool: std::mem::take(tool),
                        arguments: std::mem::take(arguments),
                    };
                }
                DeclarativeParserState::StructuralName { prefix_consumed } => {
                    let DeclarativePayloadShape::StructuralObject(encoding) =
                        self.spec.payload_shape
                    else {
                        unreachable!("structural-name state requires structural-object encoding");
                    };
                    if !*prefix_consumed {
                        let expected = encoding.name_prefix;
                        let common = self
                            .pending
                            .bytes()
                            .zip(expected.bytes())
                            .take_while(|(actual, expected)| actual == expected)
                            .count();
                        if common < self.pending.len().min(expected.len()) {
                            return Err(format!(
                                "expected exact declarative delimiter {expected:?}"
                            ));
                        }
                        if self.pending.len() < expected.len() {
                            return Ok(());
                        }
                        self.pending.drain(..expected.len());
                        *prefix_consumed = true;
                    }
                    let Some(position) = self.pending.find('{') else {
                        return Ok(());
                    };
                    let name = self.pending[..position].to_owned();
                    if name.is_empty() {
                        return Err("declarative structural tool name must be non-empty".into());
                    }
                    self.pending.drain(..position);
                    let id = format!("call_{}", sink.next_tool_index());
                    sink.start_tool_call(id, name);
                    self.state = DeclarativeParserState::StructuralPayload {
                        normalizer: StructuralObjectNormalizer::new(encoding.string_delimiter),
                    };
                }
                DeclarativeParserState::StructuralPayload { normalizer } => {
                    let (consumed, complete) = normalizer.push(&self.pending)?;
                    self.pending.drain(..consumed);
                    sink.tool_arguments(&normalizer.take_delta());
                    if !complete {
                        return Ok(());
                    }
                    self.state = DeclarativeParserState::AfterPayload;
                }
                DeclarativeParserState::AfterPayload => match self.spec.payload_shape {
                    DeclarativePayloadShape::JsonObject => {
                        let function_suffix = self
                            .spec
                            .json_function
                            .expect("JSON object has a function envelope")
                            .envelope
                            .suffix;
                        let expected = format!("{function_suffix}{}", self.spec.call.suffix);
                        if !self.consume_exact(&expected)? {
                            return Ok(());
                        }
                        sink.end_tool_call()?;
                        self.state = if self.spec.output.prefix.is_empty()
                            && self.spec.call_separator.is_empty()
                        {
                            DeclarativeParserState::Outside
                        } else {
                            DeclarativeParserState::AfterEnvelope
                        };
                    }
                    DeclarativePayloadShape::NamedJsonArguments(encoding) => {
                        let expected =
                            format!("{}{}", encoding.arguments_suffix, self.spec.call.suffix);
                        if !self.consume_exact(&expected)? {
                            return Ok(());
                        }
                        sink.end_tool_call()?;
                        self.state = if self.spec.output.prefix.is_empty()
                            && self.spec.call_separator.is_empty()
                        {
                            DeclarativeParserState::Outside
                        } else {
                            DeclarativeParserState::AfterEnvelope
                        };
                    }
                    DeclarativePayloadShape::StructuralObject(_) => {
                        if !self.consume_exact(self.spec.call.suffix)? {
                            return Ok(());
                        }
                        sink.end_tool_call()?;
                        self.state = if self.spec.output.prefix.is_empty()
                            && self.spec.call_separator.is_empty()
                        {
                            DeclarativeParserState::Outside
                        } else {
                            DeclarativeParserState::AfterEnvelope
                        };
                    }
                    DeclarativePayloadShape::TaggedParameters(_) => {
                        discard_tagged_whitespace(&mut self.pending);
                        if !self.consume_exact(self.spec.call.suffix)? {
                            return Ok(());
                        }
                        sink.end_tool_call()?;
                        self.state = DeclarativeParserState::AfterEnvelope;
                    }
                    DeclarativePayloadShape::JsonList => {
                        let function_suffix = self
                            .spec
                            .json_function
                            .expect("JSON list has a function envelope")
                            .envelope
                            .suffix;
                        if !self.consume_exact(function_suffix)? {
                            return Ok(());
                        }
                        if self.pending.is_empty() {
                            return Ok(());
                        }
                        if self.pending.starts_with(']') {
                            sink.end_tool_call()?;
                            self.pending.drain(..1);
                            self.state = DeclarativeParserState::ToolSuffix;
                        } else if self.consume_exact(self.spec.call_separator)? {
                            sink.end_tool_call()?;
                            self.state = DeclarativeParserState::ListItemOrEnd { allow_end: false };
                        } else {
                            return Ok(());
                        }
                    }
                },
                DeclarativeParserState::AfterEnvelope => {
                    if matches!(
                        self.spec.payload_shape,
                        DeclarativePayloadShape::TaggedParameters(_)
                    ) {
                        discard_tagged_whitespace(&mut self.pending);
                        if self.pending.is_empty() {
                            return Ok(());
                        }
                        if !self.spec.output.suffix.is_empty() {
                            if self.pending.starts_with(self.spec.output.suffix) {
                                self.pending.drain(..self.spec.output.suffix.len());
                                self.state = DeclarativeParserState::Outside;
                                continue;
                            }
                            if self.spec.output.suffix.starts_with(&self.pending) {
                                return Ok(());
                            }
                        }
                        if !self.consume_exact(self.spec.call.prefix)? {
                            return Ok(());
                        }
                        self.state = self.start_call_payload_state();
                        continue;
                    }
                    if !self.spec.output.suffix.is_empty()
                        && self.pending.starts_with(self.spec.output.suffix)
                    {
                        self.pending.drain(..self.spec.output.suffix.len());
                        self.state = DeclarativeParserState::Outside;
                    } else if (!self.spec.output.suffix.is_empty()
                        && self.spec.output.suffix.starts_with(&self.pending))
                        || self.spec.call_separator.starts_with(&self.pending)
                    {
                        return Ok(());
                    } else if self.pending.starts_with(self.spec.call_separator) {
                        self.pending.drain(..self.spec.call_separator.len());
                        self.state = DeclarativeParserState::ToolStart;
                    } else {
                        return Err("expected declarative call separator or output suffix".into());
                    }
                }
                DeclarativeParserState::ToolSuffix => {
                    let expected = format!("{}{}", self.spec.call.suffix, self.spec.output.suffix);
                    if !self.consume_exact(&expected)? {
                        return Ok(());
                    }
                    self.state = DeclarativeParserState::Outside;
                }
            }
        }
    }
}

/// Incrementally recognizes the semantic fields of one declarative JSON call.
///
/// Argument bytes remain in their original JSON spelling so they can be
/// forwarded as soon as the name and optional protocol call ID are known.
#[derive(Debug, Default, Clone)]
struct IncrementalJsonCall {
    phase: JsonCallPhase,
    fragment: String,
    fields: BTreeSet<String>,
    name: Option<String>,
    id: Option<String>,
    arguments: String,
    arguments_seen: bool,
    arguments_emitted: usize,
    started: bool,
    complete: bool,
}

#[derive(Debug, Default, Clone)]
enum JsonCallPhase {
    #[default]
    Start,
    KeyOrEnd {
        allow_end: bool,
    },
    Key {
        raw: String,
        escaped: bool,
    },
    Colon {
        key: String,
    },
    ValueStart {
        key: String,
    },
    Value {
        key: String,
        value: JsonValueAccumulator,
    },
    AfterValue,
}

#[derive(Debug, Clone)]
struct JsonValueAccumulator {
    raw: String,
    kind: JsonValueKind,
}

#[derive(Debug, Clone)]
enum JsonValueKind {
    Container {
        depth: usize,
        in_string: bool,
        escaped: bool,
    },
    String {
        escaped: bool,
    },
    Scalar,
}

enum JsonValuePush {
    Consumed { complete: bool },
    Boundary,
}

impl JsonValueAccumulator {
    fn new(character: char) -> Result<Self, String> {
        let kind = match character {
            '{' | '[' => JsonValueKind::Container {
                depth: 1,
                in_string: false,
                escaped: false,
            },
            '"' => JsonValueKind::String { escaped: false },
            ',' | '}' | ']' => {
                return Err("declarative JSON field is missing a value".into());
            }
            _ => JsonValueKind::Scalar,
        };
        Ok(Self {
            raw: character.to_string(),
            kind,
        })
    }

    fn push(&mut self, character: char) -> JsonValuePush {
        match &mut self.kind {
            JsonValueKind::Container {
                depth,
                in_string,
                escaped,
            } => {
                self.raw.push(character);
                if *in_string {
                    if *escaped {
                        *escaped = false;
                    } else if character == '\\' {
                        *escaped = true;
                    } else if character == '"' {
                        *in_string = false;
                    }
                } else {
                    match character {
                        '"' => *in_string = true,
                        '{' | '[' => *depth += 1,
                        '}' | ']' => *depth -= 1,
                        _ => {}
                    }
                }
                JsonValuePush::Consumed {
                    complete: *depth == 0,
                }
            }
            JsonValueKind::String { escaped } => {
                self.raw.push(character);
                let complete = if *escaped {
                    *escaped = false;
                    false
                } else if character == '\\' {
                    *escaped = true;
                    false
                } else {
                    character == '"'
                };
                JsonValuePush::Consumed { complete }
            }
            JsonValueKind::Scalar => {
                if character.is_whitespace() || matches!(character, ',' | '}' | ']') {
                    JsonValuePush::Boundary
                } else {
                    self.raw.push(character);
                    JsonValuePush::Consumed { complete: false }
                }
            }
        }
    }
}

impl IncrementalJsonCall {
    fn push(
        &mut self,
        input: &str,
        function: &JsonFunctionEnvelope,
        sink: &mut SemanticEventSink,
    ) -> Result<(usize, bool), String> {
        let mut consumed = 0;
        while consumed < input.len() && !self.complete {
            let character = input[consumed..]
                .chars()
                .next()
                .expect("consumed index is before input end");
            let length = character.len_utf8();
            match &mut self.phase {
                JsonCallPhase::Start => {
                    if !character.is_whitespace() && character != '{' {
                        return Err("declarative tool call must be a JSON object".into());
                    }
                    self.fragment.push(character);
                    consumed += length;
                    if character == '{' {
                        self.phase = JsonCallPhase::KeyOrEnd { allow_end: true };
                    }
                }
                JsonCallPhase::KeyOrEnd { allow_end } => {
                    if character.is_whitespace() {
                        self.fragment.push(character);
                        consumed += length;
                    } else if character == '"' {
                        self.fragment.push(character);
                        consumed += length;
                        self.phase = JsonCallPhase::Key {
                            raw: "\"".into(),
                            escaped: false,
                        };
                    } else if character == '}' && *allow_end {
                        self.fragment.push(character);
                        consumed += length;
                        self.complete = true;
                    } else {
                        return Err("declarative tool-call JSON expected an object field".into());
                    }
                }
                JsonCallPhase::Key { raw, escaped } => {
                    self.fragment.push(character);
                    raw.push(character);
                    consumed += length;
                    if *escaped {
                        *escaped = false;
                    } else if character == '\\' {
                        *escaped = true;
                    } else if character == '"' {
                        let key: String = serde_json::from_str(raw).map_err(|error| {
                            format!("invalid declarative tool-call field name: {error}")
                        })?;
                        if !self.fields.insert(key.clone()) {
                            return Err(format!(
                                "declarative tool call contains duplicate field {key:?}"
                            ));
                        }
                        self.phase = JsonCallPhase::Colon { key };
                    }
                }
                JsonCallPhase::Colon { key } => {
                    if character.is_whitespace() {
                        self.fragment.push(character);
                        consumed += length;
                    } else if character == ':' {
                        self.fragment.push(character);
                        consumed += length;
                        self.phase = JsonCallPhase::ValueStart {
                            key: std::mem::take(key),
                        };
                    } else {
                        return Err("declarative tool-call JSON expected ':' after a field".into());
                    }
                }
                JsonCallPhase::ValueStart { key } => {
                    if character.is_whitespace() {
                        self.fragment.push(character);
                        consumed += length;
                    } else {
                        let value = JsonValueAccumulator::new(character)?;
                        self.fragment.push(character);
                        consumed += length;
                        self.phase = JsonCallPhase::Value {
                            key: std::mem::take(key),
                            value,
                        };
                    }
                }
                JsonCallPhase::Value { .. } => {
                    let result = {
                        let JsonCallPhase::Value { value, .. } = &mut self.phase else {
                            unreachable!()
                        };
                        value.push(character)
                    };
                    match result {
                        JsonValuePush::Consumed { complete } => {
                            self.fragment.push(character);
                            consumed += length;
                            if complete {
                                self.finish_field(function)?;
                            }
                        }
                        JsonValuePush::Boundary => self.finish_field(function)?,
                    }
                }
                JsonCallPhase::AfterValue => {
                    if character.is_whitespace() {
                        self.fragment.push(character);
                        consumed += length;
                    } else if character == ',' {
                        self.fragment.push(character);
                        consumed += length;
                        self.phase = JsonCallPhase::KeyOrEnd { allow_end: false };
                    } else if character == '}' {
                        self.fragment.push(character);
                        consumed += length;
                        self.complete = true;
                    } else {
                        return Err(
                            "declarative tool-call JSON expected ',' or '}' after a field".into(),
                        );
                    }
                }
            }
        }

        self.maybe_start(function, sink)?;
        if self.started {
            let visible_arguments = match &self.phase {
                JsonCallPhase::Value { key, value } if key == function.arguments_field => {
                    value.raw.as_str()
                }
                _ => self.arguments.as_str(),
            };
            if visible_arguments.len() > self.arguments_emitted {
                sink.tool_arguments(&visible_arguments[self.arguments_emitted..]);
                self.arguments_emitted = visible_arguments.len();
            }
        }
        if self.complete {
            self.validate_complete(function)?;
        }
        Ok((consumed, self.complete))
    }

    fn finish_field(&mut self, function: &JsonFunctionEnvelope) -> Result<(), String> {
        let phase = std::mem::replace(&mut self.phase, JsonCallPhase::AfterValue);
        let JsonCallPhase::Value { key, value } = phase else {
            unreachable!("only a JSON value can finish a field");
        };
        let parsed: Value = serde_json::from_str(&value.raw).map_err(|error| {
            format!("invalid declarative tool-call JSON field {key:?}: {error}")
        })?;
        if key == function.name_field {
            self.name = Some(parsed.as_str().map(str::to_owned).ok_or_else(|| {
                format!(
                    "declarative tool call field {:?} must be a string",
                    function.name_field
                )
            })?);
        } else if key == function.arguments_field {
            if !parsed.is_object() {
                return Err(format!(
                    "declarative tool call field {:?} must be an object",
                    function.arguments_field
                ));
            }
            self.arguments = value.raw;
            self.arguments_seen = true;
        } else if function.call_id.is_some_and(|call_id| key == call_id.field) {
            let call_id = function.call_id.expect("checked call ID field");
            let id = parsed.as_str().ok_or_else(|| {
                format!(
                    "declarative tool call field {:?} must be a string",
                    call_id.field
                )
            })?;
            if call_id
                .length
                .is_some_and(|length| id.chars().count() != length)
            {
                return Err(format!(
                    "declarative tool call field {:?} must contain exactly {} characters",
                    call_id.field,
                    call_id.length.expect("checked exact call ID length")
                ));
            }
            self.id = Some(id.to_owned());
        }
        Ok(())
    }

    fn maybe_start(
        &mut self,
        function: &JsonFunctionEnvelope,
        sink: &mut SemanticEventSink,
    ) -> Result<(), String> {
        if self.started {
            return Ok(());
        }
        let Some(name) = self.name.clone() else {
            return Ok(());
        };
        let id = if function.call_id.is_some() {
            let Some(id) = self.id.clone() else {
                return Ok(());
            };
            id
        } else {
            format!("call_{}", sink.next_tool_index())
        };
        sink.start_tool_call(id, name);
        self.started = true;
        Ok(())
    }

    fn validate_complete(&self, function: &JsonFunctionEnvelope) -> Result<(), String> {
        let value: Value = serde_json::from_str(self.fragment.trim())
            .map_err(|error| format!("invalid declarative tool-call JSON: {error}"))?;
        if !value.is_object() {
            return Err("declarative tool call must be a JSON object".into());
        }
        if self.name.is_none() {
            return Err(format!(
                "declarative tool call field {:?} must be a string",
                function.name_field
            ));
        }
        if !self.arguments_seen {
            return Err(format!(
                "declarative tool call is missing field {:?}",
                function.arguments_field
            ));
        }
        if let Some(call_id) = function.call_id {
            if self.id.is_none() {
                return Err(format!(
                    "declarative tool call field {:?} must be a string",
                    call_id.field
                ));
            }
        }
        Ok(())
    }
}

/// Converts the structural-object surface syntax to JSON as it is consumed.
#[derive(Debug, Clone)]
struct StructuralObjectNormalizer {
    string_delimiter: &'static str,
    phase: StructuralPhase,
    containers: Vec<StructuralContainer>,
    normalized: String,
    emitted: usize,
    complete: bool,
}

#[derive(Debug, Clone)]
enum StructuralPhase {
    Start,
    ObjectKey { key: String, allow_end: bool },
    Value { allow_array_end: bool },
    String,
    Scalar { raw: String },
    AfterValue,
}

#[derive(Debug, Clone)]
enum StructuralContainer {
    Object { keys: BTreeSet<String> },
    Array,
}

impl StructuralObjectNormalizer {
    fn new(string_delimiter: &'static str) -> Self {
        debug_assert!(!string_delimiter.is_empty());
        Self {
            string_delimiter,
            phase: StructuralPhase::Start,
            containers: Vec::new(),
            normalized: String::new(),
            emitted: 0,
            complete: false,
        }
    }

    fn push(&mut self, input: &str) -> Result<(usize, bool), String> {
        let mut consumed = 0;
        while consumed < input.len() && !self.complete {
            let remaining = &input[consumed..];
            let character = remaining
                .chars()
                .next()
                .expect("consumed index is before input end");
            let length = character.len_utf8();
            match &mut self.phase {
                StructuralPhase::Start => {
                    if character.is_whitespace() {
                        consumed += length;
                    } else if character == '{' {
                        consumed += length;
                        self.normalized.push('{');
                        self.containers.push(StructuralContainer::Object {
                            keys: BTreeSet::new(),
                        });
                        self.phase = StructuralPhase::ObjectKey {
                            key: String::new(),
                            allow_end: true,
                        };
                    } else {
                        return Err(
                            "declarative structural arguments must begin with an object".into()
                        );
                    }
                }
                StructuralPhase::ObjectKey { key, allow_end } => {
                    if character == '}' && key.trim().is_empty() && *allow_end {
                        consumed += length;
                        self.normalized.push('}');
                        self.close_container(StructuralContainerKind::Object)?;
                    } else if character == '}' {
                        return Err(
                            "structural JSON object cannot end after a field separator".into()
                        );
                    } else if character == ':' {
                        let key_name = key.trim();
                        if key_name.is_empty()
                            || key_name
                                .chars()
                                .any(|character| matches!(character, '{' | '}' | '[' | ']' | ','))
                        {
                            return Err("structural JSON object key is invalid".into());
                        }
                        let key_name = key_name.to_owned();
                        let Some(StructuralContainer::Object { keys }) = self.containers.last_mut()
                        else {
                            return Err("structural JSON key appeared outside an object".into());
                        };
                        if !keys.insert(key_name.clone()) {
                            return Err(format!(
                                "structural JSON object contains duplicate key {key_name:?}"
                            ));
                        }
                        self.normalized.push_str(
                            &serde_json::to_string(&key_name)
                                .expect("structural object keys serialize"),
                        );
                        self.normalized.push(':');
                        consumed += length;
                        self.phase = StructuralPhase::Value {
                            allow_array_end: false,
                        };
                    } else {
                        key.push(character);
                        consumed += length;
                    }
                }
                StructuralPhase::Value { allow_array_end } => {
                    if character.is_whitespace() {
                        consumed += length;
                    } else if character == ']' && *allow_array_end {
                        consumed += length;
                        self.normalized.push(']');
                        self.close_container(StructuralContainerKind::Array)?;
                    } else if character == '{' {
                        consumed += length;
                        self.normalized.push('{');
                        self.containers.push(StructuralContainer::Object {
                            keys: BTreeSet::new(),
                        });
                        self.phase = StructuralPhase::ObjectKey {
                            key: String::new(),
                            allow_end: true,
                        };
                    } else if character == '[' {
                        consumed += length;
                        self.normalized.push('[');
                        self.containers.push(StructuralContainer::Array);
                        self.phase = StructuralPhase::Value {
                            allow_array_end: true,
                        };
                    } else if remaining.starts_with(self.string_delimiter) {
                        consumed += self.string_delimiter.len();
                        self.normalized.push('"');
                        self.phase = StructuralPhase::String;
                    } else if self.string_delimiter.starts_with(remaining) {
                        break;
                    } else if matches!(character, ',' | '}' | ']') {
                        return Err("structural JSON value is missing".into());
                    } else {
                        consumed += length;
                        self.normalized.push(character);
                        self.phase = StructuralPhase::Scalar {
                            raw: character.to_string(),
                        };
                    }
                }
                StructuralPhase::String => {
                    if remaining.starts_with(self.string_delimiter) {
                        consumed += self.string_delimiter.len();
                        self.normalized.push('"');
                        self.phase = StructuralPhase::AfterValue;
                    } else if self.string_delimiter.starts_with(remaining) {
                        break;
                    } else {
                        consumed += length;
                        let encoded = serde_json::to_string(&character.to_string())
                            .expect("one Unicode scalar serializes");
                        self.normalized.push_str(&encoded[1..encoded.len() - 1]);
                    }
                }
                StructuralPhase::Scalar { raw } => {
                    if character.is_whitespace() || matches!(character, ',' | '}' | ']') {
                        let value: Value = serde_json::from_str(raw).map_err(|error| {
                            format!("invalid structural JSON scalar {raw:?}: {error}")
                        })?;
                        if value.is_string() || value.is_array() || value.is_object() {
                            return Err(
                                "structural JSON scalar must be null, boolean, or numeric".into()
                            );
                        }
                        self.phase = StructuralPhase::AfterValue;
                    } else {
                        consumed += length;
                        raw.push(character);
                        self.normalized.push(character);
                    }
                }
                StructuralPhase::AfterValue => {
                    if character.is_whitespace() {
                        consumed += length;
                        continue;
                    }
                    match self.containers.last() {
                        Some(StructuralContainer::Object { .. }) if character == ',' => {
                            consumed += length;
                            self.normalized.push(',');
                            self.phase = StructuralPhase::ObjectKey {
                                key: String::new(),
                                allow_end: false,
                            };
                        }
                        Some(StructuralContainer::Object { .. }) if character == '}' => {
                            consumed += length;
                            self.normalized.push('}');
                            self.close_container(StructuralContainerKind::Object)?;
                        }
                        Some(StructuralContainer::Array) if character == ',' => {
                            consumed += length;
                            self.normalized.push(',');
                            self.phase = StructuralPhase::Value {
                                allow_array_end: false,
                            };
                        }
                        Some(StructuralContainer::Array) if character == ']' => {
                            consumed += length;
                            self.normalized.push(']');
                            self.close_container(StructuralContainerKind::Array)?;
                        }
                        Some(StructuralContainer::Object { .. }) => {
                            return Err("structural JSON object expected ',' or '}'".into());
                        }
                        Some(StructuralContainer::Array) => {
                            return Err("structural JSON array expected ',' or ']'".into());
                        }
                        None => {
                            return Err("structural JSON contains trailing data".into());
                        }
                    }
                }
            }
        }
        if self.complete {
            let value: Value = serde_json::from_str(&self.normalized)
                .map_err(|error| format!("invalid normalized structural JSON: {error}"))?;
            if !value.is_object() {
                return Err("declarative structural arguments must be an object".into());
            }
        }
        Ok((consumed, self.complete))
    }

    fn close_container(&mut self, expected: StructuralContainerKind) -> Result<(), String> {
        let container = self
            .containers
            .pop()
            .ok_or_else(|| "structural JSON has an unmatched closing delimiter".to_owned())?;
        let actual = match container {
            StructuralContainer::Object { .. } => StructuralContainerKind::Object,
            StructuralContainer::Array => StructuralContainerKind::Array,
        };
        if actual != expected {
            return Err("structural JSON has a mismatched closing delimiter".into());
        }
        if self.containers.is_empty() {
            self.complete = true;
        } else {
            self.phase = StructuralPhase::AfterValue;
        }
        Ok(())
    }

    fn take_delta(&mut self) -> String {
        let delta = self.normalized[self.emitted..].to_owned();
        self.emitted = self.normalized.len();
        delta
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StructuralContainerKind {
    Object,
    Array,
}

impl ProtocolParser for DeclarativeParser {
    fn continuation_storage_bytes(&self, input_bytes: u64) -> Option<u64> {
        self.continuation_bound(input_bytes)
    }
    fn snapshot_storage_bytes(&self) -> Option<u64> {
        crate::runtime::generation::storage::SnapshotStorage::snapshot_bytes(self)
    }
    type Error = String;

    fn fork_box(&self) -> Result<Box<dyn ProtocolParser<Error = String>>, String> {
        Ok(Box::new(self.clone()))
    }

    fn push(&mut self, text: &str, sink: &mut SemanticEventSink) -> Result<(), Self::Error> {
        self.pending.push_str(text);
        self.process(sink, false)
    }

    fn finish(&mut self, sink: &mut SemanticEventSink) -> Result<(), Self::Error> {
        self.process(sink, true)?;
        match self.state {
            DeclarativeParserState::GeneratedReasoning(_) => {
                unreachable!("final input resolves the opening marker")
            }
            DeclarativeParserState::PrefilledChannelOrTool {
                kind: ChannelKind::Reasoning,
                ..
            } => sink.reasoning(std::mem::take(&mut self.pending)),
            DeclarativeParserState::PrefilledChannelOrTool {
                kind: ChannelKind::Text,
                ..
            } => sink.text(std::mem::take(&mut self.pending)),
            DeclarativeParserState::Outside => sink.text(std::mem::take(&mut self.pending)),
            DeclarativeParserState::Channel {
                kind: ChannelKind::Reasoning,
                ..
            } => sink.reasoning(std::mem::take(&mut self.pending)),
            DeclarativeParserState::Channel {
                kind: ChannelKind::Text,
                ..
            } => sink.text(std::mem::take(&mut self.pending)),
            DeclarativeParserState::TaggedFunctionPrefix
            | DeclarativeParserState::TaggedFunctionName
            | DeclarativeParserState::TaggedParameterOrEnd { .. }
            | DeclarativeParserState::TaggedParameterName { .. }
            | DeclarativeParserState::TaggedParameterValue { .. } => {
                return Err("incomplete tagged-parameter tool call".into());
            }
            DeclarativeParserState::AfterPayload
                if matches!(
                    self.spec.payload_shape,
                    DeclarativePayloadShape::TaggedParameters(_)
                ) =>
            {
                return Err("incomplete tagged-parameter tool call".into());
            }
            DeclarativeParserState::AfterEnvelope
                if matches!(
                    self.spec.payload_shape,
                    DeclarativePayloadShape::TaggedParameters(_)
                ) && !self.pending.is_empty() =>
            {
                return Err("incomplete tagged-parameter tool call".into());
            }
            _ => {}
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use llguidance::toktrie::TokenId;
    use serde_json::{json, Value};

    use super::{
        DeclarativeCallId, DeclarativeDialectSpec, DeclarativePayloadShape, DelimitedChannel,
        DialectParameters, ExactEnvelope, FormatDialect, GenerationPromptBehavior,
        JsonFunctionEnvelope, NamedJsonArgumentsEncoding, ParallelCallLayout,
        StructuralObjectEncoding, ToolNameConstraint, DECLARATIVE_DIALECT,
    };
    use crate::{
        runtime::chat::constraints::ConstraintCompiler,
        runtime::chat::{ParallelToolCallPolicy, ToolChoice},
        runtime::generation::streaming::{ProtocolParser, SemanticEventSink},
    };
    use oi_kit_inference_core::generation::{FinishReason, SemanticEvent};

    const FUNCTION_INPUT_JSON: JsonFunctionEnvelope = JsonFunctionEnvelope {
        envelope: ExactEnvelope {
            prefix: "",
            suffix: "",
        },
        name_field: "function",
        arguments_field: "input",
        call_id: None,
    };

    const OP_ARGS_JSON: JsonFunctionEnvelope = JsonFunctionEnvelope {
        name_field: "op",
        arguments_field: "args",
        ..FUNCTION_INPUT_JSON
    };

    const NAME_ARGUMENTS_JSON: JsonFunctionEnvelope = JsonFunctionEnvelope {
        name_field: "name",
        arguments_field: "arguments",
        ..FUNCTION_INPUT_JSON
    };

    const NAME_ARGUMENTS_WITH_ID_JSON: JsonFunctionEnvelope = JsonFunctionEnvelope {
        call_id: Some(DeclarativeCallId {
            field: "id",
            length: Some(9),
        }),
        ..NAME_ARGUMENTS_JSON
    };

    const OPENAI_WRAPPED_JSON: JsonFunctionEnvelope = JsonFunctionEnvelope {
        envelope: ExactEnvelope {
            prefix: r#"{"type":"function","function":"#,
            suffix: "}",
        },
        ..NAME_ARGUMENTS_JSON
    };

    const DECLARATIVE_OBJECT_SPEC: DeclarativeDialectSpec = DeclarativeDialectSpec {
        generation_prompt_behavior: GenerationPromptBehavior::HonorRequest,
        reasoning_template_kwarg: "enable_thinking",
        supports_tool_reasoning: true,
        output: ExactEnvelope {
            prefix: "<tools>",
            suffix: "</tools>",
        },
        call: ExactEnvelope {
            prefix: "<call>",
            suffix: "</call>",
        },
        payload_shape: DeclarativePayloadShape::JsonObject,
        json_function: Some(&FUNCTION_INPUT_JSON),
        reasoning_channel: Some(DelimitedChannel {
            prefix: "<think>",
            suffix: "</think>",
            required: false,
            prefix_in_prompt: false,
        }),
        text_channel: Some(DelimitedChannel {
            prefix: "<text>",
            suffix: "</text>",
            required: false,
            prefix_in_prompt: false,
        }),
        raw_text_before_calls: false,
        call_separator: "\n",
        parallel_layout: ParallelCallLayout::RepeatedEnvelopes,
        protocol_max_tools: None,
        protocol_max_calls: None,
        auto_activation_trigger: Some("<tools>"),
        required_structural_tokens: &[],
        stop_sequences: &["<stop>"],
    };

    const DECLARATIVE_LIST_SPEC: DeclarativeDialectSpec = DeclarativeDialectSpec {
        generation_prompt_behavior: GenerationPromptBehavior::HonorRequest,
        reasoning_template_kwarg: "enable_thinking",
        supports_tool_reasoning: true,
        output: ExactEnvelope {
            prefix: "<batch>",
            suffix: "</batch>",
        },
        call: ExactEnvelope {
            prefix: "<json>",
            suffix: "</json>",
        },
        payload_shape: DeclarativePayloadShape::JsonList,
        json_function: Some(&OP_ARGS_JSON),
        reasoning_channel: None,
        text_channel: None,
        raw_text_before_calls: false,
        call_separator: ", ",
        parallel_layout: ParallelCallLayout::SingleEnvelope,
        protocol_max_tools: None,
        protocol_max_calls: None,
        auto_activation_trigger: Some("<batch>"),
        required_structural_tokens: &[],
        stop_sequences: &["</batch>"],
    };

    const XML_WRAPPED_JSON_SPEC: DeclarativeDialectSpec = DeclarativeDialectSpec {
        generation_prompt_behavior: GenerationPromptBehavior::HonorRequest,
        reasoning_template_kwarg: "enable_thinking",
        supports_tool_reasoning: true,
        output: ExactEnvelope {
            prefix: "",
            suffix: "",
        },
        call: ExactEnvelope {
            prefix: "<tool_call>\n",
            suffix: "\n</tool_call>",
        },
        payload_shape: DeclarativePayloadShape::JsonObject,
        json_function: Some(&NAME_ARGUMENTS_JSON),
        reasoning_channel: Some(DelimitedChannel {
            prefix: "<think>\n",
            suffix: "\n</think>",
            required: false,
            prefix_in_prompt: false,
        }),
        text_channel: None,
        raw_text_before_calls: true,
        call_separator: "\n",
        parallel_layout: ParallelCallLayout::RepeatedEnvelopes,
        protocol_max_tools: None,
        protocol_max_calls: None,
        auto_activation_trigger: Some("<tool_call>\n"),
        required_structural_tokens: &["<|im_end|>"],
        stop_sequences: &["<|im_end|>"],
    };

    const JSON_FUNCTION_WRAPPER_SPEC: DeclarativeDialectSpec = DeclarativeDialectSpec {
        generation_prompt_behavior: GenerationPromptBehavior::HonorRequest,
        reasoning_template_kwarg: "enable_thinking",
        supports_tool_reasoning: true,
        output: ExactEnvelope {
            prefix: "",
            suffix: "",
        },
        call: ExactEnvelope {
            prefix: "",
            suffix: "",
        },
        payload_shape: DeclarativePayloadShape::JsonObject,
        json_function: Some(&OPENAI_WRAPPED_JSON),
        reasoning_channel: None,
        text_channel: None,
        raw_text_before_calls: false,
        call_separator: "\n",
        parallel_layout: ParallelCallLayout::RepeatedEnvelopes,
        protocol_max_tools: None,
        protocol_max_calls: None,
        auto_activation_trigger: Some(r#"{"type":"function","function":"#),
        required_structural_tokens: &[],
        stop_sequences: &[],
    };

    const NAMED_JSON_ARGUMENTS_SPEC: DeclarativeDialectSpec = DeclarativeDialectSpec {
        generation_prompt_behavior: GenerationPromptBehavior::HonorRequest,
        reasoning_template_kwarg: "synthetic_thinking",
        supports_tool_reasoning: false,
        output: ExactEnvelope {
            prefix: "<calls>",
            suffix: "</calls>",
        },
        call: ExactEnvelope {
            prefix: "<call>",
            suffix: "</call>",
        },
        payload_shape: DeclarativePayloadShape::NamedJsonArguments(NamedJsonArgumentsEncoding {
            name_suffix: "::json\n",
            arguments_suffix: "\n::end",
            name_constraint: ToolNameConstraint::AsciiAlphanumericUnderscoreDash { max_length: 64 },
            call_id: None,
        }),
        json_function: None,
        reasoning_channel: None,
        text_channel: None,
        raw_text_before_calls: true,
        call_separator: "|",
        parallel_layout: ParallelCallLayout::RepeatedEnvelopes,
        protocol_max_tools: Some(2),
        protocol_max_calls: None,
        auto_activation_trigger: Some("<calls>"),
        required_structural_tokens: &[],
        stop_sequences: &["<stop>"],
    };

    const MARKER_JSON_LIST_SPEC: DeclarativeDialectSpec = DeclarativeDialectSpec {
        generation_prompt_behavior: GenerationPromptBehavior::HonorRequest,
        reasoning_template_kwarg: "enable_thinking",
        supports_tool_reasoning: true,
        output: ExactEnvelope {
            prefix: "[TOOL_CALLS] ",
            suffix: "",
        },
        call: ExactEnvelope {
            prefix: "",
            suffix: "",
        },
        payload_shape: DeclarativePayloadShape::JsonList,
        json_function: Some(&NAME_ARGUMENTS_WITH_ID_JSON),
        reasoning_channel: None,
        text_channel: None,
        raw_text_before_calls: false,
        call_separator: ", ",
        parallel_layout: ParallelCallLayout::SingleEnvelope,
        protocol_max_tools: None,
        protocol_max_calls: None,
        auto_activation_trigger: Some("[TOOL_CALLS] "),
        required_structural_tokens: &[],
        stop_sequences: &["</s>"],
    };

    const STRUCTURAL_MARKER_SPEC: DeclarativeDialectSpec = DeclarativeDialectSpec {
        output: ExactEnvelope {
            prefix: "[SPECIAL_MARKER]",
            suffix: "",
        },
        auto_activation_trigger: Some("[SPECIAL_MARKER]"),
        required_structural_tokens: &["[SPECIAL_MARKER]"],
        stop_sequences: &[],
        ..MARKER_JSON_LIST_SPEC
    };

    const STRUCTURAL_CHANNEL_OBJECT_SPEC: DeclarativeDialectSpec = DeclarativeDialectSpec {
        generation_prompt_behavior: GenerationPromptBehavior::HonorRequest,
        reasoning_template_kwarg: "enable_thinking",
        supports_tool_reasoning: true,
        output: ExactEnvelope {
            prefix: "",
            suffix: "",
        },
        call: ExactEnvelope {
            prefix: "<|tool_call>",
            suffix: "<tool_call|>",
        },
        payload_shape: DeclarativePayloadShape::StructuralObject(StructuralObjectEncoding {
            name_prefix: "call:",
            string_delimiter: "<|\"|>",
        }),
        json_function: None,
        reasoning_channel: Some(DelimitedChannel {
            prefix: "<|channel>thought\n",
            suffix: "<channel|>",
            required: false,
            prefix_in_prompt: false,
        }),
        text_channel: None,
        raw_text_before_calls: true,
        call_separator: "",
        parallel_layout: ParallelCallLayout::RepeatedEnvelopes,
        protocol_max_tools: None,
        protocol_max_calls: None,
        auto_activation_trigger: Some("<|tool_call>"),
        required_structural_tokens: &[],
        stop_sequences: &["<|tool_response>", "<turn|>"],
    };

    fn tool(name: &str) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": name,
                "parameters": {
                    "type": "object",
                    "properties": {"value": {"type": "integer"}},
                    "required": ["value"],
                    "additionalProperties": false
                }
            }
        })
    }

    fn accepts(plan: &crate::runtime::chat::GenerationRuntimePlan, text: &str) -> bool {
        let mut state = plan.generation_constraint().unwrap().grammar_state();
        for byte in text.bytes() {
            if state.commit(byte as TokenId).is_err() {
                return false;
            }
        }
        state.is_complete().unwrap()
    }

    fn event_text(events: &[SemanticEvent], reasoning: bool) -> String {
        events
            .iter()
            .filter_map(|event| match (reasoning, event) {
                (true, SemanticEvent::ReasoningDelta(text))
                | (false, SemanticEvent::TextDelta(text)) => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    fn arguments(events: &[SemanticEvent]) -> Vec<String> {
        let mut arguments = Vec::<String>::new();
        for event in events {
            match event {
                SemanticEvent::ToolCallStart { index, .. } => {
                    assert_eq!(*index, arguments.len());
                    arguments.push(String::new());
                }
                SemanticEvent::ToolArgumentsDelta {
                    index,
                    json_fragment,
                } => arguments[*index].push_str(json_fragment),
                _ => {}
            }
        }
        arguments
    }

    fn coalesce_argument_deltas(
        events: impl IntoIterator<Item = SemanticEvent>,
    ) -> Vec<SemanticEvent> {
        let mut coalesced = Vec::new();
        for event in events {
            if let SemanticEvent::ToolArgumentsDelta {
                index,
                json_fragment,
            } = &event
            {
                if let Some(SemanticEvent::ToolArgumentsDelta {
                    index: previous_index,
                    json_fragment: previous_fragment,
                }) = coalesced.last_mut()
                {
                    if previous_index == index {
                        previous_fragment.push_str(json_fragment);
                        continue;
                    }
                }
            }
            coalesced.push(event);
        }
        coalesced
    }

    fn push_at_byte_split(
        parser: &mut crate::runtime::generation::streaming::ToolRuntimeParser,
        output: &str,
        split: usize,
    ) {
        try_push_at_byte_split(parser, output, split).unwrap();
    }

    fn try_push_at_byte_split(
        parser: &mut crate::runtime::generation::streaming::ToolRuntimeParser,
        output: &str,
        split: usize,
    ) -> Result<(), String> {
        let mut pending = Vec::new();
        for chunk in [&output.as_bytes()[..split], &output.as_bytes()[split..]] {
            pending.extend_from_slice(chunk);
            loop {
                match std::str::from_utf8(&pending) {
                    Ok(text) => {
                        parser.push(text)?;
                        pending.clear();
                        break;
                    }
                    Err(error) if error.error_len().is_none() => {
                        let valid_up_to = error.valid_up_to();
                        if valid_up_to == 0 {
                            break;
                        }
                        let text = std::str::from_utf8(&pending[..valid_up_to]).unwrap();
                        parser.push(text)?;
                        pending.drain(..valid_up_to);
                    }
                    Err(error) => panic!("representative output is invalid UTF-8: {error}"),
                }
            }
        }
        assert!(pending.is_empty(), "split {split} left incomplete UTF-8");
        Ok(())
    }

    #[test]
    fn structural_arguments_support_compound_object_schemas() {
        let tools = [
            json!({"type": "function", "function": {"name": "check", "parameters": {
                "allOf": [{"required": ["value"]}, {"properties": {"value": {"type": "array", "uniqueItems": true}}}]
            }}}),
        ];
        let plan = ConstraintCompiler::synthetic_for_tests()
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                DialectParameters::Declarative(&STRUCTURAL_CHANNEL_OBJECT_SPEC),
                &tools,
                ToolChoice::Required,
                ParallelToolCallPolicy::Disabled,
                Vec::new(),
            )
            .unwrap();
        let output = "<|tool_call>call:check{value:[1,2]}<tool_call|><|tool_response>";
        assert!(accepts(
            &plan,
            output.strip_suffix("<|tool_response>").unwrap()
        ));
        let mut parser = plan.create_parser().unwrap();
        parser.push(output).unwrap();
        parser.finish(FinishReason::GrammarComplete).unwrap();
        assert!(parser
            .events()
            .iter()
            .any(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. })));
        let mut parser = plan.create_parser().unwrap();
        parser.push(&output.replace("[1,2]", "[1,1]")).unwrap();
        parser.finish(FinishReason::GrammarComplete).unwrap();
        assert!(parser.events().iter().any(|event| matches!(
            event,
            SemanticEvent::ToolCallRejected { name, arguments, .. }
                if name == "check" && arguments["value"] == json!([1, 1])
        )));
        assert!(!parser
            .events()
            .iter()
            .any(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. })));
    }

    #[test]
    fn tagged_whitespace_preserves_values_and_never_completes_partial_or_invalid_calls() {
        let tools = [
            json!({"type":"function", "function":{"name":"write", "parameters":{
                "type":"object", "properties":{
                    "content":{"type":"string"}, "count":{"type":"integer", "minimum":2}
                }, "required":["content","count"], "additionalProperties":false
            }}}),
        ];
        let plan = ConstraintCompiler::synthetic_for_tests()
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                DialectParameters::Declarative(&crate::runtime::chat::TAGGED_PARAMETER_TOOL_SPEC),
                &tools,
                ToolChoice::Required,
                ParallelToolCallPolicy::Disabled,
                vec![250],
            )
            .unwrap();
        for ws in ["", "  ", "\n", "\r\n\t "] {
            for (framing, value) in [
                ("", " value\t "),
                ("", "inline\n"),
                ("\n", "trailing CR\r"),
                ("\n", "<function=literal> \"quoted\" & \t"),
                ("\n", "\n  first\nsecond\t\n"),
                ("\r\n", "  value\r\n"),
            ] {
                let valid = format!("<tool_call>{ws}<function=write>{ws}<parameter=content>{framing}{value}{framing}</parameter>{ws}<parameter=count>{framing}2{framing}</parameter>{ws}</function>{ws}</tool_call>");
                assert!(accepts(&plan, &valid), "{valid:?}");
                for split in 0..=valid.len() {
                    let mut parser = plan.create_parser().unwrap();
                    push_at_byte_split(&mut parser, &valid, split);
                    parser.finish(FinishReason::GrammarComplete).unwrap();
                    let arguments = parser
                        .events()
                        .iter()
                        .filter_map(|event| match event {
                            SemanticEvent::ToolArgumentsDelta { json_fragment, .. } => {
                                Some(json_fragment.as_str())
                            }
                            _ => None,
                        })
                        .collect::<String>();
                    assert_eq!(
                        serde_json::from_str::<Value>(&arguments).unwrap(),
                        json!({"content":value,"count":2})
                    );
                    assert_eq!(
                        parser
                            .events()
                            .iter()
                            .filter(|event| matches!(
                                event,
                                SemanticEvent::ToolCallCompleted { .. }
                            ))
                            .count(),
                        1
                    );
                }
                // Includes the exact observed bare opening marker, every value
                // truncation, and a function closed without the call envelope.
                for end in "<tool_call>".len()..valid.len() {
                    let mut parser = plan.create_parser().unwrap();
                    parser.push(&valid[..end]).unwrap();
                    assert!(
                        parser.finish(FinishReason::MaxTokens).is_err(),
                        "{:?}",
                        &valid[..end]
                    );
                    assert!(!parser
                        .events()
                        .iter()
                        .any(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. })));
                }
                for invalid in [
                    valid.replace("function=write", "function=unknown"),
                    valid.replace("parameter=count", "parameter=content"),
                    valid.replace("parameter=count", "parameter=unexpected"),
                    valid.replace(
                        &format!("{framing}2{framing}"),
                        &format!("{framing}1{framing}"),
                    ),
                    valid.replace("</function>", "<parameter=count>2</parameter></function>"),
                ] {
                    let mut parser = plan.create_parser().unwrap();
                    assert!(parser.push(&invalid).is_err());
                    assert!(!parser
                        .events()
                        .iter()
                        .any(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. })));
                }
            }
        }
    }

    #[test]
    fn tagged_string_enums_preserve_boundary_newlines() {
        for value in [
            "plain",
            "\nleading",
            "trailing\n",
            "trailing\r",
            "\r\nvalue\r\n",
        ] {
            let tools = [
                json!({"type":"function", "function":{"name":"write", "parameters":{
                    "type":"object", "properties":{"content":{"type":"string", "enum":[value]}},
                    "required":["content"], "additionalProperties":false
                }}}),
            ];
            let plan = ConstraintCompiler::synthetic_for_tests()
                .compile_tool_plan(
                    &DECLARATIVE_DIALECT,
                    DialectParameters::Declarative(
                        &crate::runtime::chat::TAGGED_PARAMETER_TOOL_SPEC,
                    ),
                    &tools,
                    ToolChoice::Required,
                    ParallelToolCallPolicy::Disabled,
                    vec![250],
                )
                .unwrap();
            for newline in ["\n", "\r\n"] {
                let call = format!("<tool_call><function=write><parameter=content>{newline}{value}{newline}</parameter></function></tool_call>");
                assert!(accepts(&plan, &call), "{call:?}");
                let mut parser = plan.create_parser().unwrap();
                parser.push(&call).unwrap();
                parser.finish(FinishReason::GrammarComplete).unwrap();
                assert!(parser
                    .events()
                    .iter()
                    .any(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. })));
            }
        }
    }

    #[test]
    fn tagged_parameters_accept_nullable_unions_and_validate_constraints() {
        let tools = [
            json!({"type": "function", "function": {"name": "check", "parameters": {
                "properties": {
                    "count": {"type": "integer", "minimum": 2},
                    "value": {"type": ["string", "null"]}
                }, "required": ["count", "value"], "additionalProperties": false
            }}}),
        ];
        let plan = ConstraintCompiler::synthetic_for_tests()
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                DialectParameters::Declarative(&crate::runtime::chat::TAGGED_PARAMETER_TOOL_SPEC),
                &tools,
                ToolChoice::Required,
                ParallelToolCallPolicy::Disabled,
                vec![250],
            )
            .unwrap();
        for value in ["null", "plain text"] {
            let valid = format!("<tool_call>\n<function=check>\n<parameter=count>\n2\n</parameter>\n<parameter=value>\n{value}\n</parameter>\n</function>\n</tool_call>");
            assert!(accepts(&plan, &valid));
            for split in 0..=valid.len() {
                let mut parser = plan.create_parser().unwrap();
                push_at_byte_split(&mut parser, &valid, split);
                parser.finish(FinishReason::GrammarComplete).unwrap();
                assert!(parser
                    .events()
                    .iter()
                    .any(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. })));
            }
            let mut parser = plan.create_parser().unwrap();
            assert!(parser.push(&valid.replace("\n2\n", "\n1\n")).is_err());
            assert!(!parser
                .events()
                .iter()
                .any(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. })));
        }
    }

    #[test]
    fn xml_wrapped_json_supports_text_reasoning_parallel_calls_and_every_byte_split() {
        let parameters = DialectParameters::Declarative(&XML_WRAPPED_JSON_SPEC);
        let plan = ConstraintCompiler::synthetic_for_tests()
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                parameters,
                &[tool("weather"), tool("translate")],
                ToolChoice::Required,
                ParallelToolCallPolicy::Enabled {
                    max_calls: std::num::NonZeroUsize::new(2),
                },
                vec![151_645],
            )
            .unwrap();
        let output = concat!(
            "<think>\nNeed Bogotá 🦀\n</think>\nA short note.\n",
            r#"<tool_call>
{"name":"weather","arguments":{"value":1}}
</tool_call>"#,
            "\n",
            r#"<tool_call>
{"name":"translate","arguments":{"value":2}}
</tool_call>"#,
        );
        assert!(accepts(&plan, output));
        assert!(!accepts(
            &plan,
            r#"<tool_call>
{"name":"unknown","arguments":{"value":1}}
</tool_call>"#
        ));
        assert!(!accepts(
            &plan,
            r#"<tool_call>
{"name":"weather","arguments":{"value":"not-an-integer"}}
</tool_call>"#
        ));
        assert!(!accepts(
            &plan,
            r#"<tool_call>
{"name":"weather","arguments":{"value":1}}
</tool_call>
<tool_call>
{"name":"translate","arguments":{"value":2}}
</tool_call>
<tool_call>
{"name":"weather","arguments":{"value":3}}
</tool_call>"#
        ));

        for split in 0..=output.len() {
            let mut parser = plan.create_parser().unwrap();
            push_at_byte_split(&mut parser, output, split);
            parser.finish(FinishReason::GrammarComplete).unwrap();
            assert_eq!(
                event_text(parser.events(), true),
                "Need Bogotá 🦀",
                "split {split}"
            );
            assert_eq!(
                event_text(parser.events(), false),
                "\nA short note.\n",
                "split {split}"
            );
            assert_eq!(
                arguments(parser.events()),
                [r#"{"value":1}"#, r#"{"value":2}"#],
                "split {split}"
            );
            assert_eq!(
                parser
                    .events()
                    .iter()
                    .filter(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. }))
                    .count(),
                2,
                "split {split}"
            );
            assert!(
                parser.events().iter().all(|event| !matches!(
                    event,
                    SemanticEvent::TextDelta(text)
                        if text.contains("<tool_call>") || text.contains("</tool_call>")
                )),
                "protocol markers leaked at split {split}"
            );
        }
    }

    #[test]
    fn structural_channel_objects_are_generic_constrained_and_split_independent() {
        let rich_tool = json!({
            "type": "function",
            "function": {
                "name": "lookup-place",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "count": {"type": "integer"},
                        "enabled": {"type": "boolean"},
                        "place": {
                            "type": "string",
                            "enum": ["Bogotá", "東京"]
                        },
                        "tags": {
                            "type": "array",
                            "items": {"type": "string"},
                            "maxItems": 2
                        }
                    },
                    "required": ["count", "enabled", "place"],
                    "additionalProperties": false
                }
            }
        });
        let plan = ConstraintCompiler::synthetic_for_tests()
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                DialectParameters::Declarative(&STRUCTURAL_CHANNEL_OBJECT_SPEC),
                &[rich_tool],
                ToolChoice::Required,
                ParallelToolCallPolicy::Enabled {
                    max_calls: std::num::NonZeroUsize::new(2),
                },
                Vec::new(),
            )
            .unwrap();
        let output = concat!(
            "<|channel>thought\nNeed 🦀 context<channel|>",
            "<|tool_call>call:lookup-place{count:2,enabled:true,place:<|\"|>Bogotá<|\"|>,",
            "tags:[<|\"|>東京<|\"|>,<|\"|>quote: \" and slash \\\\<|\"|>]}<tool_call|>",
            "<|tool_call>call:lookup-place{count:1,enabled:false,place:<|\"|>東京<|\"|>}",
            "<tool_call|><|tool_response>",
        );
        let grammar_output = output
            .strip_suffix("<|tool_response>")
            .expect("profile stop is not part of the grammar");
        if !accepts(&plan, grammar_output) {
            let mut state = plan.generation_constraint().unwrap().grammar_state();
            for (index, byte) in grammar_output.bytes().enumerate() {
                state
                    .commit(byte as TokenId)
                    .unwrap_or_else(|error| panic!("rejected byte {index}: {error}"));
            }
            panic!("structural grammar did not accept its completed output");
        }
        for invalid in [
            "<|tool_call>call:unknown{count:1,enabled:true,place:<|\"|>東京<|\"|>}<tool_call|>",
            "<|tool_call>call:lookup-place{count:<|\"|>one<|\"|>,enabled:true,place:<|\"|>東京<|\"|>}<tool_call|>",
            concat!(
                "<|tool_call>call:lookup-place{count:1,enabled:true,place:<|\"|>東京<|\"|>}",
                "<tool_call|><|tool_call>call:lookup-place{count:2,enabled:true,place:<|\"|>東京<|\"|>}",
                "<tool_call|><|tool_call>call:lookup-place{count:3,enabled:true,place:<|\"|>東京<|\"|>}<tool_call|>"
            ),
        ] {
            assert!(!accepts(&plan, invalid), "{invalid}");
        }
        assert_eq!(plan.auto_activation_trigger(), None);

        for split in 0..=output.len() {
            let mut parser = plan.create_parser().unwrap();
            push_at_byte_split(&mut parser, output, split);
            assert_eq!(
                event_text(parser.events(), true),
                "Need 🦀 context",
                "split {split}"
            );
            let protocol_events = coalesce_argument_deltas(
                parser
                    .events()
                    .iter()
                    .filter(|event| !matches!(event, SemanticEvent::ReasoningDelta(_)))
                    .cloned(),
            );
            assert_eq!(
                protocol_events,
                [
                    SemanticEvent::ToolCallStart {
                        index: 0,
                        id: "call_0".into(),
                        name: "lookup-place".into(),
                    },
                    SemanticEvent::ToolArgumentsDelta {
                        index: 0,
                        json_fragment: concat!(
                            r#"{"count":2,"enabled":true,"place":"Bogotá","tags":["東京","#,
                            r#""quote: \" and slash \\\\"]}"#
                        )
                        .into(),
                    },

                    SemanticEvent::ToolCallCompleted {
                        index: 0, id: "call_0".into(), name: "lookup-place".into(),
                        arguments: serde_json::json!({"count":2,"enabled":true,"place":"Bogotá","tags":["東京", "quote: \" and slash \\\\"]}).as_object().unwrap().clone(),
                    },
                    SemanticEvent::ToolCallStart {
                        index: 1,
                        id: "call_1".into(),
                        name: "lookup-place".into(),
                    },
                    SemanticEvent::ToolArgumentsDelta {
                        index: 1,
                        json_fragment: r#"{"count":1,"enabled":false,"place":"東京"}"#.into(),
                    },

                    SemanticEvent::ToolCallCompleted {
                        index: 1, id: "call_1".into(), name: "lookup-place".into(),
                        arguments: serde_json::json!({"count":1,"enabled":false,"place":"東京"}).as_object().unwrap().clone(),
                    },
                    SemanticEvent::Finished {
                        reason: FinishReason::StopSequence,
                    },
                ],
                "split {split}"
            );
        }
    }

    #[test]
    fn xml_wrapped_json_auto_activation_incomplete_calls_and_overlapping_stops() {
        let parameters = DialectParameters::Declarative(&XML_WRAPPED_JSON_SPEC);
        let plan = ConstraintCompiler::synthetic_for_tests()
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                parameters,
                &[tool("weather")],
                ToolChoice::Auto,
                ParallelToolCallPolicy::Disabled,
                vec![151_645],
            )
            .unwrap();
        assert_eq!(plan.auto_activation_trigger(), Some("<tool_call>\n"));
        assert!(accepts(
            &plan,
            r#"<tool_call>
{"name":"weather","arguments":{"value":1}}
</tool_call>"#
        ));

        for input in [
            "<tool_call>",
            "<tool_call>\n{\"name\":\"weather",
            "<tool_call>\n{\"name\":\"weather\",\"arguments\":{\"value\":1}}",
            "<tool_call>\n{\"name\":\"weather\",\"arguments\":{\"value\":1}}\n</tool_",
        ] {
            for split in 0..=input.len() {
                let mut parser = plan.create_parser().unwrap();
                push_at_byte_split(&mut parser, input, split);
                parser.finish(FinishReason::MaxTokens).unwrap();
                assert!(
                    !parser
                        .events()
                        .iter()
                        .any(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. })),
                    "incomplete input {input:?}, split {split}"
                );
            }
        }

        let stopped = "préface<|im_end|>overlap";
        for split in 0..=stopped.len() {
            let mut parser = plan
                .create_parser_with_stops(["<|im_end|>overlap"])
                .unwrap();
            push_at_byte_split(&mut parser, stopped, split);
            assert_eq!(
                event_text(parser.events(), false),
                "préface",
                "split {split}"
            );
            assert_eq!(
                parser.events().last(),
                Some(&SemanticEvent::Finished {
                    reason: FinishReason::StopSequence
                }),
                "split {split}"
            );
        }
    }

    #[test]
    fn declarative_object_spec_drives_grammar_and_split_independent_parsing() {
        let compiler = ConstraintCompiler::synthetic_for_tests();
        let parameters = DialectParameters::Declarative(&DECLARATIVE_OBJECT_SPEC);
        let plan = compiler
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                parameters,
                &[tool("first"), tool("second")],
                ToolChoice::Required,
                ParallelToolCallPolicy::Enabled {
                    max_calls: std::num::NonZeroUsize::new(2),
                },
                Vec::new(),
            )
            .unwrap();
        let output = concat!(
            "<think>why 🦀</think><text>hello</text><tools>",
            r#"<call>{"function":"first","input":{"value":1}}</call>"#,
            "\n",
            r#"<call>{"function":"second","input":{"value":2}}</call>"#,
            "</tools>",
        );
        assert!(accepts(&plan, output));
        assert!(!accepts(
            &plan,
            r#"<tools><call>{"function":"unknown","input":{"value":1}}</call></tools>"#
        ));
        assert_eq!(plan.auto_activation_trigger(), None);

        for split in (0..=output.len()).filter(|index| output.is_char_boundary(*index)) {
            let mut parser = plan.create_parser().unwrap();
            parser.push(&output[..split]).unwrap();
            parser.push(&output[split..]).unwrap();
            parser.finish(FinishReason::GrammarComplete).unwrap();
            assert_eq!(event_text(parser.events(), true), "why 🦀", "split {split}");
            assert_eq!(event_text(parser.events(), false), "hello", "split {split}");
            assert_eq!(
                arguments(parser.events()),
                [r#"{"value":1}"#, r#"{"value":2}"#],
                "split {split}"
            );
            assert_eq!(
                parser
                    .events()
                    .iter()
                    .filter(|event| matches!(event, SemanticEvent::ToolCallStart { .. }))
                    .count(),
                2,
                "split {split}"
            );
        }
    }

    #[test]
    fn declarative_json_objects_emit_start_and_argument_prefix_before_call_end() {
        let mut parser = DECLARATIVE_DIALECT
            .incremental_parser_state(DialectParameters::Declarative(&DECLARATIVE_OBJECT_SPEC))
            .unwrap();
        let mut sink = SemanticEventSink::default();

        parser
            .push(
                r#"<tools><call>{"function":"first","input":{"value":"#,
                &mut sink,
            )
            .unwrap();
        assert_eq!(
            sink.events(),
            &[
                SemanticEvent::ToolCallStart {
                    index: 0,
                    id: "call_0".into(),
                    name: "first".into(),
                },
                SemanticEvent::ToolArgumentsDelta {
                    index: 0,
                    json_fragment: r#"{"value":"#.into(),
                },
            ]
        );

        parser.push(r#"7}}</call></tools>"#, &mut sink).unwrap();
        assert_eq!(arguments(sink.events()), [r#"{"value":7}"#]);
        assert!(sink
            .events()
            .iter()
            .any(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. })));
    }

    #[test]
    fn declarative_json_lists_stream_when_call_id_precedes_arguments() {
        let mut parser = DECLARATIVE_DIALECT
            .incremental_parser_state(DialectParameters::Declarative(&MARKER_JSON_LIST_SPEC))
            .unwrap();
        let mut sink = SemanticEventSink::default();

        parser
            .push(
                r#"[TOOL_CALLS] [{"name":"lookup","id":"abc123456","arguments":{"value":"#,
                &mut sink,
            )
            .unwrap();
        assert_eq!(
            sink.events(),
            &[
                SemanticEvent::ToolCallStart {
                    index: 0,
                    id: "abc123456".into(),
                    name: "lookup".into(),
                },
                SemanticEvent::ToolArgumentsDelta {
                    index: 0,
                    json_fragment: r#"{"value":"#.into(),
                },
            ]
        );

        parser.push("7}}]", &mut sink).unwrap();
        assert_eq!(arguments(sink.events()), [r#"{"value":7}"#]);
        assert!(sink
            .events()
            .iter()
            .any(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. })));
    }

    #[test]
    fn structural_objects_normalize_and_stream_before_call_end() {
        let mut parser = DECLARATIVE_DIALECT
            .incremental_parser_state(DialectParameters::Declarative(
                &STRUCTURAL_CHANNEL_OBJECT_SPEC,
            ))
            .unwrap();
        let mut sink = SemanticEventSink::default();

        parser
            .push(
                "<|tool_call>call:lookup-place{count:2,place:<|\"|>Bog",
                &mut sink,
            )
            .unwrap();
        assert_eq!(
            sink.events(),
            &[
                SemanticEvent::ToolCallStart {
                    index: 0,
                    id: "call_0".into(),
                    name: "lookup-place".into(),
                },
                SemanticEvent::ToolArgumentsDelta {
                    index: 0,
                    json_fragment: r#"{"count":2,"place":"Bog"#.into(),
                },
            ]
        );

        parser.push("otá<|\"|>}<tool_call|>", &mut sink).unwrap();
        assert_eq!(
            arguments(sink.events()),
            [r#"{"count":2,"place":"Bogotá"}"#]
        );
        assert!(sink
            .events()
            .iter()
            .any(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. })));
    }

    #[test]
    fn exact_json_function_wrappers_are_configurable_parallel_and_split_independent() {
        let plan = ConstraintCompiler::synthetic_for_tests()
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                DialectParameters::Declarative(&JSON_FUNCTION_WRAPPER_SPEC),
                &[tool("first"), tool("second")],
                ToolChoice::Auto,
                ParallelToolCallPolicy::Enabled {
                    max_calls: std::num::NonZeroUsize::new(2),
                },
                Vec::new(),
            )
            .unwrap();
        let output = concat!(
            r#"{"type":"function","function":{"name":"first","arguments":{"value":1}}}"#,
            "\n",
            r#"{"type":"function","function":{"name":"second","arguments":{"value":2}}}"#,
        );
        assert_eq!(
            plan.auto_activation_trigger(),
            Some(r#"{"type":"function","function":"#)
        );
        assert!(accepts(&plan, output));
        for invalid in [
            r#"{"type":"other","function":{"name":"first","arguments":{"value":1}}}"#,
            r#"{"type":"function","function":{"name":"missing","arguments":{"value":1}}}"#,
            r#"{"type":"function","function":{"name":"first","arguments":{"value":"one"}}}"#,
            r#"{"type":"function","function":{"name":"first","arguments":{"value":1}}}{"type":"function","function":{"name":"second","arguments":{"value":2}}}"#,
        ] {
            assert!(!accepts(&plan, invalid), "{invalid}");
        }

        for split in 0..=output.len() {
            let mut parser = plan.create_parser().unwrap();
            push_at_byte_split(&mut parser, output, split);
            parser.finish(FinishReason::GrammarComplete).unwrap();
            assert_eq!(
                arguments(parser.events()),
                [r#"{"value":1}"#, r#"{"value":2}"#],
                "split {split}"
            );
        }
    }

    #[test]
    fn named_json_arguments_are_declarative_constrained_and_incremental() {
        let compiler = ConstraintCompiler::synthetic_for_tests();
        let parameters = DialectParameters::Declarative(&NAMED_JSON_ARGUMENTS_SPEC);
        let tools = [tool("first_tool"), tool("second-tool")];
        assert_eq!(
            DECLARATIVE_DIALECT
                .reasoning_template_kwarg(parameters)
                .unwrap(),
            "synthetic_thinking"
        );
        assert!(!DECLARATIVE_DIALECT
            .supports_tool_reasoning(parameters)
            .unwrap());
        let too_many = compiler
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                parameters,
                &[tool("first"), tool("second"), tool("third")],
                ToolChoice::Required,
                ParallelToolCallPolicy::Disabled,
                Vec::new(),
            )
            .unwrap_err();
        assert!(too_many.contains("at most 2 tools"), "{too_many}");
        let required = compiler
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                parameters,
                &tools,
                ToolChoice::Required,
                ParallelToolCallPolicy::Enabled {
                    max_calls: std::num::NonZeroUsize::new(2),
                },
                Vec::new(),
            )
            .unwrap();
        let output = concat!(
            "<calls><call>first_tool::json\n",
            r#"{"value":1}"#,
            "\n::end</call>|<call>second-tool::json\n",
            r#"{"value":2}"#,
            "\n::end</call></calls>",
        );
        assert!(accepts(&required, output));
        for invalid in [
            "<calls></calls>",
            "<calls><call>missing::json\n{\"value\":1}\n::end</call></calls>",
            "<calls><call>first_tool::json\n{\"value\":\"one\"}\n::end</call></calls>",
            "<calls><call>first_tool::json\n[]\n::end</call></calls>",
            "<calls><call>first_tool::{\"value\":1}\n::end</call></calls>",
            "<calls><call>first_tool::json\n{\"value\":1}</call></calls>",
            "<calls><call>first_tool::json\n{\"value\":1}\n::end</call>|</calls>",
        ] {
            assert!(!accepts(&required, invalid), "{invalid}");
        }

        let auto = compiler
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                parameters,
                &tools,
                ToolChoice::Auto,
                ParallelToolCallPolicy::Disabled,
                Vec::new(),
            )
            .unwrap();
        assert_eq!(auto.auto_activation_trigger(), Some("<calls>"));
        assert!(!accepts(&auto, output));
        assert!(accepts(
            &auto,
            "<calls><call>first_tool::json\n{\"value\":1}\n::end</call></calls>"
        ));

        let mut parser = required.create_parser().unwrap();
        parser
            .push("<calls><call>first_tool::json\n{\"value\":")
            .unwrap();
        assert_eq!(
            parser.events(),
            &[
                SemanticEvent::ToolCallStart {
                    index: 0,
                    id: "call_0".into(),
                    name: "first_tool".into(),
                },
                SemanticEvent::ToolArgumentsDelta {
                    index: 0,
                    json_fragment: "{\"value\":".into(),
                },
            ]
        );
        parser.push("1}\n::end</call></calls><stop>").unwrap();
        assert_eq!(
            parser.events(),
            &[
                SemanticEvent::ToolCallStart {
                    index: 0,
                    id: "call_0".into(),
                    name: "first_tool".into(),
                },
                SemanticEvent::ToolArgumentsDelta {
                    index: 0,
                    json_fragment: "{\"value\":".into(),
                },
                SemanticEvent::ToolArgumentsDelta {
                    index: 0,
                    json_fragment: "1}".into(),
                },
                SemanticEvent::ToolCallCompleted {
                    index: 0,
                    id: "call_0".into(),
                    name: "first_tool".into(),
                    arguments: serde_json::json!({"value":1}).as_object().unwrap().clone(),
                },
                SemanticEvent::Finished {
                    reason: FinishReason::StopSequence,
                },
            ]
        );

        for invalid_name in [
            "with.dot",
            "東京",
            "contains space",
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789___",
        ] {
            let error = compiler
                .compile_tool_plan(
                    &DECLARATIVE_DIALECT,
                    parameters,
                    &[tool(invalid_name)],
                    ToolChoice::Required,
                    ParallelToolCallPolicy::Disabled,
                    Vec::new(),
                )
                .unwrap_err();
            assert!(
                error.contains("ASCII letters") || error.contains("at most 64 bytes"),
                "{error}"
            );
        }

        let mut incomplete = required.create_parser().unwrap();
        incomplete
            .push("<calls><call>first_tool::json\n{\"value\":1")
            .unwrap();
        incomplete.finish(FinishReason::MaxTokens).unwrap();
        assert!(!incomplete
            .events()
            .iter()
            .any(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. })));

        let mut malformed = required.create_parser().unwrap();
        assert!(malformed
            .push("<calls><call>first_tool::json\n{\"value\":]}")
            .is_err());
    }

    #[test]
    fn kimi_named_call_ids_preserve_parallel_raw_identifiers() {
        let parameters =
            DialectParameters::Declarative(&crate::runtime::chat::KIMI_K2_NATIVE_TOOL_SPEC);
        let output = concat!(
            "<|tool_calls_section_begin|>",
            "<|tool_call_begin|>functions.weather:0",
            "<|tool_call_argument_begin|>{\"city\":\"Tokyo\"}<|tool_call_end|>",
            "<|tool_call_begin|>functions.news_feed:17",
            "<|tool_call_argument_begin|>{\"topic\":\"ML\"}<|tool_call_end|>",
            "<|tool_calls_section_end|>",
        );
        for split in 0..=output.len() {
            let mut parser = DECLARATIVE_DIALECT
                .incremental_parser_state(parameters)
                .unwrap();
            let mut sink = SemanticEventSink::default();
            parser.push(&output[..split], &mut sink).unwrap();
            parser.push(&output[split..], &mut sink).unwrap();
            parser.finish(&mut sink).unwrap();
            assert!(sink.events().contains(&SemanticEvent::ToolCallStart {
                index: 0,
                id: "functions.weather:0".into(),
                name: "weather".into(),
            }));
            assert!(sink.events().contains(&SemanticEvent::ToolCallStart {
                index: 1,
                id: "functions.news_feed:17".into(),
                name: "news_feed".into(),
            }));
            assert_eq!(
                arguments(sink.events()),
                [r#"{"city":"Tokyo"}"#, r#"{"topic":"ML"}"#]
            );
        }

        let mut parser = DECLARATIVE_DIALECT
            .incremental_parser_state(parameters)
            .unwrap();
        let mut sink = SemanticEventSink::default();
        assert!(parser
            .push(
                "<|tool_calls_section_begin|><|tool_call_begin|>functions.weather:-1<|tool_call_argument_begin|>{}",
                &mut sink,
            )
            .is_err());
    }

    #[test]
    fn runtime_plan_creates_independent_parser_instances() {
        let parameters = DialectParameters::Declarative(&DECLARATIVE_OBJECT_SPEC);
        let plan = ConstraintCompiler::synthetic_for_tests()
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                parameters,
                &[tool("first"), tool("second")],
                ToolChoice::Required,
                ParallelToolCallPolicy::Disabled,
                Vec::new(),
            )
            .unwrap();
        let first_output =
            r#"<tools><call>{"function":"first","input":{"value":1}}</call></tools>"#;
        let second_output =
            r#"<tools><call>{"function":"second","input":{"value":2}}</call></tools>"#;
        let mut first = plan.create_parser().unwrap();
        let mut second = plan.create_parser().unwrap();

        first.push(&first_output[..first_output.len() / 2]).unwrap();
        second.push(second_output).unwrap();
        second.finish(FinishReason::GrammarComplete).unwrap();
        first.push(&first_output[first_output.len() / 2..]).unwrap();
        first.finish(FinishReason::GrammarComplete).unwrap();

        assert_eq!(arguments(first.events()), [r#"{"value":1}"#]);
        assert_eq!(arguments(second.events()), [r#"{"value":2}"#]);
    }

    #[test]
    fn declarative_json_list_uses_exact_single_envelope_and_auto_trigger() {
        let compiler = ConstraintCompiler::synthetic_for_tests();
        let parameters = DialectParameters::Declarative(&DECLARATIVE_LIST_SPEC);
        let plan = compiler
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                parameters,
                &[tool("one")],
                ToolChoice::Auto,
                ParallelToolCallPolicy::Enabled {
                    max_calls: std::num::NonZeroUsize::new(2),
                },
                Vec::new(),
            )
            .unwrap();
        let output = r#"<batch><json>[{"op":"one","args":{"value":1}}, {"op":"one","args":{"value":2}}]</json></batch>"#;
        assert!(accepts(&plan, output));
        assert!(!accepts(
            &plan,
            r#"<batch><json>[{"op":"one","args":{"value":1}};{"op":"one","args":{"value":2}}]</json></batch>"#
        ));
        assert_eq!(plan.auto_activation_trigger(), Some("<batch>"));
        assert!(DECLARATIVE_DIALECT
            .required_structural_tokens(parameters)
            .unwrap()
            .is_empty());
        assert_eq!(
            DECLARATIVE_DIALECT.stop_sequences(parameters).unwrap(),
            &["</batch>"]
        );

        let mut parser = DECLARATIVE_DIALECT
            .incremental_parser_state(parameters)
            .unwrap();
        let mut sink = SemanticEventSink::default();
        for character in output.chars() {
            parser
                .push(character.encode_utf8(&mut [0; 4]), &mut sink)
                .unwrap();
        }
        parser.finish(&mut sink).unwrap();
        assert_eq!(
            arguments(sink.events()),
            [r#"{"value":1}"#, r#"{"value":2}"#]
        );

        let mut runtime_parser = plan.create_parser().unwrap();
        assert!(runtime_parser.push(output).unwrap());
        assert!(runtime_parser.is_finished());
        assert_eq!(
            arguments(runtime_parser.events()),
            [r#"{"value":1}"#, r#"{"value":2}"#]
        );
        assert!(runtime_parser.events().contains(&SemanticEvent::Finished {
            reason: FinishReason::StopSequence
        }));
    }

    #[test]
    fn declarative_grammar_uses_each_dynamically_resolved_structural_token_id() {
        let plan = ConstraintCompiler::synthetic_for_tests()
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                DialectParameters::Declarative(&STRUCTURAL_MARKER_SPEC),
                &[tool("lookup")],
                ToolChoice::Required,
                ParallelToolCallPolicy::Disabled,
                vec![250],
            )
            .unwrap();
        let mut literal_state = plan.generation_constraint().unwrap().grammar_state();
        assert!(literal_state.commit(u32::from(b'[')).is_err());
        let mut state = plan.generation_constraint().unwrap().grammar_state();
        state.commit(250).unwrap();
        for byte in br#"[{"name":"lookup","arguments":{"value":1},"id":"abc123456"}]"# {
            state.commit(u32::from(*byte)).unwrap();
        }
        assert!(state.is_complete().unwrap());
    }

    #[test]
    fn marker_json_list_constraints_and_events_cover_protocol_boundaries() {
        let rich_tool = json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "places": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": ["Bogotá", "Zürich", "東京"]
                            },
                            "minItems": 1,
                            "maxItems": 2
                        },
                        "options": {
                            "type": "object",
                            "properties": {
                                "mode": {
                                    "type": "string",
                                    "enum": ["literal", "escaped"]
                                },
                                "note": {"type": "string"},
                                "flags": {
                                    "type": "array",
                                    "items": {"type": "boolean"},
                                    "maxItems": 2
                                }
                            },
                            "required": ["mode", "note", "flags"],
                            "additionalProperties": false
                        }
                    },
                    "required": ["places", "options"],
                    "additionalProperties": false
                }
            }
        });
        let parameters = DialectParameters::Declarative(&MARKER_JSON_LIST_SPEC);
        let compiler = ConstraintCompiler::synthetic_for_tests();
        let parallel = compiler
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                parameters,
                std::slice::from_ref(&rich_tool),
                ToolChoice::Required,
                ParallelToolCallPolicy::Enabled {
                    max_calls: std::num::NonZeroUsize::new(2),
                },
                Vec::new(),
            )
            .unwrap();
        let output = concat!(
            "[TOOL_CALLS] [",
            r#"{"name":"lookup","arguments":{"places":["Bogotá","東京"],"options":{"mode":"escaped","note":"quote: \" slash: \\","flags":[true,false]}},"id":"abc123456"}"#,
            ", ",
            r#"{"name":"lookup","arguments":{"places":["Zürich"],"options":{"mode":"literal","note":"🦀","flags":[]}},"id":"xyz987654"}"#,
            "]",
        );
        assert!(accepts(&parallel, output));
        for invalid in [
            r#"[TOOL_CALLS] []"#,
            r#"[TOOL_CALLS] [{"name":"missing","arguments":{"places":["Bogotá"],"options":{"mode":"literal","note":"","flags":[]}},"id":"abc123456"}]"#,
            r#"[TOOL_CALLS] [{"name":"lookup","arguments":{"places":["invalid"],"options":{"mode":"literal","note":"","flags":[]}},"id":"abc123456"}]"#,
            r#"[TOOL_CALLS] [{"name":"lookup","arguments":{"places":["Bogotá","Zürich","東京"],"options":{"mode":"literal","note":"","flags":[]}},"id":"abc123456"}]"#,
            r#"[TOOL_CALLS] [{"name":"lookup","arguments":{"places":["Bogotá"],"options":{"mode":"invalid","note":"","flags":[]}},"id":"abc123456"}]"#,
            r#"[TOOL_CALLS] [{"name":"lookup","arguments":{"places":["Bogotá"],"options":{"mode":"literal","note":"","flags":[]}},"id":"short"}]"#,
            r#"[TOOL_CALLS] [{"name":"lookup","arguments":{"places":["Bogotá"],"options":{"mode":"literal","note":"","flags":[]}},"id":"abc123456"}, ]"#,
            r#"[TOOL_CALLS] [{"name":"lookup","arguments":{"places":["Bogotá"],"options":{"mode":"literal","note":"","flags":[]}},"id":"abc123456"} {"name":"lookup","arguments":{"places":["Zürich"],"options":{"mode":"literal","note":"","flags":[]}},"id":"xyz987654"}]"#,
            r#"[TOOL_CALLS] {"name":"lookup","arguments":{},"id":"abc123456"}"#,
        ] {
            assert!(!accepts(&parallel, invalid), "{invalid}");
        }

        let single = compiler
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                parameters,
                std::slice::from_ref(&rich_tool),
                ToolChoice::Required,
                ParallelToolCallPolicy::Disabled,
                Vec::new(),
            )
            .unwrap();
        assert!(!accepts(&single, output));
        let one_call = r#"[TOOL_CALLS] [{"name":"lookup","arguments":{"places":["東京"],"options":{"mode":"literal","note":"","flags":[]}},"id":"one123456"}]"#;
        assert!(accepts(&single, one_call));

        let auto = compiler
            .compile_tool_plan(
                &DECLARATIVE_DIALECT,
                parameters,
                &[rich_tool],
                ToolChoice::Auto,
                ParallelToolCallPolicy::Enabled {
                    max_calls: std::num::NonZeroUsize::new(2),
                },
                Vec::new(),
            )
            .unwrap();
        assert_eq!(auto.auto_activation_trigger(), Some("[TOOL_CALLS] "));
        assert!(!accepts(&auto, "[TOOL_CALLS] []"));

        let stopped_output = format!("{output}</s>");
        for split in 0..=stopped_output.len() {
            let mut parser = parallel.create_parser().unwrap();
            push_at_byte_split(&mut parser, &stopped_output, split);
            assert_eq!(
                parser.events(),
                &[
                    SemanticEvent::ToolCallStart {
                        index: 0,
                        id: "abc123456".into(),
                        name: "lookup".into(),
                    },
                    SemanticEvent::ToolArgumentsDelta {
                        index: 0,
                        json_fragment: r#"{"places":["Bogotá","東京"],"options":{"mode":"escaped","note":"quote: \" slash: \\","flags":[true,false]}}"#.into(),
                    },

                    SemanticEvent::ToolCallCompleted {
                        index: 0, id: "abc123456".into(), name: "lookup".into(),
                        arguments: serde_json::json!({"places":["Bogotá","東京"],"options":{"mode":"escaped","note":"quote: \" slash: \\","flags":[true,false]}}).as_object().unwrap().clone(),
                    },
                    SemanticEvent::ToolCallStart {
                        index: 1,
                        id: "xyz987654".into(),
                        name: "lookup".into(),
                    },
                    SemanticEvent::ToolArgumentsDelta {
                        index: 1,
                        json_fragment: r#"{"places":["Zürich"],"options":{"mode":"literal","note":"🦀","flags":[]}}"#.into(),
                    },

                    SemanticEvent::ToolCallCompleted {
                        index: 1, id: "xyz987654".into(), name: "lookup".into(),
                        arguments: serde_json::json!({"places":["Zürich"],"options":{"mode":"literal","note":"🦀","flags":[]}}).as_object().unwrap().clone(),
                    },
                    SemanticEvent::Finished {
                        reason: FinishReason::StopSequence,
                    },
                ],
                "split {split}"
            );
            assert!(parser.events().iter().all(|event| !matches!(
                event,
                SemanticEvent::TextDelta(text)
                    if text.contains("[TOOL_CALLS]") || text.contains("</s>")
            )));
        }

        for incomplete in [
            "[TOOL_CALLS]",
            "[TOOL_CALLS] [",
            r#"[TOOL_CALLS] [{"name":"lookup""#,
            r#"[TOOL_CALLS] [{"name":"lookup","arguments":{"places":["Bogotá"],"options":{"mode":"literal","note":"","flags":[]}},"id":"abc123456"}"#,
        ] {
            for split in 0..=incomplete.len() {
                let mut parser = parallel.create_parser().unwrap();
                push_at_byte_split(&mut parser, incomplete, split);
                parser.finish(FinishReason::MaxTokens).unwrap();
                assert!(
                    !parser
                        .events()
                        .iter()
                        .any(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. })),
                    "{incomplete:?}, split {split}"
                );
            }
        }

        for malformed in [
            r#"[TOOL_CALLS] [{"name":"lookup","arguments":{"note":"東京"},"id":"abc123456"}, ]</s>"#,
            r#"[TOOL_CALLS] [{"name":"lookup","arguments":{"note":"🦀"},"id":"abc123456"} {"name":"lookup","arguments":{},"id":"xyz987654"}]</s>"#,
        ] {
            for split in 0..=malformed.len() {
                let mut parser = parallel.create_parser().unwrap();
                assert!(
                    try_push_at_byte_split(&mut parser, malformed, split).is_err(),
                    "{malformed}, split {split}"
                );
            }
        }

        let mut caller_stopped = auto.create_parser_with_stops(["<caller-stop>"]).unwrap();
        caller_stopped
            .push("ordinary answer<caller-stop>hidden")
            .unwrap();
        assert_eq!(
            caller_stopped.events(),
            &[
                SemanticEvent::TextDelta("ordinary answer".into()),
                SemanticEvent::Finished {
                    reason: FinishReason::StopSequence,
                },
            ]
        );
    }
}
