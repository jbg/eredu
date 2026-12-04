//! Protocol-independent semantic streaming.
//!
//! This module defines the events consumed by API adapters. The parsing
//! machinery deliberately knows nothing about a model family: format profiles
//! supply parsers and ordinary generation supplies committed tokenizer ids.

use oi_kit_inference_core::generation::{
    FinishReason, GenerationCancellationToken, GenerationSequence, SemanticEvent,
    TokenTerminalSignals,
};
use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::num::NonZeroUsize;

mod snapshot;

/// Canonical parser-owned representation of a tool call being assembled.
#[derive(Debug, Clone, PartialEq, Eq)]
struct InProgressToolCall {
    index: usize,
    id: String,
    name: String,
    arguments: String,
}

impl InProgressToolCall {
    fn new(index: usize, id: String, name: String) -> Self {
        Self {
            index,
            id,
            name,
            arguments: String::new(),
        }
    }

    fn start_event(&self) -> SemanticEvent {
        SemanticEvent::ToolCallStart {
            index: self.index,
            id: self.id.clone(),
            name: self.name.clone(),
        }
    }

    fn append_arguments(&mut self, fragment: &str) -> SemanticEvent {
        self.arguments.push_str(fragment);
        SemanticEvent::ToolArgumentsDelta {
            index: self.index,
            json_fragment: fragment.to_owned(),
        }
    }
}

/// Token decoder used before UTF-8 assembly and protocol parsing.
///
/// Backends decide how ordinary tokenizer pieces become raw bytes. The
/// `preserve_special` flag is true only for profile-designated structural token
/// IDs, including atomic user-defined tokens; unrelated tokenizer specials can
/// therefore remain skipped.
pub(crate) trait TokenDecoderBackend {
    type Error;

    /// Complete copied decoder state; unknown disables facade snapshots.
    fn snapshot_storage_bytes(&self) -> Option<u64> {
        None
    }

    /// Conservative future decoder storage and total bytes delivered to parsing
    /// through a finite generated-token limit, including structural spellings.
    fn continuation_storage_bounds(&self, _max_tokens: u64) -> Option<(u64, u64)> {
        None
    }

    fn decode_token(
        &mut self,
        token_id: u32,
        preserve_special: bool,
    ) -> Result<Vec<u8>, Self::Error>;

    fn finish(&mut self) -> Result<Vec<u8>, Self::Error> {
        Ok(Vec::new())
    }
}

/// A raw decoded token with its structural identity retained.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RawToken {
    token_id: u32,
    bytes: Vec<u8>,
    structural: bool,
    structural_spelling: Option<String>,
}

/// Decodes raw token pieces while retaining designated structural identities.
#[derive(Clone)]
pub(crate) struct RawTokenDecoder<D> {
    backend: D,
    structural_token_ids: BTreeSet<u32>,
    structural_token_spellings: HashMap<u32, String>,
}

impl<D> RawTokenDecoder<D>
where
    D: TokenDecoderBackend,
{
    #[cfg(test)]
    pub(crate) fn new(backend: D, structural_token_ids: impl IntoIterator<Item = u32>) -> Self {
        Self {
            backend,
            structural_token_ids: structural_token_ids.into_iter().collect(),
            structural_token_spellings: HashMap::new(),
        }
    }

    pub(crate) fn with_structural_tokens(
        backend: D,
        structural_tokens: impl IntoIterator<Item = (u32, String)>,
    ) -> Self {
        let structural_token_spellings = structural_tokens.into_iter().collect::<HashMap<_, _>>();
        Self {
            backend,
            structural_token_ids: structural_token_spellings.keys().copied().collect(),
            structural_token_spellings,
        }
    }

    fn push(&mut self, token_id: u32) -> Result<RawToken, D::Error> {
        let structural = self.structural_token_ids.contains(&token_id);
        let structural_spelling = self.structural_token_spellings.get(&token_id).cloned();
        let mut bytes = self.backend.decode_token(token_id, structural)?;
        // Explicit structural spellings are delivered through `structural`,
        // not as ordinary decoded text. This matters for added tokens which
        // are atomic protocol delimiters but are not tokenizer "specials".
        if structural_spelling.is_some() {
            bytes.clear();
        }
        Ok(RawToken {
            token_id,
            bytes,
            structural,
            structural_spelling,
        })
    }

    fn finish(&mut self) -> Result<Vec<u8>, D::Error> {
        self.backend.finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Utf8BufferError {
    Invalid { valid_up_to: usize },
    Incomplete,
}

impl fmt::Display for Utf8BufferError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid { valid_up_to } => {
                write!(formatter, "invalid UTF-8 after byte {valid_up_to}")
            }
            Self::Incomplete => formatter.write_str("incomplete UTF-8 at end of stream"),
        }
    }
}

/// Buffers byte-fallback pieces until a complete UTF-8 prefix is available.
#[derive(Debug, Default, Clone)]
struct Utf8Buffer {
    pending: Vec<u8>,
}

impl Utf8Buffer {
    fn push(&mut self, bytes: &[u8]) -> Result<String, Utf8BufferError> {
        self.pending.extend_from_slice(bytes);

        match std::str::from_utf8(&self.pending) {
            Ok(text) => {
                let text = text.to_owned();
                self.pending.clear();
                Ok(text)
            }
            Err(error) if error.error_len().is_none() => {
                let valid_up_to = error.valid_up_to();
                let valid = String::from_utf8(self.pending[..valid_up_to].to_vec())
                    .expect("from_utf8 reported this prefix as valid");
                self.pending.drain(..valid_up_to);
                Ok(valid)
            }
            Err(error) => Err(Utf8BufferError::Invalid {
                valid_up_to: error.valid_up_to(),
            }),
        }
    }

    fn finish(self) -> Result<(), Utf8BufferError> {
        if self.pending.is_empty() {
            Ok(())
        } else {
            Err(Utf8BufferError::Incomplete)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StopMatch {
    visible: String,
    matched: Option<String>,
}

/// Incremental multi-pattern stop matcher with overlap-safe lookbehind.
///
/// Bytes that might still become a stop remain private. Once a complete stop
/// matches, neither it nor any following bytes can become visible.
#[derive(Debug, Clone)]
struct StopMatcher {
    stops: Vec<Vec<u8>>,
    pending: Vec<u8>,
    matched: bool,
}

impl StopMatcher {
    fn new<'a, 'b>(
        profile_stops: impl IntoIterator<Item = &'a str>,
        caller_stops: impl IntoIterator<Item = &'b str>,
    ) -> Self {
        let mut stops = Vec::new();
        for stop in profile_stops {
            if !stop.is_empty() && !stops.iter().any(|existing| existing == stop.as_bytes()) {
                stops.push(stop.as_bytes().to_vec());
            }
        }
        for stop in caller_stops {
            if !stop.is_empty() && !stops.iter().any(|existing| existing == stop.as_bytes()) {
                stops.push(stop.as_bytes().to_vec());
            }
        }
        Self {
            stops,
            pending: Vec::new(),
            matched: false,
        }
    }

    fn push(&mut self, text: &str) -> StopMatch {
        if self.matched {
            return StopMatch {
                visible: String::new(),
                matched: None,
            };
        }

        self.pending.extend_from_slice(text.as_bytes());
        if let Some((position, stop_index)) = self.first_match() {
            let visible = String::from_utf8(self.pending[..position].to_vec())
                .expect("stop matching preserves UTF-8 boundaries");
            let matched = String::from_utf8(self.stops[stop_index].clone())
                .expect("stop sequences are valid UTF-8");
            self.pending.clear();
            self.matched = true;
            return StopMatch {
                visible,
                matched: Some(matched),
            };
        }

        let lookbehind = self.longest_possible_stop_prefix();
        let visible_len = self.pending.len() - lookbehind;
        let visible = String::from_utf8(self.pending[..visible_len].to_vec())
            .expect("stop matching preserves UTF-8 boundaries");
        self.pending.drain(..visible_len);
        StopMatch {
            visible,
            matched: None,
        }
    }

    fn finish(&mut self) -> String {
        if self.matched {
            return String::new();
        }
        String::from_utf8(std::mem::take(&mut self.pending))
            .expect("stop matching preserves UTF-8 boundaries")
    }

    fn first_match(&self) -> Option<(usize, usize)> {
        (0..self.pending.len()).find_map(|position| {
            self.stops
                .iter()
                .position(|stop| self.pending[position..].starts_with(stop))
                .map(|index| (position, index))
        })
    }

    fn longest_possible_stop_prefix(&self) -> usize {
        let max = self
            .stops
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or_default()
            .min(self.pending.len());
        (1..=max)
            .rev()
            .find(|&length| {
                self.stops
                    .iter()
                    .any(|stop| stop.starts_with(&self.pending[self.pending.len() - length..]))
            })
            .unwrap_or_default()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PatternKind {
    Trigger,
    #[cfg(test)]
    Tag,
    #[cfg(test)]
    Delimiter,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PatternPiece {
    Text(String),
    Match { index: usize, kind: PatternKind },
}

/// Buffers suffixes that could be partial triggers, tags, or delimiters.
#[derive(Debug, Clone)]
pub(crate) struct PartialPatternBuffer {
    patterns: Vec<(PatternKind, Vec<u8>)>,
    pending: Vec<u8>,
}

impl PartialPatternBuffer {
    pub(crate) fn new(patterns: impl IntoIterator<Item = (PatternKind, &'static str)>) -> Self {
        Self {
            patterns: patterns
                .into_iter()
                .filter(|(_, pattern)| !pattern.is_empty())
                .map(|(kind, pattern)| (kind, pattern.as_bytes().to_vec()))
                .collect(),
            pending: Vec::new(),
        }
    }

    pub(crate) fn push(&mut self, text: &str) -> Vec<PatternPiece> {
        self.pending.extend_from_slice(text.as_bytes());
        let mut pieces = Vec::new();

        loop {
            let Some((position, index)) = self.first_match() else {
                let lookbehind = self.longest_possible_prefix();
                let visible_len = self.pending.len() - lookbehind;
                if visible_len > 0 {
                    pieces.push(PatternPiece::Text(
                        String::from_utf8(self.pending[..visible_len].to_vec())
                            .expect("pattern matching preserves UTF-8 boundaries"),
                    ));
                    self.pending.drain(..visible_len);
                }
                break;
            };

            if position > 0 {
                pieces.push(PatternPiece::Text(
                    String::from_utf8(self.pending[..position].to_vec())
                        .expect("pattern matching preserves UTF-8 boundaries"),
                ));
            }
            let pattern_len = self.patterns[index].1.len();
            self.pending.drain(..position + pattern_len);
            pieces.push(PatternPiece::Match {
                index,
                kind: self.patterns[index].0,
            });
        }
        pieces
    }

    pub(crate) fn finish(&mut self) -> Option<String> {
        if self.pending.is_empty() {
            None
        } else {
            Some(
                String::from_utf8(std::mem::take(&mut self.pending))
                    .expect("pattern matching preserves UTF-8 boundaries"),
            )
        }
    }

    fn first_match(&self) -> Option<(usize, usize)> {
        for position in 0..self.pending.len() {
            if let Some(index) = self
                .patterns
                .iter()
                .position(|(_, pattern)| self.pending[position..].starts_with(pattern))
            {
                return Some((position, index));
            }
        }
        None
    }

    fn longest_possible_prefix(&self) -> usize {
        let max = self
            .patterns
            .iter()
            .map(|(_, pattern)| pattern.len())
            .max()
            .unwrap_or_default()
            .min(self.pending.len());
        (1..=max)
            .rev()
            .find(|&length| {
                self.patterns.iter().any(|(_, pattern)| {
                    pattern.starts_with(&self.pending[self.pending.len() - length..])
                })
            })
            .unwrap_or_default()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum JsonFragmentError {
    MissingContainer,
    TrailingData,
}

/// Incrementally identifies one complete JSON object or array.
#[derive(Debug, Default, Clone)]
pub(crate) struct JsonFragmentBuffer {
    fragment: String,
    depth: usize,
    in_string: bool,
    escaped: bool,
    started: bool,
    complete: bool,
}

impl JsonFragmentBuffer {
    /// Appends input and returns `(consumed_bytes, complete)`.
    pub(crate) fn push(&mut self, input: &str) -> Result<(usize, bool), JsonFragmentError> {
        if self.complete {
            return if input.is_empty() {
                Ok((0, true))
            } else {
                Err(JsonFragmentError::TrailingData)
            };
        }

        let mut consumed = 0;
        for character in input.chars() {
            let character_len = character.len_utf8();
            if !self.started {
                if character.is_whitespace() {
                    self.fragment.push(character);
                    consumed += character_len;
                    continue;
                }
                if !matches!(character, '{' | '[') {
                    return Err(JsonFragmentError::MissingContainer);
                }
                self.started = true;
                self.depth = 1;
                self.fragment.push(character);
                consumed += character_len;
                continue;
            }

            self.fragment.push(character);
            consumed += character_len;
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if character == '\\' {
                    self.escaped = true;
                } else if character == '"' {
                    self.in_string = false;
                }
                continue;
            }

            match character {
                '"' => self.in_string = true,
                '{' | '[' => self.depth += 1,
                '}' | ']' => {
                    self.depth -= 1;
                    if self.depth == 0 {
                        self.complete = true;
                        break;
                    }
                }
                _ => {}
            }
        }

        Ok((consumed, self.complete))
    }

    pub(crate) fn fragment(&self) -> &str {
        &self.fragment
    }

    #[cfg(test)]
    fn is_complete(&self) -> bool {
        self.complete
    }
}

/// Sink offered to protocol parsers so semantic state and emitted events stay
/// synchronized.
#[derive(Debug, Clone)]
pub(crate) struct SemanticEventSink {
    events: Vec<SemanticEvent>,
    active_tool_call: Option<InProgressToolCall>,
    next_tool_index: usize,
    tool_calls_enabled: bool,
    tool_schemas: Option<crate::runtime::chat::tool_schema::ToolSchemas>,
    tool_names: crate::runtime::chat::ToolNameMap,
}

impl Default for SemanticEventSink {
    fn default() -> Self {
        Self {
            events: Vec::new(),
            active_tool_call: None,
            next_tool_index: 0,
            tool_calls_enabled: true,
            tool_schemas: None,
            tool_names: Default::default(),
        }
    }
}

impl SemanticEventSink {
    #[cfg(test)]
    pub(crate) fn events(&self) -> &[SemanticEvent] {
        &self.events
    }

    pub(crate) fn reasoning(&mut self, delta: impl Into<String>) {
        let delta = delta.into();
        if !delta.is_empty() {
            self.events.push(SemanticEvent::ReasoningDelta(delta));
        }
    }

    pub(crate) fn text(&mut self, delta: impl Into<String>) {
        let delta = delta.into();
        if !delta.is_empty() {
            self.events.push(SemanticEvent::TextDelta(delta));
        }
    }

    pub(crate) fn next_tool_index(&self) -> usize {
        self.next_tool_index
    }

    pub(crate) fn start_tool_call(&mut self, id: String, name: String) {
        debug_assert!(self.active_tool_call.is_none());
        let call = InProgressToolCall::new(self.next_tool_index, id, name);
        self.next_tool_index += 1;
        if !self.tool_calls_enabled {
            return;
        }
        let mut event = call.start_event();
        if let SemanticEvent::ToolCallStart { name, .. } = &mut event {
            if let Some(original) = self.tool_names.original(name) {
                *name = original.to_owned();
            }
        }
        self.events.push(event);
        self.active_tool_call = Some(call);
    }

    pub(crate) fn tool_arguments(&mut self, fragment: &str) {
        if !self.tool_calls_enabled || fragment.is_empty() {
            return;
        }
        let event = self
            .active_tool_call
            .as_mut()
            .expect("arguments require an active tool call")
            .append_arguments(fragment);
        self.events.push(event);
    }

    pub(crate) fn end_tool_call(&mut self) -> Result<(), String> {
        if !self.tool_calls_enabled {
            return Ok(());
        }
        let call = self
            .active_tool_call
            .as_ref()
            .expect("tool end requires an active call");
        // Framing and JSON syntax failures remain fatal. A closed object with
        // invalid application arguments is a rejected call the host can return
        // to the model, without weakening the executable-completion contract.
        let arguments = serde_json::Value::Object(
            crate::runtime::chat::tool_schema::parse_arguments(&call.name, &call.arguments)?,
        );
        let rejection = self
            .tool_schemas
            .as_ref()
            .and_then(|schemas| schemas.validate(&call.name, &arguments).err());
        let serde_json::Value::Object(arguments) = arguments else {
            unreachable!()
        };
        let call = self.active_tool_call.take().expect("closed active call");
        let name = self
            .tool_names
            .original(&call.name)
            .unwrap_or(&call.name)
            .to_owned();
        self.events.push(if let Some(error) = rejection {
            SemanticEvent::ToolCallRejected {
                index: call.index,
                id: call.id,
                name,
                arguments,
                error,
            }
        } else {
            SemanticEvent::ToolCallCompleted {
                index: call.index,
                id: call.id,
                name,
                arguments,
            }
        });
        Ok(())
    }

    fn finish(&mut self, reason: FinishReason) {
        self.events.push(SemanticEvent::Finished { reason });
    }
}

/// Incremental parser contract implemented by an exact format profile.
pub(crate) trait ProtocolParser: Send {
    type Error;

    /// Logical live state copied by `fork_box`, including buffered owned data.
    fn snapshot_storage_bytes(&self) -> Option<u64> {
        None
    }

    /// Additional logical storage sufficient for a finite continuation whose
    /// complete decoded/structural input is at most `input_bytes`. This includes
    /// initially absent parsing states; unknown custom parsers disable branches.
    fn continuation_storage_bytes(&self, _input_bytes: u64) -> Option<u64> {
        None
    }

    /// Owned semantic events retained by speculative staging through a finite
    /// decoded-input/token horizon. This is separate from parser live storage:
    /// ordinary delivery drains events immediately, speculative forks do not.
    fn continuation_event_storage_bytes(&self, _input_bytes: u64, _tokens: u64) -> Option<u64> {
        None
    }

    /// Copies exact incremental state without reparsing history or emitting
    /// events. Custom parsers must explicitly implement independent state copying.
    fn fork_box(&self) -> Result<Box<dyn ProtocolParser<Error = Self::Error>>, String> {
        Err("semantic parser does not support exact in-process snapshots".into())
    }

    fn push(&mut self, text: &str, sink: &mut SemanticEventSink) -> Result<(), Self::Error>;

    /// Handles one tokenizer-confirmed atomic added token.
    ///
    /// Text-oriented protocols retain their existing behavior through this
    /// default implementation. Structural protocols override this method and
    /// branch on `token_id`, so ordinary decoded text that resembles a marker
    /// cannot change parser state.
    fn structural(
        &mut self,
        _token_id: u32,
        spelling: &str,
        sink: &mut SemanticEventSink,
    ) -> Result<(), Self::Error> {
        self.push(spelling, sink)
    }

    /// Handles a stop sequence matched by the shared stream engine.
    ///
    /// Dialects whose terminal marker carries protocol meaning can override
    /// this without taking ownership of stop matching.
    fn stop(&mut self, _sequence: &str, sink: &mut SemanticEventSink) -> Result<(), Self::Error> {
        self.finish(sink)
    }

    fn finish(&mut self, sink: &mut SemanticEventSink) -> Result<(), Self::Error>;
}

impl<P> ProtocolParser for Box<P>
where
    P: ProtocolParser + ?Sized,
{
    type Error = P::Error;

    fn snapshot_storage_bytes(&self) -> Option<u64> {
        (**self).snapshot_storage_bytes()
    }

    fn continuation_storage_bytes(&self, input_bytes: u64) -> Option<u64> {
        (**self).continuation_storage_bytes(input_bytes)
    }

    fn continuation_event_storage_bytes(&self, input_bytes: u64, tokens: u64) -> Option<u64> {
        (**self).continuation_event_storage_bytes(input_bytes, tokens)
    }

    fn fork_box(&self) -> Result<Box<dyn ProtocolParser<Error = Self::Error>>, String> {
        (**self).fork_box()
    }

    fn push(&mut self, text: &str, sink: &mut SemanticEventSink) -> Result<(), Self::Error> {
        (**self).push(text, sink)
    }

    fn structural(
        &mut self,
        token_id: u32,
        spelling: &str,
        sink: &mut SemanticEventSink,
    ) -> Result<(), Self::Error> {
        (**self).structural(token_id, spelling, sink)
    }

    fn stop(&mut self, sequence: &str, sink: &mut SemanticEventSink) -> Result<(), Self::Error> {
        (**self).stop(sequence, sink)
    }

    fn finish(&mut self, sink: &mut SemanticEventSink) -> Result<(), Self::Error> {
        (**self).finish(sink)
    }
}

/// Applies stop matching before any bytes can reach a protocol parser.
struct SemanticStream<P> {
    parser: P,
    stops: StopMatcher,
    structural_stops: BTreeSet<String>,
    sink: SemanticEventSink,
    finished: bool,
}

impl<P> SemanticStream<P>
where
    P: ProtocolParser,
{
    fn new<'a, 'b>(
        parser: P,
        profile_stops: impl IntoIterator<Item = &'a str>,
        caller_stops: impl IntoIterator<Item = &'b str>,
        structural_stop_spellings: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        let structural_stops = structural_stop_spellings
            .into_iter()
            .map(str::to_owned)
            .collect::<BTreeSet<_>>();
        Self {
            parser,
            stops: StopMatcher::new(
                profile_stops
                    .into_iter()
                    .filter(|stop| !structural_stops.contains(*stop)),
                caller_stops,
            ),
            structural_stops,
            sink: SemanticEventSink::default(),
            finished: false,
        }
    }

    /// Returns true when a stop matched and the caller should halt decoding.
    fn push(&mut self, text: &str) -> Result<bool, P::Error> {
        if self.finished {
            return Ok(true);
        }

        let stop_match = self.stops.push(text);
        self.parser.push(&stop_match.visible, &mut self.sink)?;
        if let Some(sequence) = stop_match.matched {
            self.parser.stop(&sequence, &mut self.sink)?;
            self.sink.finish(FinishReason::StopSequence);
            self.finished = true;
        }
        Ok(self.finished)
    }

    fn structural(&mut self, token_id: u32, spelling: &str) -> Result<bool, P::Error> {
        if self.finished {
            return Ok(true);
        }

        let visible = self.stops.finish();
        self.parser.push(&visible, &mut self.sink)?;
        if self.structural_stops.contains(spelling) {
            self.parser.stop(spelling, &mut self.sink)?;
            self.sink.finish(FinishReason::StopSequence);
            self.finished = true;
        } else {
            self.parser.structural(token_id, spelling, &mut self.sink)?;
        }
        Ok(self.finished)
    }

    fn finish(&mut self, reason: FinishReason) -> Result<(), P::Error> {
        if self.finished {
            return Ok(());
        }
        let visible = self.stops.finish();
        self.parser.push(&visible, &mut self.sink)?;
        self.parser.finish(&mut self.sink)?;
        self.sink.finish(reason);
        self.finished = true;
        Ok(())
    }

    /// Cancels without flushing lookbehind or asking the protocol parser to
    /// close incomplete structures.
    fn cancel(&mut self) {
        if self.finished {
            return;
        }
        self.sink.finish(FinishReason::Cancelled);
        self.finished = true;
    }

    #[cfg(test)]
    fn events(&self) -> &[SemanticEvent] {
        &self.sink.events
    }
}

/// Stateless text delivery; the shared stream owns stops and terminal events.
struct TextParser;

impl ProtocolParser for TextParser {
    type Error = String;

    fn snapshot_storage_bytes(&self) -> Option<u64> {
        Some(0)
    }

    fn continuation_storage_bytes(&self, _: u64) -> Option<u64> {
        Some(0)
    }

    fn continuation_event_storage_bytes(&self, input_bytes: u64, tokens: u64) -> Option<u64> {
        // A structural token can flush stop lookbehind and emit its spelling.
        // Include final decoder/stop flushes and terminal delivery as well as
        // geometric Vec/String capacity above logical payload.
        tokens
            .checked_mul(2)?
            .checked_add(3)?
            .checked_mul(std::mem::size_of::<SemanticEvent>() as u64)?
            .checked_add(input_bytes)?
            .checked_mul(2)
    }

    fn fork_box(&self) -> Result<Box<dyn ProtocolParser<Error = String>>, String> {
        Ok(Box::new(Self))
    }

    fn push(&mut self, text: &str, sink: &mut SemanticEventSink) -> Result<(), String> {
        sink.text(text);
        Ok(())
    }

    fn finish(&mut self, _: &mut SemanticEventSink) -> Result<(), String> {
        Ok(())
    }
}

/// Independent text or protocol parsing state for one prepared generation.
pub(crate) struct ToolRuntimeParser {
    stream: SemanticStream<Box<dyn ProtocolParser<Error = String>>>,
}

impl fmt::Debug for ToolRuntimeParser {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ToolRuntimeParser")
            .field("finished", &self.stream.finished)
            .field("event_count", &self.stream.sink.events.len())
            .finish_non_exhaustive()
    }
}

impl ToolRuntimeParser {
    pub(crate) fn text<'a>(caller_stops: impl IntoIterator<Item = &'a str>) -> Self {
        let mut parser =
            Self::new_with_structural_stops(Box::new(TextParser), [], caller_stops, []);
        parser.stream.sink.tool_calls_enabled = false;
        parser
    }

    /// Preserves lookbehind, partial protocol state, terminal state and delivery.
    pub(crate) fn fork(&self) -> Result<Self, String> {
        Ok(Self {
            stream: SemanticStream {
                parser: self.stream.parser.fork_box()?,
                stops: self.stream.stops.clone(),
                structural_stops: self.stream.structural_stops.clone(),
                sink: self.stream.sink.clone(),
                finished: self.stream.finished,
            },
        })
    }

    #[cfg(test)]
    pub(crate) fn new<'a, 'b>(
        parser: Box<dyn ProtocolParser<Error = String>>,
        profile_stops: impl IntoIterator<Item = &'a str>,
        caller_stops: impl IntoIterator<Item = &'b str>,
    ) -> Self {
        Self::new_with_structural_stops(parser, profile_stops, caller_stops, std::iter::empty())
    }

    pub(crate) fn new_with_structural_stops<'a, 'b>(
        parser: Box<dyn ProtocolParser<Error = String>>,
        profile_stops: impl IntoIterator<Item = &'a str>,
        caller_stops: impl IntoIterator<Item = &'b str>,
        structural_stop_spellings: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        Self {
            stream: SemanticStream::new(
                parser,
                profile_stops,
                caller_stops,
                structural_stop_spellings,
            ),
        }
    }

    pub(crate) fn with_tool_schemas(mut self, tools: &[serde_json::Value]) -> Result<Self, String> {
        self.stream.sink.tool_schemas =
            Some(crate::runtime::chat::tool_schema::ToolSchemas::new(tools)?);
        Ok(self)
    }

    pub(crate) fn with_tool_names(mut self, names: crate::runtime::chat::ToolNameMap) -> Self {
        self.stream.sink.tool_names = names;
        self
    }

    pub(crate) fn disable_tool_calls(&mut self) {
        self.stream.sink.tool_calls_enabled = false;
    }

    /// Pushes decoded text and returns whether a profile stop sequence matched.
    pub(crate) fn push(&mut self, text: &str) -> Result<bool, String> {
        self.stream.push(text)
    }

    pub(crate) fn push_structural(
        &mut self,
        token_id: u32,
        spelling: &str,
    ) -> Result<bool, String> {
        self.stream.structural(token_id, spelling)
    }

    /// Finishes parsing with the generation's terminal reason.
    ///
    /// This is a no-op if a profile stop already finished the parser.
    pub(crate) fn finish(&mut self, reason: FinishReason) -> Result<(), String> {
        self.stream.finish(reason)
    }

    /// Marks the stream cancelled without exposing buffered protocol fragments
    /// or manufacturing closure events for incomplete tool calls.
    pub(crate) fn cancel(&mut self) {
        self.stream.cancel();
    }

    /// Returns all semantic events emitted by this parser instance.
    #[cfg(test)]
    pub(crate) fn events(&self) -> &[SemanticEvent] {
        self.stream.events()
    }

    /// Removes and returns events emitted since the previous drain.
    ///
    /// Ordinary generation drains this queue after every committed token, so
    /// callers observe deltas while decoding is still in progress rather than
    /// after the complete response has been retained.
    pub(crate) fn take_events(&mut self) -> Vec<SemanticEvent> {
        std::mem::take(&mut self.stream.sink.events)
    }

    /// Returns whether this parser has reached a terminal condition.
    #[cfg(test)]
    pub(crate) fn is_finished(&self) -> bool {
        self.stream.finished
    }
}

/// Owns decoding, UTF-8 assembly, stop matching, protocol parsing, and event
/// delivery for committed ordinary-generation tokens.
pub(crate) struct CommittedTokenPipeline<D> {
    decoder: RawTokenDecoder<D>,
    utf8: Utf8Buffer,
    parser: ToolRuntimeParser,
}

/// Failure while converting one committed token into semantic output.
#[derive(Debug)]
pub(crate) enum CommittedTokenPipelineError<E> {
    /// The tokenizer-specific decoder rejected the token stream.
    Decoder(E),
    /// UTF-8 assembly or semantic protocol parsing failed.
    Semantic(String),
}

impl<E> From<String> for CommittedTokenPipelineError<E> {
    fn from(error: String) -> Self {
        Self::Semantic(error)
    }
}

impl<E: fmt::Display> fmt::Display for CommittedTokenPipelineError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Decoder(error) => write!(formatter, "token decoding failed: {error}"),
            Self::Semantic(error) => formatter.write_str(error),
        }
    }
}

impl<D> CommittedTokenPipeline<D>
where
    D: TokenDecoderBackend,
{
    /// Independent copy including bytes not yet decoded as UTF-8, stop lookbehind,
    /// parser state and any records awaiting delivery. No token is consumed.
    pub(crate) fn fork(&self) -> Result<Self, String>
    where
        D: Clone,
    {
        Ok(Self {
            decoder: self.decoder.clone(),
            utf8: self.utf8.clone(),
            parser: self.parser.fork()?,
        })
    }

    pub(crate) fn new(decoder: RawTokenDecoder<D>, parser: ToolRuntimeParser) -> Self {
        Self {
            decoder,
            utf8: Utf8Buffer::default(),
            parser,
        }
    }

    /// Commits one tokenizer id and reports whether a decoded stop matched.
    pub(crate) fn push(
        &mut self,
        token_id: u32,
        emit: &mut impl FnMut(SemanticEvent),
    ) -> Result<bool, CommittedTokenPipelineError<D::Error>> {
        let raw = self
            .decoder
            .push(token_id)
            .map_err(CommittedTokenPipelineError::Decoder)?;
        let text = self
            .utf8
            .push(&raw.bytes)
            .map_err(|error| CommittedTokenPipelineError::Semantic(error.to_string()))?;
        let mut matched = self.parser.push(&text)?;
        if raw.structural {
            if let Some(spelling) = raw.structural_spelling.as_deref() {
                matched = self.parser.push_structural(raw.token_id, spelling)?;
            }
        }
        self.drain_into(emit);
        Ok(matched)
    }

    /// Commits one tokenizer id and stops synchronous delivery immediately
    /// after a callback requests cancellation.
    fn push_cancellable(
        &mut self,
        token_id: u32,
        cancellation: &GenerationCancellationToken,
        emit: &mut impl FnMut(SemanticEvent),
    ) -> Result<(bool, bool), CommittedTokenPipelineError<D::Error>> {
        let raw = self
            .decoder
            .push(token_id)
            .map_err(CommittedTokenPipelineError::Decoder)?;
        let text = self
            .utf8
            .push(&raw.bytes)
            .map_err(|error| CommittedTokenPipelineError::Semantic(error.to_string()))?;
        let mut matched = self.parser.push(&text)?;
        if raw.structural {
            if let Some(spelling) = raw.structural_spelling.as_deref() {
                matched = self.parser.push_structural(raw.token_id, spelling)?;
            }
        }
        let cancelled = if matched {
            // A decoded stop is already terminal before callbacks observe its
            // events. Preserve that normal terminal event even if a callback
            // concurrently requests cancellation.
            self.drain_into(emit);
            cancellation.is_cancelled()
        } else {
            self.drain_until_cancelled(cancellation, emit)
        };
        Ok((matched, cancelled))
    }

    /// Delivers the tokenizer's final suffix and terminal events. A stop in that
    /// suffix takes precedence over the condition that ended token generation.
    pub(crate) fn finish(
        &mut self,
        reason: FinishReason,
        emit: &mut impl FnMut(SemanticEvent),
    ) -> Result<bool, CommittedTokenPipelineError<D::Error>> {
        let trailing = self
            .decoder
            .finish()
            .map_err(CommittedTokenPipelineError::Decoder)?;
        let text = self
            .utf8
            .push(&trailing)
            .map_err(|error| CommittedTokenPipelineError::Semantic(error.to_string()))?;
        let matched = self.parser.push(&text)?;
        std::mem::take(&mut self.utf8)
            .finish()
            .map_err(|error| CommittedTokenPipelineError::Semantic(error.to_string()))?;
        self.parser.finish(reason)?;
        self.drain_into(emit);
        Ok(matched)
    }

    /// Publishes only the cancelled terminal event. Decoder, stop-matcher, and
    /// protocol-parser buffers are deliberately not flushed.
    pub(crate) fn cancel(&mut self, emit: &mut impl FnMut(SemanticEvent)) {
        self.parser.cancel();
        self.drain_into(emit);
    }

    fn drain_into(&mut self, emit: &mut impl FnMut(SemanticEvent)) {
        for event in self.parser.take_events() {
            emit(event);
        }
    }

    fn drain_until_cancelled(
        &mut self,
        cancellation: &GenerationCancellationToken,
        emit: &mut impl FnMut(SemanticEvent),
    ) -> bool {
        for event in self.parser.take_events() {
            emit(event);
            if cancellation.is_cancelled() {
                return true;
            }
        }
        cancellation.is_cancelled()
    }
}

/// Physical progress stays outside committed decoding and termination.
pub(crate) enum SourceAdvancement {
    Progress,
    Token(u32),
    Finished,
}

/// Architecture-independent source of sampled, grammar-committed token ids.
pub(crate) trait CommittedTokenSource {
    type Error;

    /// Completes one physical operation and yields before the next operation.
    fn advance(&mut self) -> Result<SourceAdvancement, Self::Error>;

    fn grammar_is_complete(&mut self) -> Result<bool, Self::Error>;

    /// Carries host failure/cancellation through the source's retained session
    /// before another prediction can start. Local causes remain typed.
    fn finish_step<T, E>(
        &mut self,
        local: Result<T, E>,
        cancelled: bool,
        _map_source: impl FnOnce(Self::Error) -> E,
    ) -> Result<Option<T>, E> {
        local.map(|value| (!cancelled).then_some(value))
    }

    /// A callback may retain a typed delivery failure while cancelling the run.
    fn delivery_failure(&self) -> Option<oi_kit_inference_core::capture::CaptureError> {
        None
    }
}

/// Typed failure at the committed-token orchestration boundary.
///
/// In particular, `Source` preserves the selected backend's concrete error;
/// callers never need to recover backend identity from a formatted message.
#[derive(Debug)]
pub(crate) enum CommittedGenerationError<S, D> {
    /// Model submission, completion, token extraction, or constraint control failed.
    Source(S),
    /// Token decoding or semantic event construction failed.
    Pipeline(CommittedTokenPipelineError<D>),
    /// Portable generation lifecycle state was invalid.
    Lifecycle(oi_kit_inference_core::generation::GenerationError),
    /// Bounded host-record delivery failed after native computation completed.
    Delivery(oi_kit_inference_core::capture::CaptureError),
    /// The backend stopped without producing a terminal token.
    MissingTerminalToken,
}

/// Rewindable ordinary commitment state. One-shot and controllable generation
/// use this same token/semantic/termination boundary. Sampler, controller and
/// native state stay with the source; incremental decoding stays in the pipeline.
#[derive(Clone)]
pub(crate) struct CommittedGenerationCursor {
    sequence: GenerationSequence,
    finish_reason: Option<FinishReason>,
    failed: bool,
}

impl CommittedGenerationCursor {
    pub(crate) fn new(eos_token_ids: &[u32], max_tokens: NonZeroUsize) -> Self {
        Self {
            sequence: GenerationSequence::new(max_tokens.get(), eos_token_ids.iter().copied()),
            finish_reason: None,
            failed: false,
        }
    }

    pub(crate) fn finish_reason(&self) -> Option<FinishReason> {
        self.finish_reason
    }

    /// Canonical history, including terminal special tokens.
    pub(crate) fn token_ids(&self) -> &[u32] {
        self.sequence.tokens()
    }

    /// Advances at most one committed prediction, including its semantic events.
    /// Cancellation before a submission commits no token and does not flush the
    /// decoder. Merely retaining this cursor between calls advances no state.
    pub(crate) fn step<D, T>(
        &mut self,
        source: &mut T,
        pipeline: &mut CommittedTokenPipeline<D>,
        cancellation: &GenerationCancellationToken,
        emit: &mut impl FnMut(SemanticEvent),
    ) -> Result<(), CommittedGenerationError<T::Error, D::Error>>
    where
        D: TokenDecoderBackend,
        T: CommittedTokenSource,
    {
        if self.failed {
            return Err(CommittedGenerationError::Lifecycle(
                oi_kit_inference_core::generation::GenerationError::FailedGeneration,
            ));
        }
        if self.finish_reason.is_some() {
            return Err(CommittedGenerationError::Lifecycle(
                oi_kit_inference_core::generation::GenerationError::AlreadyFinished,
            ));
        }
        let result = (|| {
            let ready = source.finish_step(
                source.delivery_failure().map_or(Ok(()), |error| {
                    Err(CommittedGenerationError::Delivery(error))
                }),
                cancellation.is_cancelled(),
                CommittedGenerationError::Source,
            )?;
            if ready.is_none() {
                cancellation.cancel();
            }
            let result = self.step_inner(source, pipeline, cancellation, emit);
            let result = result.and_then(|()| {
                source.delivery_failure().map_or(Ok(()), |error| {
                    Err(CommittedGenerationError::Delivery(error))
                })
            });
            let ready = source.finish_step(
                result,
                cancellation.is_cancelled(),
                CommittedGenerationError::Source,
            )?;
            if ready.is_none() {
                cancellation.cancel();
                if self.finish_reason.is_none() {
                    self.sequence.cancel();
                    pipeline.cancel(emit);
                    self.finish_reason = Some(FinishReason::Cancelled);
                }
                // A peer cancellation can itself publish a terminal callback.
                // All peers enter this final disposition, including failures.
                source.finish_step(
                    source.delivery_failure().map_or(Ok(()), |error| {
                        Err(CommittedGenerationError::Delivery(error))
                    }),
                    true,
                    CommittedGenerationError::Source,
                )?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    fn step_inner<D, T>(
        &mut self,
        source: &mut T,
        pipeline: &mut CommittedTokenPipeline<D>,
        cancellation: &GenerationCancellationToken,
        emit: &mut impl FnMut(SemanticEvent),
    ) -> Result<(), CommittedGenerationError<T::Error, D::Error>>
    where
        D: TokenDecoderBackend,
        T: CommittedTokenSource,
    {
        if self.sequence.observe_cancellation(cancellation) {
            pipeline.cancel(emit);
            self.finish_reason = Some(FinishReason::Cancelled);
            return Ok(());
        }
        let token_id = match source.advance().map_err(CommittedGenerationError::Source)? {
            SourceAdvancement::Progress => return Ok(()),
            SourceAdvancement::Token(token) => Some(token),
            SourceAdvancement::Finished => None,
        };
        let Some(token_id) = token_id else {
            if self.sequence.observe_cancellation(cancellation) {
                pipeline.cancel(emit);
                self.finish_reason = Some(FinishReason::Cancelled);
                return Ok(());
            }
            return Err(CommittedGenerationError::MissingTerminalToken);
        };
        let (stop_matched, cancelled_during_delivery) = pipeline
            .push_cancellable(token_id, cancellation, emit)
            .map_err(CommittedGenerationError::Pipeline)?;
        if cancelled_during_delivery && !stop_matched {
            self.sequence
                .commit(token_id, TokenTerminalSignals::default())
                .map_err(CommittedGenerationError::Lifecycle)?;
            self.sequence.cancel();
            pipeline.cancel(emit);
            // Preserve the established callback-cancellation outcome even when
            // the simultaneously committed token also exhausted the budget.
            self.finish_reason = Some(FinishReason::Cancelled);
            return Ok(());
        }
        let grammar_complete = if stop_matched {
            false
        } else {
            source
                .grammar_is_complete()
                .map_err(CommittedGenerationError::Source)?
        };
        self.sequence
            .commit(
                token_id,
                TokenTerminalSignals {
                    stop_sequence: stop_matched,
                    grammar_complete,
                },
            )
            .map_err(CommittedGenerationError::Lifecycle)?;
        self.finish_reason = self
            .sequence
            .finalize_output(|reason| pipeline.finish(reason, emit))
            .map_err(CommittedGenerationError::Pipeline)?;
        Ok(())
    }
}

/// Drives the production committed-token boundary without owning a second
/// model loop. The source remains the architecture-dispatched iterator.
#[allow(clippy::type_complexity)]
pub(crate) fn drive_committed_generation_cancellable<D, T>(
    source: &mut T,
    pipeline: &mut CommittedTokenPipeline<D>,
    eos_token_ids: &[u32],
    max_tokens: NonZeroUsize,
    cancellation: &GenerationCancellationToken,
    emit: &mut impl FnMut(SemanticEvent),
) -> Result<(Vec<u32>, FinishReason), CommittedGenerationError<T::Error, D::Error>>
where
    D: TokenDecoderBackend,
    T: CommittedTokenSource,
{
    let mut cursor = CommittedGenerationCursor::new(eos_token_ids, max_tokens);
    while cursor.finish_reason().is_none() {
        cursor.step(source, pipeline, cancellation, emit)?;
    }
    let reason = cursor
        .finish_reason()
        .expect("generation reached its terminal boundary");
    Ok((cursor.sequence.into_tokens(), reason))
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, collections::VecDeque, convert::Infallible, num::NonZeroUsize, rc::Rc};

    use super::{
        drive_committed_generation_cancellable, CommittedTokenPipeline, CommittedTokenSource,
        FinishReason, GenerationCancellationToken, JsonFragmentBuffer, PartialPatternBuffer,
        PatternKind, PatternPiece, ProtocolParser, RawTokenDecoder, SemanticEvent,
        SemanticEventSink, SemanticStream, SourceAdvancement, StopMatcher, TokenDecoderBackend,
        ToolRuntimeParser, Utf8Buffer, Utf8BufferError,
    };

    const REASONING_START: &str = "<r>";
    const REASONING_END: &str = "</r>";
    const TOOL_START: &str = "<call:";
    const TOOL_END: &str = "</call>";

    #[test]
    fn speculative_text_event_bound_covers_staging_without_draining() {
        let mut parser = ToolRuntimeParser::text(["STOP"]);
        parser.push("left ST").unwrap();
        parser.stream.structural(1, "<special>").unwrap();
        parser.push("right 😀").unwrap();
        parser.finish(FinishReason::MaxTokens).unwrap();
        let bound = parser
            .stream
            .parser
            .continuation_event_storage_bytes(64, 3)
            .unwrap();
        let repeated = parser
            .stream
            .parser
            .continuation_event_storage_bytes(64, 3)
            .unwrap();
        assert_eq!(bound, repeated);
        let events = parser.take_events();
        assert!(events.len() >= 4);
        let retained = (events.capacity() * std::mem::size_of::<SemanticEvent>()) as u64
            + events
                .iter()
                .map(|event| match event {
                    SemanticEvent::TextDelta(text) => text.capacity() as u64,
                    _ => 0,
                })
                .sum::<u64>();
        assert!(retained <= bound, "retained {retained}, bound {bound}");
        assert!(parser
            .stream
            .parser
            .continuation_event_storage_bytes(1, u64::MAX)
            .is_none());
        assert!(parser
            .stream
            .parser
            .continuation_event_storage_bytes(u64::MAX, 1)
            .is_none());
    }

    #[derive(Debug, Clone)]
    enum SyntheticState {
        Text(PartialPatternBuffer),
        Reasoning(PartialPatternBuffer),
        ToolHeader(String),
        ToolArguments(JsonFragmentBuffer),
        ToolEnd(PartialPatternBuffer),
    }

    #[derive(Debug, Clone)]
    struct SyntheticParser {
        state: SyntheticState,
    }

    impl Default for SyntheticParser {
        fn default() -> Self {
            Self {
                state: SyntheticState::Text(text_patterns()),
            }
        }
    }

    fn text_patterns() -> PartialPatternBuffer {
        PartialPatternBuffer::new([
            (PatternKind::Tag, REASONING_START),
            (PatternKind::Trigger, TOOL_START),
        ])
    }

    fn reasoning_patterns() -> PartialPatternBuffer {
        PartialPatternBuffer::new([(PatternKind::Tag, REASONING_END)])
    }

    fn tool_end_patterns() -> PartialPatternBuffer {
        PartialPatternBuffer::new([(PatternKind::Delimiter, TOOL_END)])
    }

    impl ProtocolParser for SyntheticParser {
        type Error = String;

        fn fork_box(&self) -> Result<Box<dyn ProtocolParser<Error = String>>, String> {
            Ok(Box::new(self.clone()))
        }

        fn push(&mut self, text: &str, sink: &mut SemanticEventSink) -> Result<(), Self::Error> {
            for character in text.chars() {
                let mut encoded = [0; 4];
                let piece = character.encode_utf8(&mut encoded);
                match &mut self.state {
                    SyntheticState::Text(buffer) => {
                        for matched in buffer.push(piece) {
                            match matched {
                                PatternPiece::Text(text) => sink.text(text),
                                PatternPiece::Match { index: 0, .. } => {
                                    self.state = SyntheticState::Reasoning(reasoning_patterns());
                                }
                                PatternPiece::Match { index: 1, .. } => {
                                    self.state = SyntheticState::ToolHeader(String::new());
                                }
                                PatternPiece::Match { index, .. } => {
                                    unreachable!("unexpected text pattern {index}")
                                }
                            }
                        }
                    }
                    SyntheticState::Reasoning(buffer) => {
                        for matched in buffer.push(piece) {
                            match matched {
                                PatternPiece::Text(text) => sink.reasoning(text),
                                PatternPiece::Match { index: 0, .. } => {
                                    self.state = SyntheticState::Text(text_patterns());
                                }
                                PatternPiece::Match { index, .. } => {
                                    unreachable!("unexpected reasoning pattern {index}")
                                }
                            }
                        }
                    }
                    SyntheticState::ToolHeader(header) => {
                        if character == '>' {
                            let (id, name) = header
                                .split_once(':')
                                .ok_or_else(|| "synthetic tool header needs id:name".to_owned())?;
                            sink.start_tool_call(id.to_owned(), name.to_owned());
                            self.state =
                                SyntheticState::ToolArguments(JsonFragmentBuffer::default());
                        } else {
                            header.push(character);
                        }
                    }
                    SyntheticState::ToolArguments(json) => {
                        let (consumed, complete) =
                            json.push(piece).map_err(|error| format!("{error:?}"))?;
                        sink.tool_arguments(&piece[..consumed]);
                        if complete {
                            self.state = SyntheticState::ToolEnd(tool_end_patterns());
                        }
                    }
                    SyntheticState::ToolEnd(buffer) => {
                        for matched in buffer.push(piece) {
                            match matched {
                                PatternPiece::Text(text) if text.trim().is_empty() => {}
                                PatternPiece::Text(text) => {
                                    return Err(format!(
                                        "unexpected text before synthetic tool end: {text:?}"
                                    ));
                                }
                                PatternPiece::Match { index: 0, .. } => {
                                    sink.end_tool_call()?;
                                    self.state = SyntheticState::Text(text_patterns());
                                }
                                PatternPiece::Match { index, .. } => {
                                    unreachable!("unexpected tool-end pattern {index}")
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        }

        fn finish(&mut self, sink: &mut SemanticEventSink) -> Result<(), Self::Error> {
            match &mut self.state {
                SyntheticState::Text(buffer) => {
                    if let Some(text) = buffer.finish() {
                        sink.text(text);
                    }
                }
                SyntheticState::Reasoning(buffer) => {
                    if let Some(text) = buffer.finish() {
                        sink.reasoning(text);
                    }
                }
                SyntheticState::ToolHeader(_) | SyntheticState::ToolArguments(_) => {}
                SyntheticState::ToolEnd(_) => {}
            }
            Ok(())
        }
    }

    fn split_points(text: &str) -> impl Iterator<Item = usize> + '_ {
        (0..=text.len()).filter(|&index| text.is_char_boundary(index))
    }

    fn visible_text(events: &[SemanticEvent]) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                SemanticEvent::TextDelta(text) => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    fn reasoning_text(events: &[SemanticEvent]) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                SemanticEvent::ReasoningDelta(text) => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    fn tool_arguments(events: &[SemanticEvent], index: usize) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                SemanticEvent::ToolArgumentsDelta {
                    index: event_index,
                    json_fragment,
                } if *event_index == index => Some(json_fragment.as_str()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn utf8_buffer_accepts_every_split_boundary() {
        let text = "ASCII café 東京 🦀";
        for first in 0..=text.len() {
            for second in first..=text.len() {
                let mut buffer = Utf8Buffer::default();
                let mut decoded = String::new();
                decoded.push_str(&buffer.push(&text.as_bytes()[..first]).unwrap());
                decoded.push_str(&buffer.push(&text.as_bytes()[first..second]).unwrap());
                decoded.push_str(&buffer.push(&text.as_bytes()[second..]).unwrap());
                buffer.finish().unwrap();
                assert_eq!(decoded, text, "byte splits {first}, {second}");
            }
        }
    }

    #[test]
    fn utf8_buffer_rejects_invalid_and_incomplete_final_bytes() {
        let mut incomplete = Utf8Buffer::default();
        assert_eq!(incomplete.push(&[0xf0, 0x9f]).unwrap(), "");
        assert_eq!(incomplete.finish(), Err(Utf8BufferError::Incomplete));

        let mut invalid = Utf8Buffer::default();
        assert!(matches!(
            invalid.push(&[b'a', 0xff]),
            Err(Utf8BufferError::Invalid { valid_up_to: 1 })
        ));
    }

    #[derive(Debug)]
    struct SyntheticTokenBackend;

    impl TokenDecoderBackend for SyntheticTokenBackend {
        type Error = Infallible;

        fn decode_token(
            &mut self,
            token_id: u32,
            preserve_special: bool,
        ) -> Result<Vec<u8>, Self::Error> {
            let bytes = match (token_id, preserve_special) {
                (1, _) => b"before".to_vec(),
                (2, true) => REASONING_START.as_bytes().to_vec(),
                (2, false) => Vec::new(),
                (3, _) => "pensée".as_bytes().to_vec(),
                (4, true) => REASONING_END.as_bytes().to_vec(),
                (4, false) => Vec::new(),
                (5, _) => b"after".to_vec(),
                (6, _) => Vec::new(),
                _ => unreachable!("unknown synthetic token"),
            };
            Ok(bytes)
        }
    }

    #[test]
    fn raw_decoding_preserves_structural_tokens_at_every_token_boundary() {
        let ids = [1, 2, 3, 6, 4, 5];
        for split in 0..=ids.len() {
            let mut decoder = RawTokenDecoder::new(SyntheticTokenBackend, [2, 4]);
            let mut bytes = Vec::new();
            for &id in ids[..split].iter().chain(&ids[split..]) {
                let token = decoder.push(id).unwrap();
                assert_eq!(token.structural, matches!(id, 2 | 4));
                bytes.extend(token.bytes);
            }
            assert_eq!(
                String::from_utf8(bytes).unwrap(),
                "before<r>pensée</r>after",
                "token split {split}"
            );
        }
    }

    #[test]
    fn overlapping_stops_match_at_every_split_without_leaking() {
        let input = "visible abab tail";
        for split in split_points(input) {
            let mut matcher = StopMatcher::new(["aba"], ["bab", "STOP"]);
            let first = matcher.push(&input[..split]);
            let second = matcher.push(&input[split..]);
            let visible = first.visible + &second.visible + &matcher.finish();
            assert_eq!(visible, "visible ", "split {split}");
            assert!(
                first.matched.is_some() || second.matched.is_some(),
                "split {split}"
            );
            assert!(!visible.contains("aba"));
        }
    }

    #[test]
    fn profile_and_caller_stops_share_one_matcher() {
        for (input, expected) in [("text</s>tail", "text"), ("text STOP tail", "text ")] {
            for split in split_points(input) {
                let mut matcher = StopMatcher::new(["</s>"], ["STOP"]);
                let first = matcher.push(&input[..split]);
                let second = matcher.push(&input[split..]);
                assert_eq!(
                    first.visible + &second.visible + &matcher.finish(),
                    expected,
                    "input {input:?}, split {split}"
                );
            }
        }
    }

    #[test]
    fn partial_trigger_tag_and_delimiter_match_at_every_boundary() {
        let input = "a<r>b</r>c::d";
        for split in split_points(input) {
            let mut buffer = PartialPatternBuffer::new([
                (PatternKind::Trigger, "<r>"),
                (PatternKind::Tag, "</r>"),
                (PatternKind::Delimiter, "::"),
            ]);
            let pieces = buffer
                .push(&input[..split])
                .into_iter()
                .chain(buffer.push(&input[split..]))
                .collect::<Vec<_>>();
            assert_eq!(
                pieces,
                [
                    PatternPiece::Text("a".into()),
                    PatternPiece::Match {
                        index: 0,
                        kind: PatternKind::Trigger
                    },
                    PatternPiece::Text("b".into()),
                    PatternPiece::Match {
                        index: 1,
                        kind: PatternKind::Tag
                    },
                    PatternPiece::Text("c".into()),
                    PatternPiece::Match {
                        index: 2,
                        kind: PatternKind::Delimiter
                    },
                    PatternPiece::Text("d".into()),
                ],
                "split {split}"
            );
            assert_eq!(buffer.finish(), None);
        }
    }

    #[test]
    fn mismatched_trigger_prefix_becomes_visible() {
        let input = "plain <rx text";
        for split in split_points(input) {
            let mut buffer = PartialPatternBuffer::new([(PatternKind::Trigger, REASONING_START)]);
            let mut visible = String::new();
            for piece in buffer
                .push(&input[..split])
                .into_iter()
                .chain(buffer.push(&input[split..]))
            {
                match piece {
                    PatternPiece::Text(text) => visible.push_str(&text),
                    PatternPiece::Match { .. } => panic!("mismatched trigger must not match"),
                }
            }
            visible.push_str(&buffer.finish().unwrap_or_default());
            assert_eq!(visible, input, "split {split}");
        }
    }

    #[test]
    fn json_fragments_complete_at_every_split_boundary() {
        let json = r#" {"text":"brace } and quote \"","nested":[1,{"ok":true}]} "#;
        let complete_len = json.trim_end().len();
        for split in split_points(json) {
            let mut buffer = JsonFragmentBuffer::default();
            let (first_consumed, first_complete) = buffer.push(&json[..split]).unwrap();
            let mut consumed = first_consumed;
            if !first_complete {
                let (second_consumed, _) = buffer.push(&json[split..]).unwrap();
                consumed += second_consumed;
            }
            assert!(buffer.is_complete(), "split {split}");
            assert_eq!(buffer.fragment(), &json[..complete_len], "split {split}");
            assert_eq!(consumed, complete_len, "split {split}");
        }
    }

    #[test]
    fn json_fragment_can_remain_incomplete_at_eof() {
        let mut buffer = JsonFragmentBuffer::default();
        let fragment = r#"{"nested":[1,2"#;
        assert_eq!(buffer.push(fragment).unwrap(), (fragment.len(), false));
        assert_eq!(buffer.fragment(), fragment);
        assert!(!buffer.is_complete());
    }

    #[test]
    fn synthetic_parser_is_split_independent() {
        let input = r#"<r>why 🦀</r>Hello <call:id-7:weather>{"city":"Bogotá"}</call> done"#;
        for split in split_points(input) {
            let mut stream = SemanticStream::new(SyntheticParser::default(), [], [], []);
            assert!(!stream.push(&input[..split]).unwrap());
            assert!(!stream.push(&input[split..]).unwrap());
            stream.finish(FinishReason::Eos).unwrap();
            let events = stream.events();

            assert_eq!(reasoning_text(events), "why 🦀", "split {split}");
            assert_eq!(visible_text(events), "Hello  done", "split {split}");
            assert_eq!(tool_arguments(events, 0), r#"{"city":"Bogotá"}"#);
            assert!(events.contains(&SemanticEvent::ToolCallStart {
                index: 0,
                id: "id-7".into(),
                name: "weather".into(),
            }));
            assert!(
                events.contains(&SemanticEvent::ToolCallCompleted {
                    index: 0,
                    id: "id-7".into(),
                    name: "weather".into(),
                    arguments: serde_json::json!({"city":"Bogotá"})
                        .as_object()
                        .unwrap()
                        .clone(),
                }),
                "split {split}"
            );
            assert_eq!(
                events.last(),
                Some(&SemanticEvent::Finished {
                    reason: FinishReason::Eos
                })
            );
        }
    }

    #[test]
    fn matched_stop_never_reaches_visible_output() {
        let input = "safe STOP must remain hidden";
        for split in split_points(input) {
            let mut stream =
                SemanticStream::new(SyntheticParser::default(), ["</s>"], ["STOP"], []);
            let first_matched = stream.push(&input[..split]).unwrap();
            let second_matched = stream.push(&input[split..]).unwrap();
            assert!(first_matched || second_matched);
            assert_eq!(visible_text(stream.events()), "safe ");
            assert_eq!(
                stream.events().last(),
                Some(&SemanticEvent::Finished {
                    reason: FinishReason::StopSequence
                })
            );
        }
    }

    #[test]
    fn partial_stop_at_eof_is_parsed_before_finished() {
        let input = "safe STO";
        for split in split_points(input) {
            let mut stream = SemanticStream::new(SyntheticParser::default(), [], ["STOP"], []);
            stream.push(&input[..split]).unwrap();
            stream.push(&input[split..]).unwrap();
            stream.finish(FinishReason::MaxTokens).unwrap();
            assert_eq!(visible_text(stream.events()), input);
            assert_eq!(
                stream.events().last(),
                Some(&SemanticEvent::Finished {
                    reason: FinishReason::MaxTokens
                })
            );
        }
    }

    #[test]
    fn incomplete_final_calls_do_not_complete() {
        for input in [
            r#"<call:id:name>{"partial":"#,
            r#"<call:id:name>{"complete":true}"#,
            r#"<call:id:name>{"complete":true}</ca"#,
        ] {
            for split in split_points(input) {
                let mut stream = SemanticStream::new(SyntheticParser::default(), [], [], []);
                stream.push(&input[..split]).unwrap();
                stream.push(&input[split..]).unwrap();
                stream.finish(FinishReason::Eos).unwrap();

                assert!(stream.events().contains(&SemanticEvent::ToolCallStart {
                    index: 0,
                    id: "id".into(),
                    name: "name".into(),
                }));
                assert!(!stream
                    .events()
                    .iter()
                    .any(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. })));
                assert_eq!(
                    stream.events().last(),
                    Some(&SemanticEvent::Finished {
                        reason: FinishReason::Eos
                    })
                );
            }
        }
    }

    #[derive(Debug, Default, Clone)]
    struct SyntheticCommittedDecoder;

    impl TokenDecoderBackend for SyntheticCommittedDecoder {
        type Error = Infallible;

        fn decode_token(
            &mut self,
            token_id: u32,
            preserve_special: bool,
        ) -> Result<Vec<u8>, Self::Error> {
            Ok(match (token_id, preserve_special) {
                (1000, true) => REASONING_START.as_bytes().to_vec(),
                (1001, true) => REASONING_END.as_bytes().to_vec(),
                (1000 | 1001, false) => Vec::new(),
                (id, _) => vec![u8::try_from(id).expect("synthetic ordinary token is one byte")],
            })
        }
    }

    struct SyntheticModel {
        tokens: VecDeque<u32>,
        grammar_after: Option<usize>,
        next_calls: Rc<Cell<usize>>,
    }

    impl SyntheticModel {
        fn new(
            tokens: impl IntoIterator<Item = u32>,
            grammar_after: Option<usize>,
            next_calls: Rc<Cell<usize>>,
        ) -> Self {
            Self {
                tokens: tokens.into_iter().collect(),
                grammar_after,
                next_calls,
            }
        }
    }

    impl CommittedTokenSource for SyntheticModel {
        type Error = Infallible;

        fn advance(&mut self) -> Result<SourceAdvancement, Self::Error> {
            self.next_calls.set(self.next_calls.get() + 1);
            Ok(self
                .tokens
                .pop_front()
                .map_or(SourceAdvancement::Finished, SourceAdvancement::Token))
        }

        fn grammar_is_complete(&mut self) -> Result<bool, Self::Error> {
            Ok(self
                .grammar_after
                .is_some_and(|count| self.next_calls.get() >= count))
        }
    }

    fn synthetic_generation(
        bytes: &[u8],
        grammar_after: Option<usize>,
        eos_token_ids: &[u32],
        max_tokens: usize,
        caller_stops: &[&str],
    ) -> (Vec<u32>, FinishReason, Vec<SemanticEvent>, usize) {
        let calls = Rc::new(Cell::new(0));
        let mut source = SyntheticModel::new(
            bytes.iter().copied().map(u32::from),
            grammar_after,
            calls.clone(),
        );
        let parser = ToolRuntimeParser::new(
            Box::new(SyntheticParser::default()),
            std::iter::empty(),
            caller_stops.iter().copied(),
        );
        let decoder = RawTokenDecoder::new(SyntheticCommittedDecoder, []);
        let mut pipeline = CommittedTokenPipeline::new(decoder, parser);
        let mut events = Vec::new();
        let (tokens, reason) = drive_committed_generation_cancellable(
            &mut source,
            &mut pipeline,
            eos_token_ids,
            NonZeroUsize::new(max_tokens).unwrap(),
            &GenerationCancellationToken::new(),
            &mut |event| events.push(event),
        )
        .unwrap();
        (tokens, reason, events, calls.get())
    }

    fn assert_exactly_one_finished(events: &[SemanticEvent], reason: FinishReason) {
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, SemanticEvent::Finished { .. }))
                .count(),
            1
        );
        assert_eq!(events.last(), Some(&SemanticEvent::Finished { reason }));
    }

    fn cancellable_synthetic_generation(
        bytes: &[u8],
        cancellation: &GenerationCancellationToken,
        caller_stops: &[&str],
        mut on_event: impl FnMut(&SemanticEvent),
    ) -> (Vec<u32>, FinishReason, Vec<SemanticEvent>, usize) {
        let calls = Rc::new(Cell::new(0));
        let mut source =
            SyntheticModel::new(bytes.iter().copied().map(u32::from), None, calls.clone());
        let parser = ToolRuntimeParser::new(
            Box::new(SyntheticParser::default()),
            std::iter::empty(),
            caller_stops.iter().copied(),
        );
        let decoder = RawTokenDecoder::new(SyntheticCommittedDecoder, []);
        let mut pipeline = CommittedTokenPipeline::new(decoder, parser);
        let mut events = Vec::new();
        let (tokens, reason) = drive_committed_generation_cancellable(
            &mut source,
            &mut pipeline,
            &[],
            NonZeroUsize::new(bytes.len().max(1)).unwrap(),
            cancellation,
            &mut |event| {
                on_event(&event);
                events.push(event);
            },
        )
        .unwrap();
        (tokens, reason, events, calls.get())
    }

    #[test]
    fn pre_cancelled_generation_requests_no_model_tokens() {
        let cancellation = GenerationCancellationToken::new();
        cancellation.cancel();

        let (tokens, reason, events, calls) =
            cancellable_synthetic_generation(b"output", &cancellation, &[], |_| {});

        assert!(tokens.is_empty());
        assert_eq!(calls, 0);
        assert_eq!(reason, FinishReason::Cancelled);
        assert_eq!(
            events,
            vec![SemanticEvent::Finished {
                reason: FinishReason::Cancelled
            }]
        );
    }

    #[test]
    fn cancelled_prefill_can_finish_without_a_sampled_token() {
        struct CancelDuringPrefill(GenerationCancellationToken);
        impl CommittedTokenSource for CancelDuringPrefill {
            type Error = Infallible;
            fn advance(&mut self) -> Result<SourceAdvancement, Infallible> {
                self.0.cancel();
                Ok(SourceAdvancement::Finished)
            }
            fn grammar_is_complete(&mut self) -> Result<bool, Infallible> {
                Ok(false)
            }
        }
        let cancellation = GenerationCancellationToken::new();
        let mut source = CancelDuringPrefill(cancellation.clone());
        let parser = ToolRuntimeParser::new(
            Box::new(SyntheticParser::default()),
            std::iter::empty(),
            std::iter::empty::<&str>(),
        );
        let mut pipeline = CommittedTokenPipeline::new(
            RawTokenDecoder::new(SyntheticCommittedDecoder, []),
            parser,
        );
        let mut events = Vec::new();
        let (tokens, reason) = drive_committed_generation_cancellable(
            &mut source,
            &mut pipeline,
            &[],
            NonZeroUsize::new(4).unwrap(),
            &cancellation,
            &mut |event| events.push(event),
        )
        .unwrap();
        assert!(tokens.is_empty());
        assert_eq!(reason, FinishReason::Cancelled);
        assert_exactly_one_finished(&events, FinishReason::Cancelled);
    }

    #[test]
    fn callback_cancellation_stops_before_another_model_token() {
        let cancellation = GenerationCancellationToken::new();
        let callback_token = cancellation.clone();

        let (tokens, reason, events, calls) =
            cancellable_synthetic_generation(b"abc", &cancellation, &[], move |event| {
                if matches!(event, SemanticEvent::TextDelta(_)) {
                    callback_token.cancel();
                }
            });

        assert_eq!(tokens, vec![u32::from(b'a')]);
        assert_eq!(calls, 1);
        assert_eq!(reason, FinishReason::Cancelled);
        assert_eq!(events[0], SemanticEvent::TextDelta("a".into()));
        assert_exactly_one_finished(&events, FinishReason::Cancelled);
        assert!(!events.iter().any(|event| {
            matches!(
                event,
                SemanticEvent::Finished {
                    reason: FinishReason::Eos
                        | FinishReason::StopSequence
                        | FinishReason::GrammarComplete
                        | FinishReason::MaxTokens
                }
            )
        }));
    }

    #[test]
    fn cancellation_does_not_close_an_incomplete_tool_call() {
        let cancellation = GenerationCancellationToken::new();
        let callback_token = cancellation.clone();
        let input = br#"<call:id:name>{\"partial\":"#;

        let (tokens, reason, events, calls) =
            cancellable_synthetic_generation(input, &cancellation, &[], move |event| {
                if matches!(event, SemanticEvent::ToolCallStart { .. }) {
                    callback_token.cancel();
                }
            });

        assert_eq!(reason, FinishReason::Cancelled);
        assert_eq!(tokens.len(), calls);
        assert!(tokens.len() < input.len());
        assert!(events
            .iter()
            .any(|event| matches!(event, SemanticEvent::ToolCallStart { .. })));
        assert!(!events
            .iter()
            .any(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. })));
        assert_exactly_one_finished(&events, FinishReason::Cancelled);
    }

    #[test]
    fn an_already_matched_stop_keeps_its_normal_terminal_event() {
        struct WholeStopDecoder;

        impl TokenDecoderBackend for WholeStopDecoder {
            type Error = Infallible;

            fn decode_token(
                &mut self,
                _token_id: u32,
                _preserve_special: bool,
            ) -> Result<Vec<u8>, Self::Error> {
                Ok(b"safe STOP".to_vec())
            }
        }

        let cancellation = GenerationCancellationToken::new();
        let callback_token = cancellation.clone();
        let calls = Rc::new(Cell::new(0));
        let mut source = SyntheticModel::new([1], None, calls.clone());
        let parser = ToolRuntimeParser::new(
            Box::new(SyntheticParser::default()),
            std::iter::empty(),
            ["STOP"],
        );
        let decoder = RawTokenDecoder::new(WholeStopDecoder, []);
        let mut pipeline = CommittedTokenPipeline::new(decoder, parser);
        let mut events = Vec::new();
        let (tokens, reason) = drive_committed_generation_cancellable(
            &mut source,
            &mut pipeline,
            &[],
            NonZeroUsize::new(2).unwrap(),
            &cancellation,
            &mut |event| {
                if matches!(event, SemanticEvent::TextDelta(_)) {
                    callback_token.cancel();
                }
                events.push(event);
            },
        )
        .unwrap();

        assert_eq!(tokens, vec![1]);
        assert_eq!(calls.get(), 1);
        assert_eq!(reason, FinishReason::StopSequence);
        assert_eq!(visible_text(&events), "safe ");
        assert_exactly_one_finished(&events, FinishReason::StopSequence);
    }

    #[test]
    fn synthetic_model_stop_has_precedence_and_never_leaks() {
        let input = b"safe STOP hidden";
        let terminal_len = b"safe STOP".len();
        let (tokens, reason, events, calls) = synthetic_generation(
            input,
            Some(terminal_len),
            &[u32::from(b'P')],
            terminal_len,
            &["STOP"],
        );

        assert_eq!(reason, FinishReason::StopSequence);
        assert_eq!(tokens.len(), terminal_len);
        assert_eq!(calls, terminal_len);
        assert_eq!(visible_text(&events), "safe ");
        assert_exactly_one_finished(&events, reason);
    }

    #[test]
    fn synthetic_model_grammar_completion_precedes_eos_and_max_without_resampling() {
        let input = b"hello";
        let (tokens, reason, events, calls) = synthetic_generation(
            input,
            Some(input.len()),
            &[u32::from(b'o')],
            input.len(),
            &[],
        );

        assert_eq!(reason, FinishReason::GrammarComplete);
        assert_eq!(tokens.len(), input.len());
        assert_eq!(
            calls,
            input.len(),
            "no token sampled after grammar completion"
        );
        assert_eq!(visible_text(&events), "hello");
        assert_exactly_one_finished(&events, reason);
    }

    #[test]
    fn synthetic_model_eos_precedes_max_tokens() {
        let (tokens, reason, events, calls) =
            synthetic_generation(b"hi", None, &[u32::from(b'i')], 2, &[]);

        assert_eq!(reason, FinishReason::Eos);
        assert_eq!(tokens, [u32::from(b'h'), u32::from(b'i')]);
        assert_eq!(calls, 2);
        assert_exactly_one_finished(&events, reason);
    }

    #[test]
    fn synthetic_model_max_tokens_finalizes_once() {
        let (tokens, reason, events, calls) = synthetic_generation(b"more", None, &[], 2, &[]);

        assert_eq!(reason, FinishReason::MaxTokens);
        assert_eq!(tokens, [u32::from(b'm'), u32::from(b'o')]);
        assert_eq!(calls, 2);
        assert_eq!(visible_text(&events), "mo");
        assert_exactly_one_finished(&events, reason);
    }

    #[test]
    fn synthetic_model_delivers_events_before_completion_and_preserves_only_structural_specials() {
        let calls = Rc::new(Cell::new(0));
        let tokens = [
            u32::from(b'a'),
            1000,
            u32::from(b'x'),
            1001,
            u32::from(b'b'),
        ];
        let mut source = SyntheticModel::new(tokens, None, calls.clone());
        let parser = ToolRuntimeParser::new(
            Box::new(SyntheticParser::default()),
            std::iter::empty(),
            std::iter::empty(),
        );
        let decoder = RawTokenDecoder::new(SyntheticCommittedDecoder, [1000, 1001]);
        let mut pipeline = CommittedTokenPipeline::new(decoder, parser);
        let mut delivered = Vec::new();
        let (committed, reason) = drive_committed_generation_cancellable(
            &mut source,
            &mut pipeline,
            &[],
            NonZeroUsize::new(tokens.len()).unwrap(),
            &GenerationCancellationToken::new(),
            &mut |event| delivered.push((calls.get(), event)),
        )
        .unwrap();
        let events = delivered
            .iter()
            .map(|(_, event)| event.clone())
            .collect::<Vec<_>>();

        assert_eq!(committed, tokens);
        assert_eq!(reason, FinishReason::MaxTokens);
        assert!(
            delivered
                .iter()
                .any(|(at_call, event)| *at_call < tokens.len()
                    && !matches!(event, SemanticEvent::Finished { .. })),
            "at least one semantic delta must arrive while the model can still be sampled"
        );
        assert_eq!(visible_text(&events), "ab");
        assert_eq!(reasoning_text(&events), "x");
        assert!(!format!("{events:?}").contains(REASONING_START));
        assert!(!format!("{events:?}").contains(REASONING_END));
        assert_exactly_one_finished(&events, reason);
    }

    #[test]
    fn exact_semantic_forks_preserve_every_byte_boundary_without_redecoding() {
        #[derive(Clone)]
        struct CountedDecoder(Rc<Cell<usize>>);
        impl TokenDecoderBackend for CountedDecoder {
            type Error = Infallible;
            fn decode_token(&mut self, id: u32, _: bool) -> Result<Vec<u8>, Infallible> {
                self.0.set(self.0.get() + 1);
                Ok(vec![u8::try_from(id).unwrap()])
            }
        }
        let input = "<r>why 🦀</r>Hello <call:id-7:weather>{\"city\":\"Bogotá\"}</call> done[END]";
        for split in 0..=input.len() {
            let calls = Rc::new(Cell::new(0));
            let decoder = RawTokenDecoder::new(CountedDecoder(calls.clone()), []);
            let parser =
                ToolRuntimeParser::new(Box::new(SyntheticParser::default()), [], ["[END]"]);
            let mut original = CommittedTokenPipeline::new(decoder, parser);
            let mut prefix = Vec::new();
            for &byte in &input.as_bytes()[..split] {
                original
                    .push(u32::from(byte), &mut |e| prefix.push(e))
                    .unwrap();
            }
            let saved = original.fork().unwrap();
            assert!(
                original.snapshot_storage_bytes().is_none(),
                "custom state without an audited estimate must fail closed"
            );
            let mut child = saved.fork().unwrap();
            assert_eq!(
                calls.get(),
                split,
                "fork must not re-decode any committed token"
            );
            let mut baseline = Vec::new();
            let mut branch = Vec::new();
            for &byte in &input.as_bytes()[split..] {
                original
                    .push(u32::from(byte), &mut |e| baseline.push(e))
                    .unwrap();
                child
                    .push(u32::from(byte), &mut |e| branch.push(e))
                    .unwrap();
            }
            original
                .finish(FinishReason::Eos, &mut |e| baseline.push(e))
                .unwrap();
            child
                .finish(FinishReason::Eos, &mut |e| branch.push(e))
                .unwrap();
            assert_eq!(branch, baseline, "split {split}");
            assert_eq!(calls.get(), split + 2 * (input.len() - split));
            // Reuse the saved state after both descendants advanced.
            let mut sibling = saved.fork().unwrap();
            let mut repeated = Vec::new();
            for &byte in &input.as_bytes()[split..] {
                sibling
                    .push(u32::from(byte), &mut |e| repeated.push(e))
                    .unwrap();
            }
            sibling
                .finish(FinishReason::Eos, &mut |e| repeated.push(e))
                .unwrap();
            assert_eq!(repeated, baseline);
            prefix.extend(baseline);
            assert_eq!(visible_text(&prefix), "Hello  done");
            assert_eq!(reasoning_text(&prefix), "why 🦀");
            assert_eq!(tool_arguments(&prefix, 0), r#"{"city":"Bogotá"}"#);
            assert_exactly_one_finished(&prefix, FinishReason::StopSequence);
        }
    }

    #[test]
    fn parser_fork_preserves_undelivered_events_and_terminal_state() {
        let mut parent = ToolRuntimeParser::new(Box::new(SyntheticParser::default()), [], ["STOP"]);
        parent.push("visibleSTOP").unwrap();
        let mut child = parent.fork().unwrap();
        let events = parent.take_events();
        assert_eq!(child.take_events(), events);
        assert!(child.take_events().is_empty());
        assert!(child.is_finished());
        child.finish(FinishReason::Eos).unwrap();
        assert!(child.take_events().is_empty());
        assert_exactly_one_finished(&events, FinishReason::StopSequence);
    }

    #[test]
    fn committed_cursor_yields_between_prefill_chunks_without_token_or_semantic_commit() {
        struct PrefixSource {
            remaining: usize,
            source: SyntheticModel,
        }
        impl CommittedTokenSource for PrefixSource {
            type Error = Infallible;
            fn advance(&mut self) -> Result<SourceAdvancement, Self::Error> {
                if self.remaining > 0 {
                    self.remaining -= 1;
                    return Ok(SourceAdvancement::Progress);
                }
                self.source.advance()
            }
            fn grammar_is_complete(&mut self) -> Result<bool, Self::Error> {
                self.source.grammar_is_complete()
            }
        }
        let calls = Rc::new(Cell::new(0));
        let mut source = PrefixSource {
            remaining: 2,
            source: SyntheticModel::new([65, 66], None, calls.clone()),
        };
        let mut pipeline = CommittedTokenPipeline::new(
            RawTokenDecoder::new(SyntheticCommittedDecoder, []),
            ToolRuntimeParser::text([] as [&str; 0]),
        );
        let mut cursor = super::CommittedGenerationCursor::new(&[], NonZeroUsize::new(2).unwrap());
        let cancellation = GenerationCancellationToken::new();
        let mut events = Vec::new();
        for remaining in [1, 0] {
            cursor
                .step(&mut source, &mut pipeline, &cancellation, &mut |event| {
                    events.push(event)
                })
                .unwrap();
            assert_eq!(source.remaining, remaining);
            assert_eq!(calls.get(), 0);
            assert!(cursor.sequence.tokens().is_empty());
            assert!(events.is_empty());
            assert_eq!(cursor.finish_reason(), None);
            let _saved_cursor = cursor.clone();
            let _saved_pipeline = pipeline.fork().unwrap();
        }
        while cursor.finish_reason().is_none() {
            cursor
                .step(&mut source, &mut pipeline, &cancellation, &mut |event| {
                    events.push(event)
                })
                .unwrap();
        }
        assert_eq!(calls.get(), 2);
        assert_eq!(cursor.sequence.tokens(), [65, 66]);
        assert_eq!(cursor.finish_reason(), Some(FinishReason::MaxTokens));
        assert_exactly_one_finished(&events, FinishReason::MaxTokens);
    }

    #[test]
    fn one_token_cursor_matches_ordinary_driver_and_retains_partial_state() {
        let bytes = "café 🦀STOP".as_bytes();
        let (expected_ids, expected_reason, expected_events, _) =
            synthetic_generation(bytes, None, &[], 100, &["STOP"]);
        let calls = Rc::new(Cell::new(0));
        let mut source =
            SyntheticModel::new(bytes.iter().map(|b| u32::from(*b)), None, calls.clone());
        let mut pipeline = CommittedTokenPipeline::new(
            RawTokenDecoder::new(SyntheticCommittedDecoder, []),
            ToolRuntimeParser::new(Box::new(SyntheticParser::default()), [], ["STOP"]),
        );
        let mut cursor =
            super::CommittedGenerationCursor::new(&[], NonZeroUsize::new(100).unwrap());
        let mut events = Vec::new();
        let cancellation = GenerationCancellationToken::new();
        while cursor.finish_reason().is_none() {
            let before = calls.get();
            cursor
                .step(&mut source, &mut pipeline, &cancellation, &mut |e| {
                    events.push(e)
                })
                .unwrap();
            assert_eq!(calls.get(), before + 1);
            // Holding/forking the host state between demands performs no decode,
            // stop finalization, source request or extra canonical commitment.
            let _saved_cursor = cursor.clone();
            let _saved_pipeline = pipeline.fork().unwrap();
            assert_eq!(calls.get(), before + 1);
        }
        assert_eq!(cursor.sequence.tokens(), expected_ids);
        assert_eq!(cursor.finish_reason(), Some(expected_reason));
        assert_eq!(events, expected_events);
        assert!(cursor
            .step(&mut source, &mut pipeline, &cancellation, &mut |_| {})
            .is_err());
        assert_eq!(calls.get(), expected_ids.len());
    }
}
