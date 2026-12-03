//! Import rank-ordered tiktoken byte-BPE files into a fast tokenizer.

use std::{
    collections::{HashMap, HashSet},
    fs,
    ops::Range,
    path::Path,
};

use base64::{engine::general_purpose::STANDARD, Engine};
use serde::Deserialize;
use tokenizers::{
    decoders::byte_level::ByteLevel as ByteLevelDecoder,
    models::bpe::{Vocab, BPE},
    pre_tokenizers::{
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
        PreTokenizerWrapper,
    },
    AddedToken, SplitDelimiterBehavior, Tokenizer,
};

use crate::error::Error;

/// Official Kimi/K2 Unicode- and Han-aware pre-tokenization expression.
pub(crate) const KIMI_K2_PATTERN: &str = concat!(
    r"[\p{Han}]+|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*",
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+",
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"\p{N}{1,3}|",
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|",
    r"\s*[\r\n]+|\s+(?!\S)|\s+"
);

/// Meta Llama 4's published O200K split expression, also used by Muse Spark.
pub(crate) const LLAMA4_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*",
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+",
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

#[derive(Clone, Copy)]
enum MergePolicy {
    RankedPair,
    VocabularySplits,
}

#[derive(Debug, Deserialize)]
struct TokenizerConfig {
    #[serde(default)]
    added_tokens_decoder: HashMap<String, AddedTokenConfig>,
}

#[derive(Debug, Deserialize)]
struct AddedTokenConfig {
    content: String,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    normalized: bool,
    #[serde(default)]
    special: Option<bool>,
}

fn tokenizer_error(message: impl Into<String>) -> Error {
    Error::InvalidTokenizer(format!("invalid tiktoken checkpoint: {}", message.into()))
}

struct RankedTokens {
    bytes: Vec<u8>,
    ranges: Vec<Range<usize>>,
}

impl RankedTokens {
    fn len(&self) -> usize {
        self.ranges.len()
    }

    fn iter(&self) -> impl ExactSizeIterator<Item = &[u8]> {
        self.ranges.iter().map(|range| &self.bytes[range.clone()])
    }
}

fn read_ranks(path: &Path) -> Result<RankedTokens, Error> {
    let contents = fs::read_to_string(path)?;
    let line_count = contents.lines().count();
    let mut ranked = RankedTokens {
        bytes: Vec::new(),
        ranges: vec![0..0; line_count],
    };
    for (line_index, line) in contents.lines().enumerate() {
        let mut fields = line.split_ascii_whitespace();
        let encoded = fields.next().ok_or_else(|| {
            tokenizer_error(format!("line {} has no encoded token", line_index + 1))
        })?;
        let rank = fields
            .next()
            .ok_or_else(|| tokenizer_error(format!("line {} has no rank", line_index + 1)))?
            .parse::<usize>()
            .map_err(|error| {
                tokenizer_error(format!(
                    "line {} has an invalid rank: {error}",
                    line_index + 1
                ))
            })?;
        if fields.next().is_some() {
            return Err(tokenizer_error(format!(
                "line {} has trailing fields",
                line_index + 1
            )));
        }
        let start = ranked.bytes.len();
        STANDARD
            .decode_vec(encoded, &mut ranked.bytes)
            .map_err(|error| {
                tokenizer_error(format!(
                    "line {} has invalid base64 token bytes: {error}",
                    line_index + 1
                ))
            })?;
        if ranked.bytes.len() == start {
            return Err(tokenizer_error(format!(
                "line {} contains an empty token",
                line_index + 1
            )));
        }
        if rank >= line_count {
            return Err(tokenizer_error(format!(
                "rank {rank} exceeds the {line_count}-entry file"
            )));
        }
        if !ranked.ranges[rank].is_empty() {
            return Err(tokenizer_error(format!("duplicate rank {rank}")));
        }
        ranked.ranges[rank] = start..ranked.bytes.len();
    }
    // One unique in-range rank per line fills the table, in any file order.
    Ok(ranked)
}

fn byte_encoder() -> [char; 256] {
    let mut bytes = Vec::new();
    bytes.extend(33u16..=126);
    bytes.extend(161u16..=172);
    bytes.extend(174u16..=255);
    let mut codepoints = bytes.clone();
    let mut extra = 0u16;
    for byte in 0u16..=255 {
        if !bytes.contains(&byte) {
            bytes.push(byte);
            codepoints.push(256 + extra);
            extra += 1;
        }
    }
    let mut result = ['\0'; 256];
    for (byte, codepoint) in bytes.into_iter().zip(codepoints) {
        result[usize::from(byte)] = char::from_u32(u32::from(codepoint)).unwrap();
    }
    result
}

fn encoded_token(bytes: &[u8], encoder: &[char; 256]) -> String {
    bytes
        .iter()
        .map(|byte| encoder[usize::from(*byte)])
        .collect()
}

/// Finds the final pair by merging adjacent spans with a lower rank than the
/// whole token. Ties use the leftmost pair in the current partition.
fn ranked_split(
    ranks: &HashMap<&[u8], usize>,
    token: &[u8],
    token_rank: usize,
    boundaries: &mut Vec<usize>,
) -> Option<usize> {
    boundaries.clear();
    boundaries.extend(0..=token.len());
    while boundaries.len() > 3 {
        let (_, boundary) = boundaries
            .windows(3)
            .enumerate()
            .filter_map(|(index, span)| {
                let rank = *ranks.get(&token[span[0]..span[2]])?;
                (rank < token_rank).then_some((rank, index + 1))
            })
            .min_by_key(|&(rank, _)| rank)?;
        boundaries.remove(boundary);
    }
    (boundaries.len() == 3).then(|| boundaries[1])
}

fn build_byte_bpe(
    ranked: &RankedTokens,
    pattern: &str,
    policy: MergePolicy,
) -> Result<Tokenizer, Error> {
    let encoder = byte_encoder();
    let ranks = ranked
        .iter()
        .enumerate()
        .map(|(rank, token)| (token, rank))
        .collect::<HashMap<_, _>>();
    if ranks.len() != ranked.len() {
        return Err(tokenizer_error("duplicate base token bytes"));
    }
    if (0..=255u8).any(|byte| !ranks.contains_key([byte].as_slice())) {
        return Err(tokenizer_error("base vocabulary does not cover every byte"));
    }
    let vocab = ranked
        .iter()
        .enumerate()
        .map(|(rank, token)| {
            Ok((
                encoded_token(token, &encoder),
                u32::try_from(rank)
                    .map_err(|_| tokenizer_error("vocabulary exceeds u32 token IDs"))?,
            ))
        })
        .collect::<Result<Vocab, Error>>()?;
    let merges = match policy {
        MergePolicy::RankedPair => {
            let mut boundaries = Vec::new();
            ranked
                .iter()
                .enumerate()
                .filter(|(_, token)| token.len() > 1)
                .filter_map(|(rank, token)| {
                    let split = ranked_split(&ranks, token, rank, &mut boundaries)?;
                    let (left, right) = token.split_at(split);
                    Some((
                        encoded_token(left, &encoder),
                        encoded_token(right, &encoder),
                    ))
                })
                .collect()
        }
        MergePolicy::VocabularySplits => {
            let mut merges = Vec::new();
            let mut splits = Vec::new();
            for token in ranked.iter() {
                splits.clear();
                for index in 1..token.len() {
                    let (left, right) = token.split_at(index);
                    if let (Some(&left_rank), Some(&right_rank)) =
                        (ranks.get(left), ranks.get(right))
                    {
                        splits.push((left_rank, right_rank, index));
                    }
                }
                splits.sort_unstable();
                for &(_, _, index) in &splits {
                    let (left, right) = token.split_at(index);
                    merges.push((
                        encoded_token(left, &encoder),
                        encoded_token(right, &encoder),
                    ));
                }
            }
            merges
        }
    };
    let mut tokenizer = Tokenizer::new(
        BPE::builder()
            .vocab_and_merges(vocab, merges)
            .ignore_merges(matches!(policy, MergePolicy::VocabularySplits))
            .build()?,
    );
    tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
        PreTokenizerWrapper::Split(Split::new(
            SplitPattern::Regex(pattern.into()),
            SplitDelimiterBehavior::Isolated,
            false,
        )?),
        PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, false, false)),
    ])));
    tokenizer.with_decoder(Some(ByteLevelDecoder::new(false, false, true)));
    Ok(tokenizer)
}

fn special_tokens(config_path: &Path, base_count: usize) -> Result<Vec<AddedToken>, Error> {
    let config: TokenizerConfig = serde_json::from_slice(&fs::read(config_path)?)?;
    let special_count = 258usize;
    let end = base_count
        .checked_add(special_count)
        .ok_or_else(|| tokenizer_error("special-token ID range overflows"))?;
    let configured = config
        .added_tokens_decoder
        .into_iter()
        .map(|(id, token)| {
            let id = id
                .parse::<usize>()
                .map_err(|error| tokenizer_error(format!("invalid special-token ID: {error}")))?;
            if !(base_count..end).contains(&id) {
                return Err(tokenizer_error(format!(
                    "special-token ID {id} is outside {base_count}..{end}"
                )));
            }
            Ok((id, token.content))
        })
        .collect::<Result<HashMap<_, _>, Error>>()?;
    Ok((base_count..end)
        .map(|id| {
            AddedToken::from(
                configured
                    .get(&id)
                    .cloned()
                    .unwrap_or_else(|| format!("<|reserved_token_{id}|>")),
                true,
            )
            .normalized(false)
        })
        .collect())
}

/// Loads the official Kimi/K2 `tiktoken.model` and registers its complete
/// contiguous reserved-token range without permitting partial registration.
pub fn load_kimi_k2(model_dir: &Path) -> Result<Tokenizer, Error> {
    let ranked = read_ranks(&model_dir.join("tiktoken.model"))?;
    let mut tokenizer = build_byte_bpe(&ranked, KIMI_K2_PATTERN, MergePolicy::RankedPair)?;
    let tokens = special_tokens(&model_dir.join("tokenizer_config.json"), ranked.len())?;
    tokenizer.add_special_tokens(tokens)?;
    for id in ranked.len()..ranked.len() + 258 {
        if tokenizer.id_to_token(id as u32).is_none() {
            return Err(tokenizer_error(format!(
                "special token {id} was not registered atomically"
            )));
        }
    }
    Ok(tokenizer)
}

/// Reconstructs the published Muse Spark L4 byte-BPE tokenizer from
/// `l4_200k_base` and `tokenizer_config.json`. Only the 1,818 declared added
/// tokens are registered; unused model-output rows remain outside the vocabulary.
/// Chat prompts supply their own BOS token, as in the published fast tokenizer.
pub fn load_muse_spark(model_dir: &Path) -> Result<Tokenizer, Error> {
    let ranked = read_ranks(&model_dir.join("l4_200k_base"))?;
    if ranked.len() != 200_000 {
        return Err(tokenizer_error("Muse Spark requires 200000 base ranks"));
    }
    let mut tokenizer = build_byte_bpe(&ranked, LLAMA4_PATTERN, MergePolicy::VocabularySplits)?;
    let config: TokenizerConfig =
        serde_json::from_slice(&fs::read(model_dir.join("tokenizer_config.json"))?)?;
    register_complete_tokens(&mut tokenizer, config, 200_000, 1_818)?;
    Ok(tokenizer)
}

fn register_complete_tokens(
    tokenizer: &mut Tokenizer,
    config: TokenizerConfig,
    base_count: u32,
    count: u32,
) -> Result<(), Error> {
    let end = base_count + count;
    let mut configured = std::collections::BTreeMap::new();
    let mut contents = HashSet::new();
    for (id, token) in config.added_tokens_decoder {
        let id = id
            .parse::<u32>()
            .map_err(|_| tokenizer_error("invalid added-token ID"))?;
        if !(base_count..end).contains(&id) || configured.contains_key(&id) {
            return Err(tokenizer_error(format!("unexpected added-token ID {id}")));
        }
        if token.single_word
            || token.lstrip
            || token.rstrip
            || token.normalized
            || token.special == Some(false)
        {
            return Err(tokenizer_error(format!(
                "added-token flags at {id} differ from the Muse Spark contract"
            )));
        }
        if token.content.is_empty()
            || !contents.insert(token.content.clone())
            || tokenizer.token_to_id(&token.content).is_some()
        {
            return Err(tokenizer_error(format!(
                "duplicate or empty added token at {id}"
            )));
        }
        configured.insert(id, token.content);
    }
    let tokens = (base_count..end)
        .map(|id| {
            configured
                .get(&id)
                .cloned()
                .map(|token| AddedToken::from(token, true).normalized(false))
                .ok_or_else(|| tokenizer_error(format!("missing added-token ID {id}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    tokenizer.add_special_tokens(tokens)?;
    for (id, token) in configured {
        if tokenizer.token_to_id(&token) != Some(id) {
            return Err(tokenizer_error(format!("added-token ID {id} was remapped")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{byte_encoder, encoded_token, load_kimi_k2, ranked_split};
    use std::collections::HashMap;

    #[test]
    fn incomplete_or_colliding_added_tokens_never_return_a_partial_tokenizer() {
        for added in [
            serde_json::json!({"0":{"content":"first"}}),
            serde_json::json!({"0":{"content":"same"},"1":{"content":"same"}}),
            serde_json::json!({"0":{"content":"first"},"3":{"content":"third"}}),
            serde_json::json!({"0":{"content":"first"},"1":{"content":"second","lstrip":true}}),
        ] {
            let config =
                serde_json::from_value(serde_json::json!({"added_tokens_decoder":added})).unwrap();
            let mut tokenizer =
                tokenizers::Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
            assert!(super::register_complete_tokens(&mut tokenizer, config, 0, 2).is_err());
            assert_eq!(tokenizer.get_vocab_size(true), 0);
        }
    }

    #[test]
    fn gpt2_byte_alphabet_is_bijective() {
        let encoder = byte_encoder();
        assert_eq!(
            encoder
                .iter()
                .copied()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            256
        );
        assert_eq!(encoded_token(b"hello", &encoder), "hello");
        assert_eq!(encoder[0], 'Ā');
        assert_eq!(encoder[b' ' as usize], 'Ġ');
    }

    #[test]
    #[ignore = "requires KIMI_LINEAR_MODEL_DIR with tiktoken.model"]
    fn official_kimi_tokenizer_round_trips_representative_text() {
        let dir = std::env::var_os("KIMI_LINEAR_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .expect("KIMI_LINEAR_MODEL_DIR");
        let tokenizer = load_kimi_k2(&dir).unwrap();
        for text in [
            "Hello 世界!",
            "I'm testing contractions, whitespace, and emoji 🚀.",
            "第一行\n\nSecond line 123456",
        ] {
            let encoding = tokenizer.encode(text, false).unwrap();
            assert_eq!(tokenizer.decode(encoding.get_ids(), false).unwrap(), text);
        }
        assert_eq!(tokenizer.token_to_id("[BOS]"), Some(163584));
        assert_eq!(tokenizer.token_to_id("[EOS]"), Some(163585));
        assert_eq!(tokenizer.token_to_id("<|im_end|>"), Some(163586));
        assert_eq!(tokenizer.token_to_id("[UNK]"), Some(163838));
        assert_eq!(tokenizer.token_to_id("[PAD]"), Some(163839));
    }

    #[test]
    fn derives_the_last_ranked_merge() {
        let ranks = HashMap::from([
            (b"a".as_slice(), 0),
            (b"b".as_slice(), 1),
            (b"c".as_slice(), 2),
            (b"ab".as_slice(), 3),
            (b"abc".as_slice(), 4),
        ]);
        assert_eq!(ranked_split(&ranks, b"abc", 4, &mut Vec::new()), Some(2));
    }
}
