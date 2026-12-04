//! Bounded selected-position attention. One query's selected rows are live at a
//! time; gathering never broadcasts or copies the full history per query.
use crate::MlxTensor;
use oi_kit_inference_nn::IndexedAttentionInput;
use safemlx::{
    error::Exception,
    ops::{
        broadcast_to, concatenate_axis,
        indexing::{take_axis, TryIndexOp},
        r#where, zeros_dtype,
    },
    Array, Dtype, Stream,
};

pub(crate) fn positions(
    input: &IndexedAttentionInput<'_, MlxTensor>,
    batch: i32,
    query: i32,
    stream: &Stream,
) -> Result<Vec<Option<i32>>, Exception> {
    let array = input
        .selected_positions
        .as_array()
        .try_index_device((batch, query, ..), stream)?;
    if input
        .validity
        .is_some_and(|v| v.as_array().dtype() != Dtype::Bool)
    {
        return Err(Exception::custom("indexed validity must be boolean"));
    }
    if !matches!(array.dtype(), Dtype::Int32 | Dtype::Uint32) {
        return Err(Exception::custom(
            "indexed positions must be 32-bit integers",
        ));
    }
    if array.size() == 0 {
        return Ok(Vec::new());
    }
    let values = array.evaluated()?;
    let valid = input
        .validity
        .map(|value| {
            value
                .as_array()
                .try_index_device((batch, query, ..), stream)?
                .into_evaluated()
        })
        .transpose()?;
    let valid = valid.as_ref().map(|row| row.as_slice::<bool>());
    let eligible = |slot: usize| valid.is_none_or(|row| row[slot]);
    if array.dtype() == Dtype::Int32 {
        oi_kit_inference_nn::decode_indexed_positions(
            values.as_slice::<i32>().iter().copied().map(i64::from),
            eligible,
        )
    } else {
        oi_kit_inference_nn::decode_indexed_positions(
            values.as_slice::<u32>().iter().copied().map(i64::from),
            eligible,
        )
    }
    .map_err(|error| Exception::custom(error.to_string()))
}

fn mask_row(
    mask: Option<&MlxTensor>,
    input: &IndexedAttentionInput<'_, MlxTensor>,
    batch: i32,
    query: i32,
    tokens: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    let q = input.queries.as_array();
    let shape = [q.dim(0), q.dim(1), q.dim(2), tokens];
    let Some(mask) = mask else {
        return Array::zeros::<f32>(&[1, q.dim(1), 1, tokens], stream);
    };
    let mask = broadcast_to(mask.as_array(), &shape, stream)?
        .try_index_device((batch..batch + 1, .., query..query + 1, ..), stream)?;
    if mask.dtype() == Dtype::Bool {
        r#where(
            mask,
            Array::from_f32(0.0),
            Array::from_f32(f32::NEG_INFINITY),
            stream,
        )
    } else {
        mask.as_dtype(Dtype::Float32, stream)
    }
}

/// Runs selected attention with resident grouped-query source tensors.
pub fn indexed_sparse_attention(
    input: &IndexedAttentionInput<'_, MlxTensor>,
    stream: &Stream,
) -> Result<Array, Exception> {
    if input.queries.as_array().shape().get(2) == Some(&1)
        && stream.get_device()?.get_type()? == safemlx::DeviceType::Gpu
    {
        return resident_decode(input, stream);
    }
    resident_selected_attention(input, stream)
}

// Some attention mechanisms use the same immutable array for keys and values.
fn map_key_values(
    keys: &Array,
    values: &Array,
    transform: impl Fn(&Array) -> Result<Array, Exception>,
) -> Result<[Array; 2], Exception> {
    let mapped_keys = transform(keys)?;
    let mapped_values = if keys.graph_identity() == values.graph_identity() {
        mapped_keys.clone()
    } else {
        transform(values)?
    };
    Ok([mapped_keys, mapped_values])
}

fn gather_resident_rows(
    input: &IndexedAttentionInput<'_, MlxTensor>,
    batch: i32,
    positions: impl Iterator<Item = i32>,
    heads: Option<&Array>,
    stream: &Stream,
) -> Result<[Array; 2], Exception> {
    let origin = i64::from(input.key_position_offset);
    let length = i64::from(input.keys.as_array().dim(2));
    let indexes = positions
        .map(|position| {
            let index = i64::from(position) - origin;
            if index < 0 || index >= length {
                return Err(Exception::custom(
                    "indexed position is outside retained source",
                ));
            }
            Ok(index as i32)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let indexes = Array::from_slice(&indexes, &[indexes.len() as i32]);
    let gather = |source: &Array| {
        if let Some(heads) = heads {
            return source
                .try_index_device((batch, heads, &indexes, ..), stream)?
                .expand_dims(0, stream);
        }
        let batch = source.try_index_device((batch..batch + 1, .., .., ..), stream)?;
        take_axis(batch, &indexes, 2, stream)
    };
    map_key_values(input.keys.as_array(), input.values.as_array(), gather)
}

// One resident query per batch needs no host position list or reader lease.
// Keep indices and validity on-device and retain assertions until completion.
fn resident_decode(
    input: &IndexedAttentionInput<'_, MlxTensor>,
    stream: &Stream,
) -> Result<Array, Exception> {
    input
        .validate()
        .map_err(|e| Exception::custom(e.to_string()))?;
    let q = input.queries.as_array();
    let source_keys = input.keys.as_array();
    let source_values = input.values.as_array();
    let length = source_keys.dim(2);
    let selected = input.selected_positions.as_array().dim(2);
    if !matches!(
        input.selected_positions.as_array().dtype(),
        Dtype::Int32 | Dtype::Uint32
    ) || input
        .validity
        .is_some_and(|v| v.as_array().dtype() != Dtype::Bool)
    {
        return Err(Exception::custom(
            "indexed positions/validity must be 32-bit integers/boolean",
        ));
    }
    let mut outputs = Vec::new();
    for batch in 0..q.dim(0) {
        let positions = input
            .selected_positions
            .as_array()
            .try_index_device((batch, 0, ..), stream)?
            .as_dtype(Dtype::Int64, stream)?;
        let mut valid = positions.ne(Array::from_int(-1), stream)?;
        if let Some(validity) = input.validity {
            valid = valid.logical_and(
                validity
                    .as_array()
                    .try_index_device((batch, 0, ..), stream)?,
                stream,
            )?;
        }
        let indices = positions.subtract(Array::from_int(input.key_position_offset), stream)?;
        let in_range = indices
            .ge(Array::from_int(0), stream)?
            .logical_and(indices.lt(Array::from_int(length), stream)?, stream)?;
        super::super::tensor::register_device_validation(
            valid
                .logical_and(in_range.logical_not(stream)?, stream)?
                .any(false, stream)?,
            "indexed position is outside retained source",
        )?;
        valid = valid.logical_and(in_range, stream)?;
        let safe = r#where(&valid, &indices, Array::from_int(0), stream)?
            .as_dtype(Dtype::Int32, stream)?;
        let row_valid = valid.reshape(&[1, 1, selected, 1], stream)?;
        let gather = |source: &Array| -> Result<Array, Exception> {
            if length == 0 {
                return zeros_dtype(
                    &[1, source.dim(1), selected, source.dim(3)],
                    source.dtype(),
                    stream,
                );
            }
            let rows = take_axis(
                source.try_index_device((batch..batch + 1, .., .., ..), stream)?,
                &safe,
                2,
                stream,
            )?;
            r#where(
                &row_valid,
                rows,
                Array::from_f32(0.).as_dtype(source.dtype(), stream)?,
                stream,
            )
        };
        let [keys, values] = map_key_values(source_keys, source_values, gather)?;
        let mask = r#where(
            valid.reshape(&[1, 1, 1, selected], stream)?,
            mask_row(input.mask, input, batch, 0, selected, stream)?,
            Array::from_f32(f32::NEG_INFINITY),
            stream,
        )?;
        outputs.push(attend_selected(
            input, batch, 0, keys, values, mask, stream,
        )?);
    }
    concatenate_axis(&outputs, 0, stream)
}

fn attend_selected(
    input: &IndexedAttentionInput<'_, MlxTensor>,
    batch: i32,
    query: i32,
    selected_keys: Array,
    selected_values: Array,
    selected_mask: Array,
    stream: &Stream,
) -> Result<Array, Exception> {
    let q = input.queries.as_array();
    let (keys, values, mask) = if let Some(local) = &input.local {
        let join = |local: &Array, selected: Array| {
            let local = local.try_index_device((batch..batch + 1, .., .., ..), stream)?;
            concatenate_axis(&[local, selected], 2, stream)
        };
        let local_keys = local.keys.as_array();
        let local_values = local.values.as_array();
        let shared = local_keys.graph_identity() == local_values.graph_identity()
            && selected_keys.graph_identity() == selected_values.graph_identity();
        let keys = join(local_keys, selected_keys)?;
        let values = if shared {
            keys.clone()
        } else {
            join(local_values, selected_values)?
        };
        let local_mask = mask_row(local.mask, input, batch, query, local_keys.dim(2), stream)?;
        (
            keys,
            values,
            concatenate_axis(&[local_mask, selected_mask], -1, stream)?,
        )
    } else {
        (selected_keys, selected_values, selected_mask)
    };
    let query = q.try_index_device((batch..batch + 1, .., query..query + 1, ..), stream)?;
    if keys.dim(2) == 0 {
        return zeros_dtype(&[1, q.dim(1), 1, values.dim(3)], q.dtype(), stream);
    }
    let mut output = super::attention_with_softcap(
        &query,
        &keys,
        &values,
        input.scale,
        Some(&mask),
        input.sinks.map(MlxTensor::as_array),
        None,
        input.arithmetic,
        stream,
    )?;
    if input.sinks.is_none() {
        let any = mask
            .gt(Array::from_f32(f32::NEG_INFINITY), stream)?
            .any_axis(-1, true, stream)?;
        output = r#where(any, output, Array::from_f32(0.), stream)?.as_dtype(q.dtype(), stream)?;
    }
    Ok(output)
}

// The resident host path keeps only one query's gathered values live.
fn resident_selected_attention(
    input: &IndexedAttentionInput<'_, MlxTensor>,
    stream: &Stream,
) -> Result<Array, Exception> {
    input
        .validate()
        .map_err(|e| Exception::custom(e.to_string()))?;
    let q = input.queries.as_array();
    // CPU grouped attention consumes contiguous [head, slot, channel] rows.
    // Index both axes to produce them in that order directly.
    let kv_heads = input.keys.as_array().dim(1);
    let cpu_heads = if kv_heads > 1 && stream.get_device()?.get_type()? == safemlx::DeviceType::Cpu
    {
        Some(Array::arange::<_, i32>(None, kv_heads, None, stream)?.expand_dims(1, stream)?)
    } else {
        None
    };
    let mut batches = Vec::new();
    for batch in 0..q.dim(0) {
        let mut outputs = Vec::new();
        for query in 0..q.dim(2) {
            let positions = positions(input, batch, query, stream)?;
            let selected = positions.len() as i32;
            let present = positions.iter().flatten().count();
            let valid = (present != positions.len()).then(|| {
                Array::from_slice(
                    &positions.iter().map(Option::is_some).collect::<Vec<_>>(),
                    &[selected],
                )
            });
            let gathered = if present > 0 {
                let safe = positions
                    .iter()
                    .map(|pos| pos.unwrap_or(input.key_position_offset));
                Some(gather_resident_rows(
                    input,
                    batch,
                    safe,
                    cpu_heads.as_ref(),
                    stream,
                )?)
            } else {
                None
            };
            let output =
                attend_gathered_row(input, batch, query, gathered, valid.as_ref(), stream)?;
            outputs.push(output);
        }
        batches.push(concatenate_axis(&outputs, 2, stream)?);
    }
    concatenate_axis(&batches, 0, stream)
}

pub(crate) fn attend_indexed_row(
    input: &IndexedAttentionInput<'_, MlxTensor>,
    batch: i32,
    query: i32,
    slots: &[Option<i32>],
    gathered: Option<[Array; 2]>,
    stream: &Stream,
) -> Result<Array, Exception> {
    let keys = input.keys.as_array();
    let values = input.values.as_array();
    let selected = input.selected_positions.as_array().dim(2);
    let gathered_count = 1 + slots.iter().flatten().max().copied().unwrap_or(-1);
    let valid = Array::from_slice(
        &slots.iter().map(Option::is_some).collect::<Vec<_>>(),
        &[selected],
    );
    let gathered = if let Some([gathered_keys, gathered_values]) = gathered {
        if gathered_keys.shape() != [1, keys.dim(1), gathered_count, keys.dim(3)]
            || gathered_values.shape() != [1, values.dim(1), gathered_count, values.dim(3)]
        {
            return Err(Exception::custom(
                "selected history reader returned incorrect row geometry",
            ));
        }
        let indexes = Array::from_slice(
            &slots
                .iter()
                .map(|slot| slot.unwrap_or(0))
                .collect::<Vec<_>>(),
            &[selected],
        );
        Some(map_key_values(
            &gathered_keys,
            &gathered_values,
            |source| take_axis(source, &indexes, 2, stream),
        )?)
    } else {
        None
    };
    attend_gathered_row(input, batch, query, gathered, Some(&valid), stream)
}

fn attend_gathered_row(
    input: &IndexedAttentionInput<'_, MlxTensor>,
    batch: i32,
    query: i32,
    gathered: Option<[Array; 2]>,
    valid: Option<&Array>,
    stream: &Stream,
) -> Result<Array, Exception> {
    let keys = input.keys.as_array();
    let values = input.values.as_array();
    let selected = input.selected_positions.as_array().dim(2);
    let mut selected_mask = mask_row(input.mask, input, batch, query, selected, stream)?;
    if let Some(valid) = valid {
        selected_mask = r#where(
            valid.reshape(&[1, 1, 1, selected], stream)?,
            selected_mask,
            Array::from_f32(f32::NEG_INFINITY),
            stream,
        )?;
    }
    let [selected_keys, selected_values] = match (gathered, valid) {
        (Some([keys, values]), Some(valid)) => {
            let row_valid = valid.reshape(&[1, 1, selected, 1], stream)?;
            // A harmless gather index can still refer to a NaN.
            map_key_values(&keys, &values, |source| {
                r#where(
                    &row_valid,
                    source,
                    Array::from_f32(0.).as_dtype(source.dtype(), stream)?,
                    stream,
                )
            })?
        }
        (Some(rows), None) => rows,
        (None, _) => map_key_values(keys, values, |source| {
            zeros_dtype(
                &[1, source.dim(1), selected, source.dim(3)],
                source.dtype(),
                stream,
            )
        })?,
    };
    let output = attend_selected(
        input,
        batch,
        query,
        selected_keys.as_dtype(keys.dtype(), stream)?,
        selected_values.as_dtype(values.dtype(), stream)?,
        selected_mask,
        stream,
    )?;
    // Complete the bounded gather/attention graph before retaining the
    // next query. Only completed output rows accumulate across a prefill.
    safemlx::transforms::eval([&output])?;
    Ok(output)
}
