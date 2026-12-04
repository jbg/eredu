use safemlx::{
    error::Exception,
    ops::{
        argsort_axis, broadcast_to, concatenate_axis,
        indexing::{argmax_axis, take_along_axis, Ellipsis, TryIndexOp},
        sort_axis, unflatten,
    },
    Array, Dtype, Stream,
};

fn top_indices(scores: &Array, count: i32, stream: &Stream) -> Result<Array, Exception> {
    if count == 1 {
        return argmax_axis(scores, -1, true, stream);
    }
    // Stable ordering retains the first source index when scores tie.
    argsort_axis(scores.negative(stream)?, -1, stream)?
        .try_index_device((Ellipsis, ..count), stream)
}

pub(super) fn ranked_indices(
    scores: &Array,
    count: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    const BLOCK: i32 = 128;
    let width = scores.dim(-1);
    let blocks = width / BLOCK;
    if blocks / 2 < count {
        return top_indices(scores, count, stream)?.as_dtype(Dtype::Int32, stream);
    }

    // Every discarded block has at least count earlier or higher-scoring
    // block maxima ahead of it. None of its entries can win, even on a tie.
    let full_width = blocks * BLOCK;
    let full = scores.try_index_device((Ellipsis, ..full_width), stream)?;
    let maxima = unflatten(full, -1, &[blocks, BLOCK], stream)?.max_axis(-1, false, stream)?;
    let mut winners = top_indices(&maxima, count, stream)?;
    if count > 1 {
        // Restore source order before the final stable selection.
        winners = sort_axis(&winners, -1, stream)?;
    }
    let starts = winners
        .as_dtype(Dtype::Int32, stream)?
        .multiply(Array::from_int(BLOCK), stream)?
        .expand_dims(-1, stream)?;
    let offsets = Array::arange::<_, i32>(None, BLOCK, None, stream)?;
    let mut candidates = starts.add(offsets, stream)?.flatten(-2, -1, stream)?;
    let tail = width - full_width;
    if tail > 0 {
        // Keep the partial block intact; all candidate indices stay in bounds.
        let offsets = Array::arange::<_, i32>(None, tail, None, stream)?
            .add(Array::from_int(full_width), stream)?;
        let mut shape = scores.shape().to_vec();
        *shape.last_mut().unwrap() = tail;
        candidates = concatenate_axis(
            &[candidates, broadcast_to(offsets, &shape, stream)?],
            -1,
            stream,
        )?;
    }
    let finalists = take_along_axis(scores, &candidates, -1, stream)?;
    take_along_axis(
        &candidates,
        top_indices(&finalists, count, stream)?,
        -1,
        stream,
    )
}
