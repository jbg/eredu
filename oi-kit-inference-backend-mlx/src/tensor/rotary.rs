use oi_kit_inference_nn::multimodal::{MultiAxisRotaryLayout, MultiAxisRotarySpec};
use safemlx::{
    error::Result,
    ops::{concatenate_axis, indexing::TryIndexOp, maximum, zeros_dtype},
    Array, Dtype, Stream,
};

pub(super) fn tables(
    positions: &Array,
    spec: &MultiAxisRotarySpec,
    dimensions: i32,
    context: &Stream,
) -> Result<(Array, Array)> {
    // Each layout duplicates either each axis separately or the complete frequency half.
    let sections = match spec.layout {
        MultiAxisRotaryLayout::IndependentAxes => per_axis_angles(positions, spec, context)?,
        MultiAxisRotaryLayout::SplitHalves => {
            let axes = per_axis_angles(positions, spec, context)?;
            vec![concatenate_axis(&axes, -1, context)?]
        }
        MultiAxisRotaryLayout::RoundRobinSections
        | MultiAxisRotaryLayout::RoundRobinSectionsWithZeroOverflow => {
            vec![round_robin_angles(positions, spec, dimensions, context)?]
        }
    };
    let mut cosines = Vec::with_capacity(sections.len() * 2);
    let mut sines = Vec::with_capacity(sections.len() * 2);
    for angles in sections {
        let cosine = angles.cos(context)?;
        let sine = angles.sin(context)?;
        cosines.extend([cosine.clone(), cosine]);
        sines.extend([sine.clone(), sine]);
    }
    Ok((
        concatenate_axis(&cosines, -1, context)?,
        concatenate_axis(&sines, -1, context)?,
    ))
}

fn per_axis_angles(
    positions: &Array,
    spec: &MultiAxisRotarySpec,
    context: &Stream,
) -> Result<Vec<Array>> {
    let mut axis_angles = Vec::with_capacity(spec.axes.len());
    for (axis_index, axis) in spec.axes.iter().enumerate() {
        let inv = (0..axis.dimensions)
            .step_by(2)
            .map(|index| 1.0 / spec.base.powf(index as f32 / axis.dimensions as f32))
            .collect::<Vec<_>>();
        let inv = Array::from_slice(&inv, &[1, inv.len() as i32]).copy(context)?;
        let positions = positions.try_index_device((.., axis_index as i32), context)?;
        let positions = positions.add(Array::from_int(axis.position_offset), context)?;
        let positions = maximum(positions, Array::from_int(spec.minimum_position), context)?;
        let positions = positions
            .as_dtype(Dtype::Float32, context)?
            .expand_dims(-1, context)?;
        axis_angles.push(positions.multiply(inv, context)?);
    }
    Ok(axis_angles)
}

fn round_robin_angles(
    positions: &Array,
    spec: &MultiAxisRotarySpec,
    dimensions: i32,
    context: &Stream,
) -> Result<Array> {
    let axes = positions.dim(1);
    let half = dimensions / 2;
    let offsets = Array::from_iter(spec.axes.iter().map(|axis| axis.position_offset), &[axes]);
    let positions = positions.add(offsets, context)?;
    let positions = maximum(positions, Array::from_int(spec.minimum_position), context)?;
    let lanes: Vec<_> = (0..half)
        .map(|i| {
            spec.round_robin_axis(i as usize)
                .map_or(axes, |axis| axis as i32)
        })
        .collect();
    // Unassigned frequencies use zero even when the minimum position is positive.
    let positions = if lanes.contains(&axes) {
        let zero = zeros_dtype(&[positions.dim(0), 1], positions.dtype(), context)?;
        concatenate_axis(&[positions, zero], 1, context)?
    } else {
        positions
    };
    let lanes = Array::from_slice(&lanes, &[half]);
    let selected = positions
        .as_dtype(Dtype::Float32, context)?
        .take_axis(lanes, 1, context)?;
    let inv = (0..half)
        .map(|index| 1.0 / spec.base.powf(2.0 * index as f32 / dimensions as f32))
        .collect::<Vec<_>>();
    let inv = Array::from_slice(&inv, &[1, half]).copy(context)?;
    selected.multiply(inv, context)
}
