//! Shared tower invocation geometry. Storage facts remain invocation-local: lazy
//! execution, returned features and parameter owners do not share one lifetime.
use super::{VisionAttentionPolicy, VisionConfig, VisionMode};
use oi_kit_inference_nn::{
    mechanism_memory::{element_bytes, MechanismInvocation, MechanismMemoryContract},
    AttentionArithmetic, Error, TensorElementType,
};
use std::collections::BTreeMap;

/// A compact group of equal invocations in one architecture-owned component.
#[derive(Debug, Clone)]
pub struct VisionMemoryInvocation {
    /// Stable relative component identity; independent from checkpoint container.
    pub component: String,
    /// Number of invocations with the same geometry (e.g. equal video frames).
    pub repetitions: u64,
    /// Exact operator geometry under the report's declared activation representation.
    pub invocation: MechanismInvocation,
    /// Selected native facts for one invocation, including unknowns and retention.
    pub memory: MechanismMemoryContract,
}

/// Request-specific shared vision facts, not a physical live-memory admission.
#[derive(Debug, Clone)]
pub struct VisionMemoryReport {
    /// Assumed floating activation representation. Promotion is not inferred from weights.
    pub activation_element: TensorElementType,
    /// Architecture-owned host array payload bytes across setup phases.
    /// Neither peak storage nor Vec capacity; excludes backend helper host arrays,
    /// objects and allocator overhead.
    pub host_setup_logical_bytes: u64,
    /// Logical final and DeepStack output bytes under the declared representation.
    pub retained_output_logical_bytes: u64,
    /// Compact native invocation groups. Do not sum these as simultaneous allocations.
    pub invocations: Vec<VisionMemoryInvocation>,
    /// Whole-tower facts that remain unresolved even when operator facts are available.
    pub missing: Vec<String>,
}

fn overflow() -> Error {
    Error::backend("vision memory geometry overflowed")
}
fn mul(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_mul(b).ok_or_else(overflow)
}
fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or_else(overflow)
}
fn count(map: &mut BTreeMap<u64, u64>, size: u64, repetitions: u64) -> Result<(), Error> {
    if size != 0 && repetitions != 0 {
        let previous = map.get(&size).copied().unwrap_or(0);
        map.insert(size, add(previous, repetitions)?);
    }
    Ok(())
}

/// Builds full/window segment histograms without one allocation per patch or frame.
fn segments(
    config: &VisionConfig,
    grids: &[(i32, i32, i32)],
) -> Result<(u64, BTreeMap<u64, u64>, BTreeMap<u64, u64>), Error> {
    oi_kit_inference_nn::sequence_layout::validate_patch_grid(
        grids,
        config.spatial_merge_size,
        None,
    )
    .map_err(Error::backend)?;
    if config.mode == VisionMode::WindowScheduled && config.window_size <= 0 {
        return Err(Error::backend("vision window size must be positive"));
    }
    let merge = config.spatial_merge_size as u64;
    let unit = mul(merge, merge)?;
    let mut patches = 0;
    let mut full = BTreeMap::new();
    let mut windows = BTreeMap::new();
    for &(time, height, width) in grids {
        let (time, height, width) = (time as u64, height as u64, width as u64);
        let area = mul(height, width)?;
        patches = add(patches, mul(time, area)?)?;
        count(&mut full, area, time)?;
        if config.mode == VisionMode::WindowScheduled {
            let window = config.window_size as u64 / merge / config.patch_size as u64;
            if window == 0 {
                return Err(Error::backend("vision window has no merged patches"));
            }
            let (height, width) = (height / merge, width / merge);
            // Full rectangles and at most three partial edge/corner shapes.
            for (h, nh) in [(window, height / window), (height % window, 1)] {
                for (w, nw) in [(window, width / window), (width % window, 1)] {
                    count(
                        &mut windows,
                        mul(mul(h, w)?, unit)?,
                        mul(mul(time, nh)?, nw)?,
                    )?;
                }
            }
        }
    }
    if config.mode == VisionMode::DeepStack {
        windows = full.clone();
    }
    Ok((patches, full, windows))
}

impl VisionConfig {
    /// Logical architecture-owned host array payload across setup phases.
    /// This geometry-only calculation allocates no per-patch/frame catalog and
    /// queries no native mechanism. Pass all grids in a joint encoder invocation;
    /// their combined patch extent must fit the encoder's signed geometry.
    /// Excludes Vec capacity, backend helper arrays, native storage and pools.
    pub fn host_setup_logical_bytes(
        &self,
        grids: impl IntoIterator<Item = (i32, i32, i32)>,
    ) -> Result<u64, Error> {
        self.validate().map_err(Error::backend)?;
        let merge = self.spatial_merge_size as u64;
        let unit = mul(merge, merge)?;
        let mut patches = 0u64;
        let mut spatial_patches = 0u64;
        let mut grid_count = 0u64;
        let mut full_chunks = 0u64;
        let mut window_chunks = 0u64;
        for grid in grids {
            let n = oi_kit_inference_nn::sequence_layout::validate_patch_grid(
                std::slice::from_ref(&grid),
                self.spatial_merge_size,
                None,
            )
            .map_err(Error::backend)?;
            patches = add(patches, n as u64)?;
            i32::try_from(patches).map_err(|_| overflow())?;
            let (time, height, width) = (grid.0 as u64, grid.1 as u64, grid.2 as u64);
            spatial_patches = add(spatial_patches, mul(height, width)?)?;
            grid_count += 1;
            full_chunks = add(full_chunks, time)?;
            let windows = if self.mode == VisionMode::WindowScheduled {
                if self.window_size <= 0 {
                    return Err(Error::backend("vision window size must be positive"));
                }
                let window = self.window_size as u64 / merge / self.patch_size as u64;
                if window == 0 {
                    return Err(Error::backend("vision window has no merged patches"));
                }
                mul(
                    mul(
                        (height / merge).div_ceil(window),
                        (width / merge).div_ceil(window),
                    )?,
                    time,
                )?
            } else {
                0
            };
            window_chunks = add(window_chunks, windows)?;
        }
        let position_bytes = if self.antialias_positions && patches != 0 {
            // Learned table IDs, merge-major positions, and gather IDs.
            add(
                mul(self.num_position_embeddings as u64, 4)?,
                mul(patches, 16)?,
            )?
        } else if self.mode == VisionMode::DeepStack {
            // Four-corner samples and ID/weight arrays for one frame per grid.
            let interpolation = mul(spatial_patches, 64)?;
            if patches == spatial_patches {
                interpolation
            } else {
                // Compact spatial grids and the gather expanding frame positions.
                add(interpolation, add(mul(grid_count, 12)?, mul(patches, 4)?)?)?
            }
        } else {
            mul(patches, 4)?
        };
        // Both schedules retain the merge-group order. Only windowed execution
        // constructs an inverse and separate chunk lengths. Totals span phases.
        let order_bytes = if self.mode == VisionMode::WindowScheduled {
            8
        } else {
            4
        };
        add(
            add(position_bytes, mul(patches, 20)?)?,
            add(
                mul(patches / unit, order_bytes)?,
                mul(add(full_chunks, window_chunks)?, 4)?,
            )?,
        )
    }
}

impl super::Declaration {
    /// Composes exact shared-tower normalization, projection, rotary and segmented-attention geometry
    /// with side-effect-free backend facts. `element` is explicit: promotion and
    /// physical dtype are unresolved until the selected binding establishes them.
    /// This report must never be treated as a total physical-memory upper bound.
    pub fn memory_report(
        &self,
        grids: &[(i32, i32, i32)],
        element: TensorElementType,
        mut mechanism: impl FnMut(&MechanismInvocation) -> Result<MechanismMemoryContract, Error>,
        mut segment: impl FnMut(&MechanismInvocation) -> Result<MechanismMemoryContract, Error>,
    ) -> Result<VisionMemoryReport, Error> {
        self.validate().map_err(Error::backend)?;
        if !matches!(
            element,
            TensorElementType::F16
                | TensorElementType::Bf16
                | TensorElementType::F32
                | TensorElementType::F64
        ) {
            return Err(Error::backend(
                "vision activation representation must be floating point",
            ));
        }
        let mut report = VisionMemoryReport {
            activation_element: element,
            host_setup_logical_bytes: 0,
            retained_output_logical_bytes: 0,
            invocations: Vec::new(),
            missing: Vec::new(),
        };
        if grids.is_empty() {
            return Ok(report);
        }
        let (patches, full, windows) = segments(self, grids)?;
        let unit = mul(
            self.spatial_merge_size as u64,
            self.spatial_merge_size as u64,
        )?;
        let merged = patches / unit;
        report.host_setup_logical_bytes = self.host_setup_logical_bytes(grids.iter().copied())?;
        report.retained_output_logical_bytes = mul(
            mul(
                mul(merged, self.out_hidden_size as u64)?,
                self.deepstack_layer_count() as u64 + 1,
            )?,
            element_bytes(element),
        )?;
        let patch = self.patch();
        let mut patch_geometry = patch.geometry;
        let repetitions = if patch.split_temporal {
            patch_geometry.temporal = 1;
            patch.geometry.temporal as u64
        } else {
            1
        };
        // Patch projection uses an unbound linear. With separate temporal products the
        // architecture adds the shared bias after the last product has been reduced.
        let invocation =
            patch_geometry.memory_invocation(patches, element, !patch.split_temporal)?;
        let memory = mechanism(&invocation)?;
        memory.validate()?;
        report.invocations.push(VisionMemoryInvocation {
            component: "patch_embed.proj".into(),
            repetitions,
            invocation,
            memory,
        });
        let invocation = self
            .rotary_spec()?
            .memory_invocation(&[patches, 2], TensorElementType::I32)?;
        let memory = mechanism(&invocation)?;
        memory.validate()?;
        report.invocations.push(VisionMemoryInvocation {
            component: "rotary.position_embeddings".into(),
            repetitions: 1,
            invocation,
            memory,
        });
        let declarations = &self.slots;
        let relative = |name: &str| -> String {
            name.strip_prefix(&format!("{}.", self.root()))
                .unwrap_or(name)
                .trim_end_matches(".weight")
                .to_owned()
        };
        let blocks = declarations
            .iter()
            .filter_map(|spec| match spec {
                super::specs::ParameterConstruction::Block(spec) => Some(spec),
                _ => None,
            })
            .collect::<Vec<_>>();
        let projections = declarations
            .iter()
            .flat_map(|spec| spec.projections())
            .map(|spec| (relative(spec.weight.id.as_str()), spec))
            .collect::<BTreeMap<_, _>>();
        let normalizations = declarations
            .iter()
            .flat_map(|spec| spec.normalizations())
            .filter_map(|spec| {
                spec.weight
                    .as_ref()
                    .map(|weight| (relative(weight.id.as_str()), spec))
            })
            .collect::<BTreeMap<_, _>>();
        let projected = |report: &mut VisionMemoryReport,
                         mechanism: &mut dyn FnMut(
            &MechanismInvocation,
        )
            -> Result<MechanismMemoryContract, Error>,
                         name: String,
                         rows|
         -> Result<(), Error> {
            let spec = projections
                .get(name.as_str())
                .ok_or_else(|| Error::backend(format!("unresolved vision projection {name}")))?;
            let invocation = MechanismInvocation::Projection {
                arithmetic: oi_kit_inference_nn::LinearArithmetic::Native,
                rows,
                input: spec.input as u64,
                output: spec.output as u64,
                format: spec.format.encoding(),
                element,
                weight_element: None,
                bias: spec.bias.is_some(),
                bias_element: None,
            };
            let memory = mechanism(&invocation)?;
            memory.validate()?;
            report.invocations.push(VisionMemoryInvocation {
                component: name,
                repetitions: 1,
                invocation,
                memory,
            });
            Ok(())
        };
        let normalized = |report: &mut VisionMemoryReport,
                          mechanism: &mut dyn FnMut(
            &MechanismInvocation,
        )
            -> Result<MechanismMemoryContract, Error>,
                          name: String,
                          rows|
         -> Result<(), Error> {
            let spec = normalizations
                .get(name.as_str())
                .ok_or_else(|| Error::backend(format!("unresolved vision normalization {name}")))?;
            let invocation = MechanismInvocation::LayerNormalization {
                arithmetic: spec.arithmetic,
                rows,
                width: spec.dimensions as u64,
                element,
                weight: spec.weight.is_some(),
                weight_element: None,
                bias: spec.bias.is_some(),
                bias_element: None,
            };
            invocation.logical_values()?;
            let memory = mechanism(&invocation)?;
            memory.validate()?;
            report.invocations.push(VisionMemoryInvocation {
                component: name,
                repetitions: 1,
                invocation,
                memory,
            });
            Ok(())
        };
        for (layer, block) in blocks[..self.layer_count()].iter().enumerate() {
            let geometry = block.attention.geometry;
            let prefix = format!("blocks.{layer}");
            normalized(
                &mut report,
                &mut mechanism,
                format!("{prefix}.norm1"),
                patches,
            )?;
            projected(
                &mut report,
                &mut mechanism,
                format!("{prefix}.attn.qkv"),
                patches,
            )?;
            let policy = self.layer_policy(layer).expect("validated schedule");
            let histogram = match policy.attention {
                VisionAttentionPolicy::Full => &full,
                VisionAttentionPolicy::Windowed => &windows,
            };
            for (&length, &repetitions) in histogram {
                let invocation = MechanismInvocation::Attention {
                    batch: 1,
                    query_heads: geometry.query_heads() as u64,
                    kv_heads: geometry.key_value_heads() as u64,
                    queries: length,
                    keys: length,
                    key_width: geometry.key_dimensions() as u64,
                    value_width: geometry.value_dimensions() as u64,
                    element,
                    arithmetic: AttentionArithmetic::Fused,
                    softcap: false,
                    sinks: false,
                };
                let memory = segment(&invocation)?;
                memory.validate()?;
                report.invocations.push(VisionMemoryInvocation {
                    component: format!("{prefix}.attn.segment.{length}"),
                    repetitions,
                    invocation,
                    memory,
                });
            }
            projected(
                &mut report,
                &mut mechanism,
                format!("{prefix}.attn.proj"),
                patches,
            )?;
            normalized(
                &mut report,
                &mut mechanism,
                format!("{prefix}.norm2"),
                patches,
            )?;
            projected(
                &mut report,
                &mut mechanism,
                format!("{prefix}.mlp.linear_fc1"),
                patches,
            )?;
            projected(
                &mut report,
                &mut mechanism,
                format!("{prefix}.mlp.linear_fc2"),
                patches,
            )?;
            if let Some(index) = policy.deepstack_merger {
                normalized(
                    &mut report,
                    &mut mechanism,
                    format!("deepstack_merger_list.{index}.norm"),
                    merged,
                )?;
                projected(
                    &mut report,
                    &mut mechanism,
                    format!("deepstack_merger_list.{index}.linear_fc1"),
                    merged,
                )?;
                projected(
                    &mut report,
                    &mut mechanism,
                    format!("deepstack_merger_list.{index}.linear_fc2"),
                    merged,
                )?;
            }
        }
        normalized(&mut report, &mut mechanism, "merger.norm".into(), patches)?;
        projected(
            &mut report,
            &mut mechanism,
            "merger.linear_fc1".into(),
            merged,
        )?;
        projected(
            &mut report,
            &mut mechanism,
            "merger.linear_fc2".into(),
            merged,
        )?;
        report.missing = [
            "activation representation is caller-declared; parameter dtype, promotion and mixed intermediate representations are not established",
            "patch kernel reshape/layout and unbound Tensor::linear lowering, learned-position lookup/interpolation, rotary application, activation, residual and index/concatenation native storage are undescribed",
            "backend helper host arrays (including rotary frequencies), host Vec capacities, allocator/object overhead and report construction storage are outside architecture host payload bytes",
            "lazy evaluation, layer retirement, returned output aliases and snapshot lifetimes lack a complete physical pool/owner schedule",
        ].into_iter().map(str::to_owned).collect();
        Ok(report)
    }
}
