//! Bounded projection of canonical expert banks.

use std::{collections::BTreeMap, sync::Arc};

use crate::{
    mxfp8::MxFp8MatrixFormat,
    nvfp4::NvFp4MatrixFormat,
    recipe::{ArtifactCatalog, RecipeCatalog, RecipeInferenceCache},
    store::{
        validate_selection, BoundedReadProof, CheckpointLease, CheckpointSource,
        EncodedTensorLease, MemoryLease, PreparedCheckpointSource, PreparedTensorSource,
        ReadPolicy, SharedCheckpointSource, StoreError, TensorMetadata, TensorReadRequest,
        TensorSelection, TensorSourceProvenance, WeightStoreBackend, WeightStoreDiagnostics,
    },
    SourceTensorEncoding, StoredDtype,
};

/// Encoded expert banks and explicit companions of block-scaled projections.
#[derive(Debug)]
pub enum ExpertProjectionEncoding {
    /// E2M1 weights, block E4M3 scales, and an F32 factor derived from amax.
    NvFp4Amax {
        /// Per-expert block scale tensor.
        scale: String,
        /// F32 maximum for each expert.
        amax: String,
        /// Shared F32 outer-scale denominator.
        denominator: String,
    },
    /// E4M3FN weights with E8M0 scale bytes.
    MxFp8 {
        /// Per-expert E8M0 scale bytes.
        scale: String,
    },
    /// A source admitted to expose dense floating-point values.
    Dense,
    /// A block-encoded bank with the canonical gate/up row order.
    Packed {
        /// Encoding of the admitted blocks.
        ggml_type: eredu_gguf::GgmlType,
        /// Byte order of the admitted blocks.
        endian: eredu_gguf::Endian,
    },
}

/// Cold recipe for one packed matrix bank with leading expert axis.
#[derive(Debug)]
pub struct ExpertProjection {
    weight: String,
    encoding: ExpertProjectionEncoding,
    experts: usize,
    rows: usize,
    columns: usize,
    alternate_gate_up: bool,
}

impl ExpertProjection {
    /// Validates exact source and companion geometry without reading weights.
    pub fn new(
        source: &(impl crate::recipe::RecipeCatalog + ?Sized),
        weight: String,
        encoding: ExpertProjectionEncoding,
        shape: [usize; 3],
        alternate_gate_up: bool,
    ) -> Result<Self, StoreError> {
        let [experts, rows, columns] = shape;
        let projection = Self {
            weight,
            encoding,
            experts,
            rows,
            columns,
            alternate_gate_up,
        };
        projection.validate(source)?;
        Ok(projection)
    }

    fn validate(
        &self,
        source: &(impl crate::recipe::RecipeCatalog + ?Sized),
    ) -> Result<(), StoreError> {
        let shape = [self.experts, self.rows, self.columns];
        let [experts, rows, columns] = shape;
        let weight = &self.weight;
        let invalid = |detail: &str| StoreError::InvalidPreparation(format!("{weight}: {detail}"));
        let check = |key: &str, shape: &[usize], dtype: StoredDtype| {
            let metadata = source.tensor_metadata(key)?;
            if metadata.logical_shape != shape || metadata.stored_dtype != dtype {
                return Err(StoreError::PreparedCatalogMismatch { key: key.into() });
            }
            Ok(())
        };
        if shape.contains(&0)
            || (self.alternate_gate_up && rows % 2 != 0)
            || experts
                .checked_mul(rows)
                .and_then(|n| n.checked_mul(columns))
                .and_then(|n| n.checked_mul(4))
                .is_none()
        {
            return Err(invalid("invalid expert projection geometry"));
        }
        match &self.encoding {
            ExpertProjectionEncoding::NvFp4Amax {
                scale,
                amax,
                denominator,
            } => {
                let format = NvFp4MatrixFormat::new(rows, columns, 1)
                    .map_err(|e| invalid(&e.to_string()))?;
                let [_, packed] = format.packed_shape();
                let [_, blocks] = format.block_scale_shape();
                check(weight, &[experts, rows, packed], StoredDtype::U8)?;
                check(scale, &[experts, rows, blocks], StoredDtype::F8E4M3)?;
                check(amax, &[experts], StoredDtype::F32)?;
                check(denominator, &[1], StoredDtype::F32)?;
            }
            ExpertProjectionEncoding::MxFp8 { scale } => {
                let format =
                    MxFp8MatrixFormat::new(rows, columns).map_err(|e| invalid(&e.to_string()))?;
                let [_, blocks] = format.scale_shape();
                check(weight, &shape, StoredDtype::F8E4M3)?;
                check(scale, &[experts, rows, blocks], StoredDtype::U8)?;
            }
            ExpertProjectionEncoding::Dense => {
                let metadata = source.tensor_metadata(weight)?;
                if metadata.logical_shape != shape
                    || !matches!(
                        metadata.stored_dtype,
                        StoredDtype::F32 | StoredDtype::F16 | StoredDtype::BF16
                    )
                {
                    return Err(invalid(
                        "projection requires admitted dense floating output",
                    ));
                }
            }
            ExpertProjectionEncoding::Packed { ggml_type, .. } => {
                let metadata = source.tensor_metadata(weight)?;
                let (block, bytes) = ggml_type
                    .block_and_bytes()
                    .map_err(|error| invalid(&error.to_string()))?;
                let block = block as usize;
                let row_bytes = (columns / block).checked_mul(bytes as usize);
                if self.alternate_gate_up
                    || block == 1
                    || !columns.is_multiple_of(block)
                    || metadata.physical_shape != shape
                    || metadata.stored_dtype != StoredDtype::U8
                    || !row_bytes
                        .is_some_and(|width| metadata.logical_shape == [experts, rows, width])
                {
                    return Err(invalid(
                        "packed expert requires canonical block-encoded geometry",
                    ));
                }
            }
        }
        Ok(())
    }

    fn input_keys(&self) -> impl Iterator<Item = &str> {
        let companions = match &self.encoding {
            ExpertProjectionEncoding::NvFp4Amax {
                scale,
                amax,
                denominator,
            } => [
                Some(scale.as_str()),
                Some(amax.as_str()),
                Some(denominator.as_str()),
            ],
            ExpertProjectionEncoding::MxFp8 { scale } => [Some(scale.as_str()), None, None],
            ExpertProjectionEncoding::Dense | ExpertProjectionEncoding::Packed { .. } => [None; 3],
        };
        std::iter::once(self.weight.as_str()).chain(companions.into_iter().flatten())
    }

    /// Exact metadata of the decoded bank, inferred without acquiring a lease.
    fn output_metadata(&self, key: &str, dtype: ExpertProjectionDtype) -> TensorMetadata {
        let shape = vec![self.experts, self.rows, self.columns];
        let (stored_dtype, element_bytes) = match dtype {
            ExpertProjectionDtype::Bf16 => (StoredDtype::BF16, 2),
            ExpertProjectionDtype::F32 => (StoredDtype::F32, 4),
        };
        TensorMetadata {
            name: key.into(),
            logical_shape: shape.clone(),
            physical_shape: shape,
            stored_dtype,
            encoded_byte_len: (self.experts * self.rows * self.columns * element_bytes) as u64,
            backing_shard: None,
        }
    }

    fn decode_with_proof(
        &self,
        source: &dyn CheckpointSource,
        expert: usize,
        decode_byte_limit: usize,
    ) -> Result<(Vec<f32>, BoundedReadProof), StoreError> {
        let invalid =
            |detail: &str| StoreError::InvalidPreparation(format!("{}: {detail}", self.weight));
        let required = self.rows * self.columns * 4;
        if expert >= self.experts || required > decode_byte_limit {
            return Err(invalid(
                "expert index or output byte limit is outside the admitted projection",
            ));
        }
        let mut proof = empty_read_proof();
        let mut read = |key: &str, selection| -> Result<CheckpointLease, StoreError> {
            let lease = source.acquire_lease(TensorReadRequest {
                key: key.into(),
                selection,
                policy: ReadPolicy::RequireBounded,
            })?;
            accumulate_read_proof(key, &mut proof, lease.bounded_read_proof())?;
            Ok(lease)
        };
        let axis = || TensorSelection::Range {
            axis: 0,
            start: expert,
            end: expert + 1,
        };
        let weight = read(&self.weight, axis())?;

        let (rows, columns) = (self.rows, self.columns);
        let values = match &self.encoding {
            ExpertProjectionEncoding::NvFp4Amax {
                scale,
                amax,
                denominator,
            } => {
                let scale = read(scale, axis())?;
                let amax = read(amax, axis())?;
                let denominator = read(denominator, TensorSelection::Full)?;
                let scalar = |lease: &CheckpointLease| -> Result<f32, StoreError> {
                    Ok(f32::from_le_bytes(
                        encoded(lease)?
                            .try_into()
                            .map_err(|_| invalid("invalid F32 companion"))?,
                    ))
                };
                NvFp4MatrixFormat::new(rows, columns, 1)
                    .map_err(|e| invalid(&e.to_string()))?
                    .decode_amax_rows(
                        encoded(&weight)?,
                        encoded(&scale)?,
                        scalar(&amax)?,
                        scalar(&denominator)?,
                        0..rows,
                        decode_byte_limit,
                    )
                    .map_err(|e| invalid(&e.to_string()))?
            }
            ExpertProjectionEncoding::MxFp8 { scale } => {
                let scale = read(scale, axis())?;
                let weights = encoded(&weight)?;
                let scales = encoded(&scale)?;
                MxFp8MatrixFormat::new(rows, columns)
                    .and_then(|format| {
                        format.decode_rows(weights, scales, 0..rows, decode_byte_limit)
                    })
                    .map_err(|e| invalid(&e.to_string()))?
            }
            ExpertProjectionEncoding::Dense => {
                use eredu_gguf::{ConvertedTensor, DenseDtype};
                let dtype = weight.metadata().stored_dtype.clone();
                let converted;
                let data = if let CheckpointLease::Gguf(lease) = &weight {
                    let ConvertedTensor::Dense(tensor) =
                        lease.materialize_portable()?.into_converted()
                    else {
                        return Err(invalid("expected dense expert bytes from the source"));
                    };
                    let converted_dtype = match tensor.dtype {
                        DenseDtype::F32 => StoredDtype::F32,
                        DenseDtype::F16 => StoredDtype::F16,
                        DenseDtype::Bf16 => StoredDtype::BF16,
                        _ => return Err(invalid("expert payload must use a floating dtype")),
                    };
                    if converted_dtype != dtype {
                        return Err(invalid(
                            "expert payload dtype differs from the admitted dtype",
                        ));
                    }
                    converted = tensor.data;
                    converted.as_slice()
                } else {
                    encoded(&weight)?
                };
                match dtype {
                    StoredDtype::F32 if data.len() == required => data
                        .chunks_exact(4)
                        .map(|word| f32::from_le_bytes(word.try_into().expect("four bytes")))
                        .collect(),
                    StoredDtype::BF16 | StoredDtype::F16 if data.len() == required / 2 => data
                        .chunks_exact(2)
                        .map(|word| {
                            let word = word.try_into().expect("two bytes");
                            if dtype == StoredDtype::BF16 {
                                half::bf16::from_le_bytes(word).to_f32()
                            } else {
                                half::f16::from_le_bytes(word).to_f32()
                            }
                        })
                        .collect(),
                    _ => return Err(invalid("dense expert bytes do not match its geometry")),
                }
            }
            ExpertProjectionEncoding::Packed { .. } => {
                return Err(invalid(
                    "packed expert is consumed in its original encoding",
                ));
            }
        };
        Ok((values, proof))
    }
}

fn empty_read_proof() -> BoundedReadProof {
    BoundedReadProof {
        physically_bounded: true,
        offset_bytes: 0,
        length_bytes: 0,
        physical_reads: 0,
        physical_read_bytes: 0,
    }
}

fn accumulate_read_proof(
    key: &str,
    total: &mut BoundedReadProof,
    read: &BoundedReadProof,
) -> Result<(), StoreError> {
    if !read.physically_bounded {
        return Err(StoreError::BoundedSelectionUnavailable {
            key: key.into(),
            message: "expert source returned an unbounded lease".into(),
        });
    }
    let add = |left: u64, right: u64| {
        left.checked_add(right).ok_or_else(|| StoreError::Overflow {
            context: format!("expert read accounting for {key:?}"),
        })
    };
    total.length_bytes = add(total.length_bytes, read.length_bytes)?;
    total.physical_reads = add(total.physical_reads, read.physical_reads)?;
    total.physical_read_bytes = add(total.physical_read_bytes, read.physical_read_bytes)?;
    Ok(())
}

fn encoded(lease: &CheckpointLease) -> Result<&[u8], StoreError> {
    lease.encoded_bytes().ok_or_else(|| {
        StoreError::InvalidPreparation(
            "expert projection requires directly encoded companion bytes".into(),
        )
    })
}

/// Floating-point representation of a canonical cache member.
#[derive(Debug, Clone, Copy)]
pub enum ExpertProjectionDtype {
    /// Round once to BF16 after decoding in FP32.
    Bf16,
    /// Preserve the decoded FP32 values.
    F32,
}

/// Header-only declaration of decoded banks and every admitted raw input.
/// The same declaration serves cold queries and authorizes binding.
#[derive(Debug)]
pub struct ExpertSourceProjection {
    projections: BTreeMap<String, ExpertProjection>,
    inputs: BTreeMap<String, PreparedTensorSource>,
    dtype: ExpertProjectionDtype,
    backend: WeightStoreBackend,
    recipes: RecipeInferenceCache,
}

impl ExpertSourceProjection {
    /// Retains exact input geometry and provenance without acquiring payloads.
    pub fn new(
        catalog: &(impl ArtifactCatalog + ?Sized),
        projections: BTreeMap<String, ExpertProjection>,
        dtype: ExpertProjectionDtype,
    ) -> Result<Self, StoreError> {
        let mut inputs = BTreeMap::new();
        for (key, projection) in &projections {
            if key.trim().is_empty() {
                return Err(StoreError::InvalidPreparation(
                    "empty expert output key".into(),
                ));
            }
            projection.validate(catalog)?;
            for key in projection.input_keys() {
                if !inputs.contains_key(key) {
                    inputs.insert(
                        key.to_owned(),
                        PreparedTensorSource {
                            metadata: catalog.source_metadata(key)?,
                            provenance: catalog.source_provenance(key)?,
                        },
                    );
                }
            }
            if let ExpertProjectionEncoding::Packed { ggml_type, endian } = projection.encoding {
                if inputs[&projection.weight].provenance.source_encoding
                    != (SourceTensorEncoding::Gguf { ggml_type, endian })
                {
                    return Err(StoreError::PreparedCatalogMismatch {
                        key: projection.weight.clone(),
                    });
                }
            }
        }
        Ok(Self {
            projections,
            inputs,
            dtype,
            backend: catalog.source_backend()?,
            recipes: Default::default(),
        })
    }

    /// Binds only the declared raw inputs and rejects any change in metadata or provenance.
    pub fn bind(
        self: &Arc<Self>,
        source: SharedCheckpointSource,
    ) -> Result<SharedCheckpointSource, StoreError> {
        let source = Arc::new(crate::store::RestrictedCheckpointSource::including(
            source,
            "expert projection inputs",
            self.inputs.keys().cloned().collect(),
        )?);
        let source = Arc::new(PreparedCheckpointSource::new(source, self.inputs.clone())?);
        Ok(Arc::new(PreparedExpertSource {
            source,
            declaration: self.clone(),
        }))
    }

    fn projection(&self, key: &str) -> Result<&ExpertProjection, StoreError> {
        self.projections
            .get(key)
            .ok_or_else(|| StoreError::UnknownTensor { key: key.into() })
    }
}

impl RecipeCatalog for ExpertSourceProjection {
    fn tensor_metadata(&self, key: &str) -> Result<TensorMetadata, StoreError> {
        let projection = self.projection(key)?;
        if matches!(projection.encoding, ExpertProjectionEncoding::Packed { .. }) {
            let mut metadata = self.inputs[&projection.weight].metadata.clone();
            metadata.name = key.into();
            return Ok(metadata);
        }
        Ok(projection.output_metadata(key, self.dtype))
    }

    fn recipe_cache(&self) -> Option<&RecipeInferenceCache> {
        Some(&self.recipes)
    }
}

impl ArtifactCatalog for ExpertSourceProjection {
    fn source_keys(&self) -> Vec<String> {
        self.projections.keys().cloned().collect()
    }

    fn source_backend(&self) -> Result<WeightStoreBackend, StoreError> {
        Ok(self.backend)
    }

    fn source_provenance(&self, key: &str) -> Result<TensorSourceProvenance, StoreError> {
        let projection = self.projection(key)?;
        let source = &self.inputs[&projection.weight].provenance;
        if matches!(projection.encoding, ExpertProjectionEncoding::Packed { .. }) {
            let mut provenance = source.clone();
            provenance.catalog_key = key.into();
            return Ok(provenance);
        }
        Ok(TensorSourceProvenance {
            catalog_key: key.into(),
            physical_tensor: source.physical_tensor.clone(),
            output: key.into(),
            backing_shard: source.backing_shard.clone(),
            source_encoding: SourceTensorEncoding::RecipeOutput(
                projection.output_metadata(key, self.dtype).stored_dtype,
            ),
        })
    }
}

/// Bound decoder for a retained expert projection declaration.
struct PreparedExpertSource {
    source: SharedCheckpointSource,
    declaration: Arc<ExpertSourceProjection>,
}

impl CheckpointSource for PreparedExpertSource {
    fn recipe_cache(&self) -> Option<&RecipeInferenceCache> {
        self.declaration.recipe_cache()
    }

    fn source_keys(&self) -> Vec<String> {
        self.declaration.source_keys()
    }

    fn source_metadata(&self, key: &str) -> Result<TensorMetadata, StoreError> {
        self.declaration.source_metadata(key)
    }

    fn source_provenance(&self, key: &str) -> Result<TensorSourceProvenance, StoreError> {
        self.declaration.source_provenance(key)
    }

    fn retained_payload_bytes_upper_bound(&self) -> Option<u64> {
        self.source.retained_payload_bytes_upper_bound()
    }

    fn acquire_lease(&self, request: TensorReadRequest) -> Result<CheckpointLease, StoreError> {
        let projection = self.declaration.projection(&request.key)?;
        if matches!(projection.encoding, ExpertProjectionEncoding::Packed { .. }) {
            let lease = self.source.acquire_lease(TensorReadRequest {
                key: projection.weight.clone(),
                selection: request.selection,
                policy: request.policy,
            })?;
            let CheckpointLease::Gguf(lease) = lease else {
                return Err(StoreError::PreparedCatalogMismatch { key: request.key });
            };
            return Ok(CheckpointLease::Gguf(Box::new(
                lease.with_catalog_key(request.key),
            )));
        }
        let dtype = self.declaration.dtype;
        let metadata = projection.output_metadata(&request.key, dtype);
        let output_shape =
            validate_selection(&request.key, &metadata.logical_shape, &request.selection)?;
        let member_elements = projection.rows * projection.columns;
        let element_bytes = match dtype {
            ExpertProjectionDtype::Bf16 => 2,
            ExpertProjectionDtype::F32 => 4,
        };
        let output_elements = output_shape.iter().product::<usize>();
        let output_bytes =
            output_elements
                .checked_mul(element_bytes)
                .ok_or_else(|| StoreError::Overflow {
                    context: format!("expert output bytes for {:?}", request.key),
                })?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(output_bytes)
            .map_err(|error| StoreError::InvalidPreparation(format!("{}: {error}", request.key)))?;
        let mut proof = empty_read_proof();
        let append = |bytes: &mut Vec<u8>, values: &[f32]| match dtype {
            ExpertProjectionDtype::Bf16 => {
                bytes.extend(
                    values
                        .iter()
                        .flat_map(|&value| half::bf16::from_f32(value).to_le_bytes()),
                );
            }
            ExpertProjectionDtype::F32 => {
                bytes.extend(values.iter().flat_map(|value| value.to_le_bytes()))
            }
        };
        let selected_axis = |axis, extent| -> Box<dyn Iterator<Item = usize>> {
            match &request.selection {
                TensorSelection::Range {
                    axis: selected,
                    start,
                    end,
                } if *selected == axis => Box::new(*start..*end),
                TensorSelection::Indices {
                    axis: selected,
                    indices,
                } if *selected == axis => Box::new(indices.iter().copied()),
                _ => Box::new(0..extent),
            }
        };
        let contiguous = match &request.selection {
            TensorSelection::Contiguous {
                offset_elements, ..
            } => Some(*offset_elements..*offset_elements + output_elements),
            _ => None,
        };
        let experts = match &contiguous {
            Some(span) => {
                Box::new(span.start / member_elements..span.end.div_ceil(member_elements))
            }
            None => selected_axis(0, projection.experts),
        };
        for expert in experts {
            let (values, reads) =
                projection.decode_with_proof(self.source.as_ref(), expert, member_elements * 4)?;
            accumulate_read_proof(&request.key, &mut proof, &reads)?;
            let rows = match &contiguous {
                Some(span) => {
                    let base = expert * member_elements;
                    let start = span.start.saturating_sub(base) / projection.columns;
                    let end = (span.end - base)
                        .min(member_elements)
                        .div_ceil(projection.columns);
                    Box::new(start..end)
                }
                None => selected_axis(1, projection.rows),
            };
            for row in rows {
                let physical = if projection.alternate_gate_up {
                    let half = projection.rows / 2;
                    2 * (row % half) + row / half
                } else {
                    row
                };
                let start = physical * projection.columns;
                let values = &values[start..start + projection.columns];
                match (&contiguous, &request.selection) {
                    (Some(span), _) => {
                        let base = expert * member_elements + row * projection.columns;
                        let start = span.start.saturating_sub(base);
                        let end = (span.end - base).min(projection.columns);
                        append(&mut bytes, &values[start..end]);
                    }
                    (
                        _,
                        TensorSelection::Range {
                            axis: 2,
                            start,
                            end,
                        },
                    ) => {
                        append(&mut bytes, &values[*start..*end]);
                    }
                    (_, TensorSelection::Indices { axis: 2, indices }) => {
                        for &index in indices {
                            append(&mut bytes, &values[index..index + 1]);
                        }
                    }
                    _ => append(&mut bytes, values),
                }
            }
        }
        Ok(CheckpointLease::Memory(
            MemoryLease::from_derived_selection(
                metadata,
                request.selection,
                output_shape,
                bytes,
                proof,
            )?,
        ))
    }

    fn source_diagnostics(&self) -> Result<WeightStoreDiagnostics, StoreError> {
        self.source.source_diagnostics()
    }
}
