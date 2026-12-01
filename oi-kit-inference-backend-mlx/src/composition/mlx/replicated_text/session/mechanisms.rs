//! Native output measurement and completion for replicated text.

use super::*;

impl oi_kit_inference_core::checkpoint_mechanisms::NativeTextWeights for MlxTextValues {
    type Parameters = MlxNeuralBackend;

    fn text_output_row(
        output: MlxTensor,
        sequence_index: i32,
        context: &Stream,
    ) -> Result<MlxTensor, Error> {
        output
            .as_array()
            .try_index_device((.., sequence_index, ..), context)
            .map(MlxTensor::from_array)
            .map_err(Into::into)
    }

    fn text_parameter_memory(
        queue: &Stream,
    ) -> Result<Option<oi_kit_inference_core::capability::ParameterMemoryFacts>, Error> {
        crate::composition::mlx::capability::placement_memory(queue)
            .map(Some)
            .map_err(Into::into)
    }

    fn complete_text_output(
        output: &MlxTensor,
        state_roots: &[&MlxTensor],
        _context: &Stream,
    ) -> Result<(), Error> {
        let token_validations = active_token_validation_arrays();
        async_eval_with_event(
            std::iter::once(output.as_array())
                .chain(state_roots.iter().map(|root| root.as_array()))
                .chain(token_validations.iter()),
        )?
        .synchronize()?;
        validate_active_token_validations().map_err(Into::into)
    }
}
