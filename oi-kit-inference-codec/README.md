# oi-kit-inference-codec

`oi-kit-inference-codec` contains backend-neutral neural-audio architectures used with
oi-kit-inference's realtime speech models. Mimi checkpoint preparation validates the
released SafeTensors catalog and produces exact neutral parameter recipes.
`construct` materializes and atomically binds those recipes through any
general `ParameterBackend`, returning the ordinary `Mimi<B::Tensor>` type.

## Mimi

The `mimi` module implements the Mimi encoder, residual vector quantizer, and
decoder used by Moshi-family speech models. It supports:

- exact backend-neutral checkpoint admission and tensor-layout recipes;
- selecting an active subset of a checkpoint's codebooks;
- PCM-to-token and token-to-PCM conversion;
- latent-to-token and token-to-latent conversion; and
- stateful one-frame decoding for realtime playback.

```rust,no_run
use oi_kit_inference_codec::mimi::Mimi;
use oi_kit_inference_nn::Tensor;

fn round_trip<T: Tensor>(
    mimi: &mut Mimi<T>,
    pcm: &T,
    context: &T::Context,
) -> Result<T, oi_kit_inference_codec::Error> {
    let tokens = mimi.encode(pcm, context)?;
    mimi.decode(&tokens, context)
}
```

Tensor shapes follow `[batch, channels, samples_or_frames]`. Audio capture,
playback, resampling, and device selection remain application concerns.

## Evaluation tools

Codec numerical acceptance uses the complete released codec and an independent
reference over the same encoded weights, code IDs and streaming PCM. See the
[LiquidCodec validation record](../doc/liquid-codec-validation.md) for covered workloads and reference revisions. Component equations and captured tensor fixtures are temporary diagnostics
outside the tracked tree.

Executable Mimi benchmarks and PersonaPlex evaluation entry points select a
backend's general parameter mechanisms and use this crate's neutral
constructor. This crate has no concrete-backend feature or accelerator
dependency. See the [PersonaPlex quantization evaluation
guide](https://github.com/aaif-goose/oi-kit-inference/blob/main/oi-kit-inference-evaluation/doc/personaplex-quantization.md).

## License

Licensed under either Apache-2.0 or MIT.
