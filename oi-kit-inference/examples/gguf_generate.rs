mod device_selection;

use std::path::PathBuf;

use oi_kit_inference::{api::LoadedModel, runtime::chat::ChatTemplateRequest};
use oi_kit_inference_backend_mlx::MlxBackendFactory;
use oi_kit_inference_core::TokenOutput as _;
use oi_kit_inference_core::{ExecutionPlan, GenerationConfigOverrides, TextGenerationConfig};

fn generate<
    B: oi_kit_inference_core::TextGenerationBackend,
    S: oi_kit_inference_core::TextExecutionSession<B>
        + oi_kit_inference_core::AutomaticPromptCacheSession<B>,
>(
    model: &mut LoadedModel<B, S>,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
) -> anyhow::Result<(usize, Vec<u32>)> {
    let prompt_ids = model.encode(prompt, false)?;
    let prompt_len = prompt_ids.len();
    let eos_token_ids = model.eos_token_ids().to_vec();
    let sampling = model.resolve_generation_config(GenerationConfigOverrides {
        temperature: Some(temperature),
        max_new_tokens: Some(max_tokens),
        ..Default::default()
    })?;
    let mut output_ids = Vec::new();
    let generator = model.generate_tokens(prompt_ids, TextGenerationConfig::new(sampling))?;
    for token in generator {
        let token_id = token?.token_id()?;
        output_ids.push(token_id);
        if eos_token_ids.contains(&token_id) {
            break;
        }
    }
    Ok((prompt_len, output_ids))
}

fn main() -> anyhow::Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let gguf_file = args.first().map(PathBuf::from).ok_or_else(|| {
        anyhow::anyhow!(
            "usage: cargo run -p oi-kit-inference --example gguf_generate -- <model.gguf> [prompt] [max-tokens] [temperature]"
        )
    })?;
    let prompt = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("Briefly explain what MLX is.");
    let max_tokens = args
        .get(2)
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(16);
    let temperature = args
        .get(3)
        .map(|value| value.parse::<f32>())
        .transpose()?
        .unwrap_or(0.0);

    let plan = ExecutionPlan::fully_resident(device_selection::default_device(
        &MlxBackendFactory::default(),
    )?);
    let planned =
        LoadedModel::load_execution_plan(&MlxBackendFactory::default(), &gguf_file, &plan, None)?;
    let (mut model, _) = planned.into_parts();

    println!("model family: {}", model.model_family().canonical_name());
    println!("effective model type: {}", model.effective_model_type());
    println!("chat template: {}", model.has_chat_template());

    let rendered = if model.has_chat_template() {
        model
            .prepare_chat(ChatTemplateRequest {
                messages: vec![serde_json::json!({
                    "role": "user",
                    "content": prompt,
                })],
                add_generation_prompt: true,
                ..ChatTemplateRequest::default()
            })?
            .rendered_prompt()
            .to_owned()
    } else {
        prompt.to_owned()
    };
    let (prompt_len, output_ids) = generate(&mut model, &rendered, max_tokens, temperature)?;

    println!("prompt tokens: {prompt_len}");
    println!("output ids: {output_ids:?}");
    println!("output: {}", model.decode(&output_ids, false)?);
    Ok(())
}
