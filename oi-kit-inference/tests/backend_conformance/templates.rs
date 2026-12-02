use super::*;
use oi_kit_inference::api::{
    PreparedTextModel, TextInspectionOptions, TextModelError, TextModelOptions,
};
use oi_kit_inference_core::{
    InspectionIssueCode, InspectionReadiness, InspectionSeverity, ModelInspectionReport,
};
use oi_kit_inference_text::tokenizer::ChatTemplateIdentity;

fn inspect_prepared_text(
    path: &Path,
    options: &TextModelOptions,
    probe: TextInspectionOptions,
) -> Result<ModelInspectionReport, oi_kit_inference::api::LoadedModelLoadError> {
    let artifact =
        oi_kit_inference::api::inspect_artifact(&oi_kit_inference::api::ArtifactSource::new(path))?;
    Ok(PreparedTextModel::from_artifact(artifact, options.clone())?.inspect(probe))
}

fn request() -> ChatTemplateRequest {
    ChatTemplateRequest {
        messages: vec![serde_json::json!({"role": "user", "content": "hello"})],
        add_generation_prompt: true,
        extra_template_kwargs: serde_json::Map::from_iter([(
            "application_label".into(),
            serde_json::json!("goose"),
        )]),
        ..Default::default()
    }
}

fn text_options() -> TextModelOptions {
    TextModelOptions {
        chat_template: Some(ModelChatTemplate::Named(BTreeMap::from([(
            "default".into(),
            concat!(
                "{{ bos_token }}{{ application_label }}:{{ messages[0].content }}",
                "{% if add_generation_prompt %}|assistant{% endif %}",
            )
            .into(),
        )]))),
    }
}

#[test]
fn standard_loaders_apply_template_override_and_preserve_checkpoint_metadata() {
    let artifact = TestDirectory::new();
    write_loadable_text_artifact(artifact.path());
    // A malformed template field must not block an explicit replacement.
    std::fs::write(
        artifact.path().join("tokenizer_config.json"),
        r#"{"chat_template":42,"bos_token":"<bos>"}"#,
    )
    .unwrap();
    std::fs::write(
        artifact.path().join("generation_config.json"),
        r#"{"do_sample":true,"temperature":0.25}"#,
    )
    .unwrap();
    let plan = ExecutionPlan::fully_resident(DevicePlan::new("mock", "gpu:0").unwrap());
    assert!(LoadedModel::load_execution_plan(&MockBackend, artifact.path(), &plan, None).is_err());
    let automatic = AutomaticPlanRequest::new(artifact.path(), plan.device().clone());
    let inspection =
        oi_kit_inference_architectures::configuration::inspect_artifact(artifact.path()).unwrap();
    let (automatically_loaded, report) = LoadedModel::plan_and_load_with_text_options(
        &MockBackend,
        &AutomaticPlanner::default(),
        &automatic,
        text_options(),
    )
    .unwrap();
    assert_eq!(
        automatically_loaded.drafting_plan(),
        Some(report.plan.drafting())
    );
    let models = [
        LoadedModel::load_execution_plan_with_text_options(
            &MockBackend,
            artifact.path(),
            &plan,
            None,
            text_options(),
        )
        .unwrap()
        .into_parts()
        .0,
        automatically_loaded.into_parts().0,
        PreparedTextModel::from_artifact(inspection, text_options())
            .unwrap()
            .select_execution_plan(&MockBackend, &plan, None)
            .unwrap()
            .load()
            .unwrap()
            .into_parts()
            .0,
        LoadedModel::load_with_text_options::<super::FixtureLoadSelection>(
            MockBackend,
            artifact.path(),
            Default::default(),
            text_options(),
        )
        .unwrap(),
    ];
    for mut model in models {
        assert_eq!(model.model_family(), ModelKind::Llama);
        assert_eq!(model.effective_model_type(), "mistral");
        assert_eq!(model.eos_token_ids(), &[0]);
        assert_eq!(model.encode("hello", false).unwrap(), vec![1]);
        assert_eq!(
            model
                .resolve_generation_config(Default::default())
                .unwrap()
                .temperature,
            0.25,
        );
        assert_eq!(
            model.chat_template_kwargs().unwrap(),
            vec!["application_label"]
        );
        let prepared = model.prepare_chat(request()).unwrap();
        assert_eq!(
            prepared.template_identity(),
            &ChatTemplateIdentity::Named("default".into())
        );
        assert_eq!(prepared.rendered_prompt(), "<bos>goose:hello|assistant");
        assert_eq!(prepared.generation_prompt(), "|assistant");
    }
    let options = TextModelOptions {
        chat_template: Some(
            concat!(
                "{% if bos_token != '<bos>' or application_label != 'goose' %}",
                "{{ raise_exception('template variables were not preserved') }}{% endif %}",
                "{{ messages[0].content }}",
            )
            .into(),
        ),
    };
    let report = inspect_prepared_text(
        artifact.path(),
        &options,
        TextInspectionOptions {
            chat_request: Some(request()),
        },
    )
    .unwrap();
    assert_eq!(report.chat_template, InspectionReadiness::Ready);
    assert!(
        report.issues.iter().all(|issue| {
            issue.code != InspectionIssueCode::MissingChatTemplate
                && issue.severity != InspectionSeverity::Error
        }),
        "{:?}",
        report.issues
    );
    let mut loaded = LoadedModel::load_with_text_options::<super::FixtureLoadSelection>(
        MockBackend,
        artifact.path(),
        Default::default(),
        options,
    )
    .unwrap();
    assert_eq!(
        loaded.prepare_chat(request()).unwrap().rendered_prompt(),
        "hello"
    );
}

#[test]
fn missing_template_requires_explicit_choice_and_keeps_raw_generation_available() {
    let artifact = TestDirectory::new();
    write_loadable_text_artifact(artifact.path());
    let plan = ExecutionPlan::fully_resident(DevicePlan::new("mock", "gpu:0").unwrap());
    let automatic = AutomaticPlanRequest::new(artifact.path(), plan.device().clone());
    let mut models = [
        LoadedModel::load_execution_plan(&MockBackend, artifact.path(), &plan, None)
            .unwrap()
            .into_parts()
            .0,
        LoadedModel::plan_and_load(&MockBackend, &AutomaticPlanner::default(), &automatic)
            .unwrap()
            .0
            .into_parts()
            .0,
    ];
    for model in &mut models {
        assert!(!model.has_chat_template());
        assert!(matches!(
            model.prepare_chat(request()),
            Err(TextModelError::MissingChatTemplate)
        ));
        assert_eq!(model.selected_chat_template_identity(None).unwrap(), None);
        assert!(model.chat_template_kwargs().unwrap().is_empty());
        assert!(!client_code(model).is_empty());
        model.set_chat_template(Some("{{ messages[0].content }}".into()));
        assert_eq!(
            model.prepare_chat(request()).unwrap().rendered_prompt(),
            "hello"
        );
    }
}

#[test]
fn replacement_updates_named_selection_kwargs_and_protocol_preparation() {
    let mut model = unicode_model(None);
    let original = model.prepare_chat(request()).unwrap();
    assert!(original.format_profile_identity().is_some());
    let fingerprint = *model.tokenizer_fingerprint();
    model.set_chat_template(Some(ModelChatTemplate::Named(BTreeMap::from([
        (
            "default".into(),
            "{{ application_label }}:{{ messages[0].content }}".into(),
        ),
        ("tool_use".into(), QWEN_TEMPLATE.into()),
    ]))));
    assert_eq!(
        model.selected_chat_template_identity(None).unwrap(),
        Some(ChatTemplateIdentity::Named("default".into()))
    );
    assert_eq!(
        model
            .selected_chat_template_identity(Some(&[serde_json::json!({})]))
            .unwrap(),
        Some(ChatTemplateIdentity::Named("tool_use".into())),
    );
    assert_eq!(
        model.chat_template_kwargs().unwrap(),
        vec!["application_label"]
    );
    let replaced = model.prepare_chat(request()).unwrap();
    assert_eq!(replaced.rendered_prompt(), "goose:hello");
    assert_eq!(
        replaced.template_identity(),
        &ChatTemplateIdentity::Named("default".into())
    );
    assert_eq!(replaced.format_profile_identity(), None);

    model.set_chat_template(Some(ModelChatTemplate::Named(BTreeMap::from([(
        "default".into(),
        "second".into(),
    )]))));
    assert_eq!(
        model.prepare_chat(request()).unwrap().rendered_prompt(),
        "second"
    );

    // Application builtin templates use the same recognition and validation.
    model.set_chat_template(Some(QWEN_TEMPLATE.into()));
    assert_eq!(model.prepare_chat(request()).unwrap(), original);
    assert_eq!(model.tokenizer_fingerprint(), &fingerprint);
    model.set_chat_template(Some("{% invalid %}".into()));
    assert!(matches!(
        model.prepare_chat(request()),
        Err(TextModelError::Template(_))
    ));
    model.set_chat_template(None);
    assert!(!model.has_chat_template());
    assert!(matches!(
        model.prepare_chat(request()),
        Err(TextModelError::MissingChatTemplate)
    ));
    assert!(original.format_profile_identity().is_some());
}

fn write_gguf(root: &Path, template: Option<oi_kit_inference_gguf::MetadataValue>) -> PathBuf {
    use oi_kit_inference_gguf::{GgmlType, MetadataValue as V, TensorInput, Writer};
    let mut metadata = BTreeMap::from([
        ("general.architecture".into(), V::String("llama".into())),
        ("general.sampling.temp".into(), V::Float32(0.75)),
        ("general.sampling.top_k".into(), V::Int32(12)),
        ("llama.embedding_length".into(), V::Uint32(2)),
        ("llama.attention.head_count".into(), V::Uint32(1)),
        ("llama.block_count".into(), V::Uint32(1)),
        ("llama.feed_forward_length".into(), V::Uint32(2)),
        (
            "llama.attention.layer_norm_rms_epsilon".into(),
            V::Float32(1e-5),
        ),
        ("llama.vocab_size".into(), V::Uint32(2)),
        ("llama.context_length".into(), V::Uint32(32)),
    ]);
    if let Some(template) = template {
        metadata.insert("tokenizer.chat_template".into(), template);
    }
    let tensors = [
        ("token_embd.weight", vec![2, 2]),
        ("output_norm.weight", vec![2]),
        ("blk.0.attn_norm.weight", vec![2]),
        ("blk.0.ffn_norm.weight", vec![2]),
        ("blk.0.attn_q.weight", vec![2, 2]),
        ("blk.0.attn_k.weight", vec![2, 2]),
        ("blk.0.attn_v.weight", vec![2, 2]),
        ("blk.0.attn_output.weight", vec![2, 2]),
        ("blk.0.ffn_gate.weight", vec![2, 2]),
        ("blk.0.ffn_up.weight", vec![2, 2]),
        ("blk.0.ffn_down.weight", vec![2, 2]),
    ];
    let inputs = tensors
        .iter()
        .map(|(name, dimensions)| TensorInput {
            name,
            dimensions,
            ggml_type: GgmlType::F32,
            data: &([0; 16])[..dimensions.iter().product::<u64>() as usize * 4],
        })
        .collect::<Vec<_>>();
    let path = root.join("model.gguf");
    Writer::default()
        .write(std::fs::File::create(&path).unwrap(), &metadata, &inputs)
        .unwrap();
    path
}

#[test]
fn gguf_generation_defaults_respect_sidecars_and_request_overrides() {
    let artifact = TestDirectory::new();
    write_loadable_text_artifact(artifact.path());
    let path = write_gguf(artifact.path(), None);
    let load = || {
        LoadedModel::load_with_text_options::<super::FixtureLoadSelection>(
            MockBackend,
            &path,
            Default::default(),
            text_options(),
        )
        .unwrap()
    };

    let model = load();
    let defaults = model.resolve_generation_config(Default::default()).unwrap();
    assert!(defaults.do_sample);
    assert_eq!((defaults.temperature, defaults.top_k), (0.75, 12));
    let greedy = model
        .resolve_generation_config(GenerationConfigOverrides {
            temperature: Some(0.0),
            ..Default::default()
        })
        .unwrap();
    assert!(!greedy.do_sample);
    assert_eq!((greedy.temperature, greedy.top_k), (0.0, 12));

    std::fs::write(
        artifact.path().join("generation_config.json"),
        r#"{"top_k":5}"#,
    )
    .unwrap();
    let defaults = load()
        .resolve_generation_config(Default::default())
        .unwrap();
    assert!(!defaults.do_sample);
    assert_eq!(defaults.top_k, 5);
}

#[test]
fn gguf_template_precedence_is_override_then_embedded_then_sidecar() {
    use oi_kit_inference_gguf::MetadataValue;
    let artifact = TestDirectory::new();
    write_loadable_text_artifact(artifact.path());
    std::fs::write(artifact.path().join("chat_template.jinja"), "sidecar").unwrap();
    let plan = ExecutionPlan::fully_resident(DevicePlan::new("mock", "gpu:0").unwrap());
    for (embedded, expected) in [
        (
            Some(MetadataValue::String("embedded".into())),
            Some("embedded"),
        ),
        (None, Some("sidecar")),
        (Some(MetadataValue::Uint32(42)), None),
    ] {
        let path = write_gguf(artifact.path(), embedded);
        let loaded = LoadedModel::load_execution_plan(&MockBackend, &path, &plan, None);
        if let Some(expected) = expected {
            assert_eq!(
                loaded
                    .unwrap()
                    .model_mut()
                    .prepare_chat(request())
                    .unwrap()
                    .rendered_prompt(),
                expected
            );
        } else {
            assert!(matches!(
                loaded,
                Err(oi_kit_inference::api::PlannedModelLoadError::Loading(
                    oi_kit_inference::api::LoadedModelLoadError::Metadata(
                        oi_kit_inference::api::TextMetadataError::GgufTokenizer(_)
                    )
                ))
            ));
        }
        let mut overridden = LoadedModel::load_execution_plan_with_text_options(
            &MockBackend,
            &path,
            &plan,
            None,
            TextModelOptions {
                chat_template: Some("override".into()),
            },
        )
        .unwrap();
        assert_eq!(
            overridden
                .model_mut()
                .prepare_chat(request())
                .unwrap()
                .rendered_prompt(),
            "override"
        );
    }
    let path = write_gguf(
        artifact.path(),
        Some(MetadataValue::String("embedded".into())),
    );
    std::fs::write(
        artifact.path().join("tokenizer_config.json"),
        r#"{"chat_template":42}"#,
    )
    .unwrap();
    let mut loaded = LoadedModel::load_execution_plan(&MockBackend, &path, &plan, None).unwrap();
    assert_eq!(
        loaded
            .model_mut()
            .prepare_chat(request())
            .unwrap()
            .rendered_prompt(),
        "embedded"
    );
}

#[test]
fn text_inspection_uses_template_overrides_for_both_artifact_formats() {
    use oi_kit_inference_gguf::MetadataValue;

    for format in [ArtifactFormat::SafeTensors, ArtifactFormat::Gguf] {
        for checkpoint_template in [
            None,
            Some(serde_json::json!("ordinary chat")),
            Some(serde_json::json!(42)),
        ] {
            let artifact = TestDirectory::new();
            write_loadable_text_artifact(artifact.path());
            let tokenizer_path = artifact.path().join("tokenizer.json");
            let mut tokenizer = Tokenizer::from_file(&tokenizer_path).unwrap();
            tokenizer.with_pre_tokenizer(Some(Whitespace));
            tokenizer.with_decoder(Some(ByteLevel::default()));
            tokenizer
                .add_special_tokens([AddedToken::from("<|im_end|>", true).normalized(false)])
                .unwrap();
            tokenizer.save(&tokenizer_path, false).unwrap();
            std::fs::write(
                artifact.path().join("generation_config.json"),
                serde_json::json!({"eos_token_id": tokenizer.token_to_id("<|im_end|>").unwrap()})
                    .to_string(),
            )
            .unwrap();
            let path = if format == ArtifactFormat::SafeTensors {
                std::fs::write(
                    artifact.path().join("tokenizer_config.json"),
                    serde_json::json!({"chat_template": checkpoint_template}).to_string(),
                )
                .unwrap();
                artifact.path().to_path_buf()
            } else {
                // Both embedded and sidecar templates must be superseded.
                if checkpoint_template.is_some() {
                    std::fs::write(
                        artifact.path().join("chat_template.jinja"),
                        "ordinary sidecar chat",
                    )
                    .unwrap();
                }
                write_gguf(
                    artifact.path(),
                    checkpoint_template.as_ref().map(|value| {
                        value.as_str().map_or(MetadataValue::Uint32(42), |text| {
                            MetadataValue::String(text.into())
                        })
                    }),
                )
            };
            let baseline = inspect_prepared_text(
                &path,
                &TextModelOptions::default(),
                TextInspectionOptions::default(),
            );
            if checkpoint_template
                .as_ref()
                .is_some_and(|value| !value.is_string())
            {
                assert!(
                    baseline.is_err(),
                    "invalid selected template metadata must fail preparation"
                );
            } else {
                let baseline = baseline.unwrap();
                assert_eq!(
                    baseline.chat_template,
                    if checkpoint_template.is_none() {
                        InspectionReadiness::Missing
                    } else {
                        InspectionReadiness::Ready
                    }
                );
                assert_ne!(baseline.semantic_streaming, InspectionReadiness::Ready);
                assert_ne!(baseline.native_tools, InspectionReadiness::Ready);
            }

            for template in [
                QWEN_TEMPLATE.into(),
                ModelChatTemplate::Named(BTreeMap::from([
                    ("default".into(), QWEN_TEMPLATE.into()),
                    ("tool_use".into(), QWEN_TEMPLATE.into()),
                ])),
            ] {
                let options = TextModelOptions {
                    chat_template: Some(template),
                };
                for chat_request in [None, Some(request())] {
                    let report = inspect_prepared_text(
                        &path,
                        &options,
                        TextInspectionOptions { chat_request },
                    )
                    .unwrap();
                    assert_eq!(report.tokenizer, InspectionReadiness::Ready);
                    assert_eq!(report.chat_template, InspectionReadiness::Ready);
                    assert_eq!(
                        report.semantic_streaming,
                        InspectionReadiness::Ready,
                        "{:?}",
                        report.issues
                    );
                    assert_eq!(
                        report.native_tools,
                        InspectionReadiness::Ready,
                        "{:?}",
                        report.issues
                    );
                    assert!(
                        report.issues.iter().all(|issue| {
                            issue.code == InspectionIssueCode::RequestSpecificValidation
                        }),
                        "{:?}",
                        report.issues
                    );
                }
                let mut loaded =
                    LoadedModel::load_with_text_options::<super::FixtureLoadSelection>(
                        MockBackend,
                        &path,
                        Default::default(),
                        options,
                    )
                    .unwrap();
                let prepared = loaded.prepare_chat(request()).unwrap();
                assert!(matches!(
                    prepared.semantic_support(),
                    oi_kit_inference::runtime::chat::SemanticSupport::Supported
                ));
                assert!(prepared.native_tool_support().is_supported());
            }
        }
    }
}

#[test]
fn text_inspection_validates_the_override_instead_of_falling_back() {
    let artifact = TestDirectory::new();
    write_loadable_text_artifact(artifact.path());
    std::fs::write(artifact.path().join("chat_template.jinja"), "valid chat").unwrap();
    let gguf = write_gguf(
        artifact.path(),
        Some(oi_kit_inference_gguf::MetadataValue::String(
            "valid chat".into(),
        )),
    );
    for (path, _format) in [
        (artifact.path(), ArtifactFormat::SafeTensors),
        (gguf.as_path(), ArtifactFormat::Gguf),
    ] {
        for template in [
            ModelChatTemplate::Single("{% invalid %}".into()),
            ModelChatTemplate::Named(BTreeMap::from([("tool_use".into(), QWEN_TEMPLATE.into())])),
        ] {
            let options = TextModelOptions {
                chat_template: Some(template),
            };
            let report = inspect_prepared_text(
                path,
                &options,
                TextInspectionOptions {
                    chat_request: Some(request()),
                },
            )
            .unwrap();
            assert_eq!(report.semantic_streaming, InspectionReadiness::Unsupported);
            assert_eq!(report.native_tools, InspectionReadiness::Unsupported);
            assert!(report.issues.iter().any(|issue| {
                issue.code == InspectionIssueCode::UnsupportedSemanticProtocol
                    && issue.severity == InspectionSeverity::Error
            }));
            let mut loaded = LoadedModel::load_with_text_options::<super::FixtureLoadSelection>(
                MockBackend,
                path,
                Default::default(),
                options,
            )
            .unwrap();
            assert!(matches!(
                loaded.prepare_chat(request()),
                Err(TextModelError::Template(_))
            ));
        }
    }
}

#[test]
fn retained_text_selection_loads_the_inspected_policy_without_rediscovery() {
    let artifact = TestDirectory::new();
    let assistant = TestDirectory::new();
    write_loadable_text_artifact(artifact.path());
    write_loadable_assistant_artifact(assistant.path());
    std::fs::write(
        artifact.path().join("tokenizer_config.json"),
        r#"{"bos_token":"<bos>"}"#,
    )
    .unwrap();
    std::fs::write(
        artifact.path().join("generation_config.json"),
        r#"{"do_sample":true,"temperature":0.25}"#,
    )
    .unwrap();
    let plan = ExecutionPlan::fully_resident(DevicePlan::new("mock", "gpu:0").unwrap())
        .with_drafting(DraftingPlan::External {
            residency: oi_kit_inference_core::ResidencyPlan::FullyResident,
            model: assistant.path().display().to_string(),
            placement: DraftPlacementPlan::Target,
            max_draft_tokens: 4,
            lookahead: false,
            adaptive_lookahead: false,
        });
    let admitted = oi_kit_inference::api::inspect_artifact(
        &oi_kit_inference::api::ArtifactSource::new(artifact.path()),
    )
    .unwrap();
    let prepared = PreparedTextModel::from_artifact(admitted, text_options()).unwrap();
    // No subsequent stage may reconstruct configuration or text sidecars.
    for name in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
    ] {
        std::fs::remove_file(artifact.path().join(name)).unwrap();
    }
    FACTORY_PHASES.with_borrow_mut(Vec::clear);
    let mut selected = prepared
        .select_execution_plan(&MockBackend, &plan, None)
        .unwrap();
    let report = selected.inspect(TextInspectionOptions {
        chat_request: Some(request()),
    });
    assert!(report.is_loadable());
    assert_eq!(report.text_generation, InspectionReadiness::Ready);
    assert_eq!(selected.execution_plan(), &plan);
    FACTORY_PHASES.with_borrow(|phases| assert_eq!(phases, &["select target", "select draft"]));
    // Assistant discovery and vocabulary proof also finish before realization.
    std::fs::remove_dir_all(assistant.path()).unwrap();
    let mut loaded = selected.load().unwrap();
    FACTORY_PHASES.with_borrow(|phases| {
        assert_eq!(
            phases,
            &[
                "select target",
                "select draft",
                "realize target",
                "realize draft"
            ]
        )
    });
    assert!(loaded.drafting().is_external());
    assert_eq!(
        loaded
            .model_mut()
            .prepare_chat(request())
            .unwrap()
            .rendered_prompt(),
        "<bos>goose:hello|assistant"
    );
    assert_eq!(
        loaded
            .model_mut()
            .resolve_generation_config(Default::default())
            .unwrap()
            .temperature,
        0.25
    );
}
