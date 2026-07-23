import marimo

__generated_with = "0.23.4"
app = marimo.App(width="medium")

with app.setup:
    import importlib
    from collections import defaultdict
    from io import BytesIO
    from math import ceil
    from pathlib import Path

    import marimo as mo
    import torch
    import yaml
    from PIL import Image

    from cabrnet.archs.generic.model import CaBRNet
    from cabrnet.core.evaluation.local_perturbation_analysis import (
        analyze as perturbation_analyze,
    )
    from cabrnet.core.evaluation.relevance_analysis import (
        analyze as pointing_game_analyze,
    )
    from cabrnet.core.utils.data import (
        DatasetManager,
        get_declared_class_indices,
        get_samples_metadata,
        is_multilabel_dataset,
    )
    from cabrnet.core.utils.parser import load_config
    from cabrnet.core.utils.save import load_projection_info
    from cabrnet.core.visualization.depictor import ProtoDepictor, check_attribution_type, check_view_type
    from cabrnet.core.visualization.explainer import PrototypeAnalysisGraph
    from cabrnet.core.visualization.radar_plot import radar_plot
    from cabrnet.core.visualization.view import SUPPORTED_VIEWING_FUNCTIONS


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Cabrnet's model analyser

    This script enables you to select a trained model and visualize explanations in a wide range of situations.
    """)
    return


@app.cell(hide_code=True)
def _():
    checkpoint_browser = mo.ui.file_browser(
        selection_mode="directory",
        multiple=False,
    )
    checkpoint_browser
    return (checkpoint_browser,)


@app.cell(hide_code=True)
def _(checkpoint_browser):
    mo.stop(
        len(checkpoint_browser.value) == 0,
        mo.callout("Select a path containing a trained model to continue", "warn"),
    )
    checkpoint_path = checkpoint_browser.value[0].path
    state_dict_path = checkpoint_path / CaBRNet.DEFAULT_MODEL_STATE
    mo.stop(
        not state_dict_path.exists(),
        mo.callout("Selected path does not contain checkpoint", "danger"),
    )
    dataset_config_path = checkpoint_path / DatasetManager.DEFAULT_DATASET_CONFIG
    dataloaders = DatasetManager.get_dataloaders(dataset_config_path)
    datasets, _ = DatasetManager.get_datasets_and_indices(dataset_config_path)
    test_set_names = DatasetManager.test_set_names(dataloaders)
    mo.stop(not test_set_names, mo.callout("The checkpoint does not define a test dataset.", "danger"))
    return (
        checkpoint_path,
        dataloaders,
        dataset_config_path,
        datasets,
        state_dict_path,
        test_set_names,
    )


@app.cell(hide_code=True)
def _(test_set_names):
    test_set_selector = mo.ui.radio(test_set_names, value=test_set_names[0], label="Dataset subset")
    test_set_selector
    return (test_set_selector,)


@app.cell(hide_code=True)
def _(datasets, test_set_selector):
    selected_test_set = test_set_selector.value
    test_dataset = datasets[selected_test_set]["dataset"]
    test_dataset_raw = datasets[selected_test_set]["raw_dataset"]
    classes = test_dataset.classes
    multilabel = is_multilabel_dataset(test_dataset_raw)
    return (
        classes,
        multilabel,
        selected_test_set,
        test_dataset,
        test_dataset_raw,
    )


@app.cell(hide_code=True)
def _():
    device_selector = mo.ui.radio(
        ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []),
        value="cuda:0" if torch.cuda.is_available() else "cpu",
        inline=True,
    )
    device_selector
    return (device_selector,)


@app.cell
def _(checkpoint_path, device_selector, state_dict_path):
    model = CaBRNet.build_from_config(
        checkpoint_path / CaBRNet.DEFAULT_MODEL_CONFIG,
        state_dict_path=state_dict_path,
    ).to(device_selector.value)
    return (model,)


@app.cell(hide_code=True)
def _(model, test_dataset):
    # Large models are extracted only for the selected dataset's declared class
    # vocabulary. Evaluation and explanation use the same vocabulary directly.
    class_indices = get_declared_class_indices(test_dataset) if model.num_prototypes > 3000 else None
    return (class_indices,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Evaluation
    """)
    return


@app.cell
def _():
    run_button = mo.ui.run_button(label="Evaluate model")
    run_button
    return (run_button,)


@app.cell(hide_code=True)
def _(dataloaders, device_selector, model, run_button, selected_test_set):
    mo.stop(
        not run_button.value,
        mo.callout("Click on previous button to evaluate model", "info"),
    )
    stats_eval = model.evaluate(
        dataloaders=dataloaders,
        dataset_name=selected_test_set,
        device=device_selector.value,
        verbose=True,
        collect_predictions=True,
    )
    return (stats_eval,)


@app.cell(hide_code=True)
def _(stats_eval):
    {key: round(value, 3) for key, value in stats_eval.items()}
    stats_eval = {f"test_set/{key}": value for key, value in evaluation.stats.items()}
    outputs, labels = evaluation.logits, evaluation.labels
    return labels, outputs, stats_eval


@app.cell(hide_code=True)
def _(labels, outputs, stats_eval):
    preds = outputs.argmax(1)
    confusion = confusion_matrix(labels.cpu(), preds.cpu())
    mo.ui.tabs(
        {
            "Evaluation statistics": {k: round(v, 3) for k, v in stats_eval.items()},
            "Confusion matrix": mo.mpl.interactive(plt.imshow(confusion, cmap="Reds").axes),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Analysis
    """)
    return


@app.cell(hide_code=True)
def _(checkpoint_path):
    output_directory_picker = mo.ui.file_browser(
        initial_path=checkpoint_path,
        multiple=False,
        selection_mode="directory",
    )
    output_directory_picker
    return (output_directory_picker,)


@app.cell(hide_code=True)
def _(checkpoint_path, output_directory_picker):
    # Determine prototype path and combine a legacy local config with the checkpoint defaults.
    if output_directory_picker.value:
        prototype_path = output_directory_picker.value[0] / "prototypes"
    else:
        prototype_path = checkpoint_path / "prototypes"

    viz_config_file = prototype_path / ProtoDepictor.DEFAULT_VISUALIZATION_CONFIG
    default_viz_config_file = checkpoint_path / ProtoDepictor.DEFAULT_VISUALIZATION_CONFIG

    base_viz_config = {}
    if default_viz_config_file.exists():
        with open(default_viz_config_file) as f:
            base_viz_config = yaml.safe_load(f) or {}
    local_viz_config = {}
    if viz_config_file.exists():
        with open(viz_config_file) as f:
            local_viz_config = yaml.safe_load(f) or {}

    # Older prototype folders stored only the editable attribution/view settings.
    # Keep those settings, but inherit the depictor type and audio-specific defaults
    # from the checkpoint-level configuration.
    loaded_viz_config = {**base_viz_config, **local_viz_config}
    for section in ("attribution", "view"):
        base_section = base_viz_config.get(section, {})
        local_section = local_viz_config.get(section, {})
        merged_section = {**base_section, **local_section}
        if isinstance(base_section.get("params"), dict) and isinstance(local_section.get("params"), dict):
            merged_section["params"] = {
                **base_section["params"],
                **local_section["params"],
            }
        loaded_viz_config[section] = merged_section

    config_source = viz_config_file if local_viz_config else default_viz_config_file
    viz_module = loaded_viz_config.get("module", "cabrnet.core.visualization.visualizer")
    viz_type = loaded_viz_config.get("type", "SimilarityVisualizer")
    default_attribution = check_attribution_type(
        loaded_viz_config.get("attribution", {}).get("type", "saliency"),
        getattr(importlib.import_module(viz_module), viz_type).SUPPORTED_ATTRIBUTION_METHODS,
        config_source,
    )
    check_view_type(loaded_viz_config.get("view", {}).get("type", "heatmap"), config_source)
    default_attribution_params = loaded_viz_config.get("attribution", {}).get("params", {})
    default_view = loaded_viz_config.get("view", {}).get("type", "heatmap")
    default_view_params = loaded_viz_config.get("view", {}).get("params", {})
    return (
        default_attribution,
        default_attribution_params,
        default_view,
        default_view_params,
        prototype_path,
        viz_config_file,
        viz_module,
        viz_type,
    )


@app.cell
def _(default_attribution, viz_module, viz_type):
    depictor_class = getattr(importlib.import_module(viz_module), viz_type)
    attribution_selector = mo.ui.radio(
        depictor_class.SUPPORTED_ATTRIBUTION_METHODS,
        value=default_attribution,
        inline=True,
    )
    attribution_selector
    return (attribution_selector,)


@app.cell(hide_code=True)
def _(attribution_selector, default_attribution_params):
    _attribution = attribution_selector.value
    _is_grad_method = _attribution in ["prp", "smoothgrad", "saliency", "randgrad"]

    _attribution_elements = {
        "num_samples": mo.ui.slider(
            start=1,
            stop=50,
            step=1,
            value=default_attribution_params.get("num_samples", 10),
            show_value=True,
        ),
        "noise_ratio": mo.ui.number(
            value=default_attribution_params.get("noise_ratio", 0.2),
        ),
        "stability_factor": mo.ui.number(
            value=default_attribution_params.get("stability_factor", 1e-6),
        ),
        "polarity": mo.ui.radio(
            ["positive", "negative", "absolute", "none"],
            value=default_attribution_params.get("polarity", "positive"),
        ),
        "gaussian_ksize": mo.ui.slider(
            start=0,
            stop=20,
            step=1,
            value=default_attribution_params.get("gaussian_ksize", 5),
            show_value=True,
        ),
        "similarity_threshold": mo.ui.number(
            value=default_attribution_params.get("similarity_threshold", 0.1),
        ),
        "grads_x_input": mo.ui.switch(
            value=default_attribution_params.get("grads_x_input", False),
        ),
    }

    # Only include relevant parameters based on attribution method
    _param_map = {
        "smoothgrad": [
            "num_samples",
            "noise_ratio",
            "polarity",
            "gaussian_ksize",
            "similarity_threshold",
            "grads_x_input",
        ],
        "prp": ["stability_factor", "normalize"],
        "saliency": [
            "polarity",
            "gaussian_ksize",
            "similarity_threshold",
            "grads_x_input",
        ],
        "randgrad": [
            "polarity",
            "gaussian_ksize",
            "similarity_threshold",
            "grads_x_input",
        ],
    }

    if _attribution in _param_map:
        explanation_parameters = mo.ui.dictionary(
            {k: v for k, v in _attribution_elements.items() if k in _param_map[_attribution]},
            label="Attribution settings",
        )
    else:
        explanation_parameters = mo.ui.dictionary({})
    explanation_parameters if _attribution in _param_map else mo.callout(
        "No parameter for this attribution function", "info"
    )
    return (explanation_parameters,)


@app.cell
def _(default_view):
    view_selector = mo.ui.radio(list(SUPPORTED_VIEWING_FUNCTIONS.keys()), value=default_view, inline=True)
    view_selector
    return (view_selector,)


@app.cell(hide_code=True)
def _(default_view_params, view_selector):
    view_method = view_selector.value

    view_parameters = mo.ui.dictionary(
        {
            "percentile": mo.ui.slider(
                start=0,
                stop=1,
                step=0.05,
                value=default_view_params.get("percentile", 0.7),
                show_value=True,
            ),
            "thickness": mo.ui.slider(
                start=1,
                stop=5,
                step=1,
                value=default_view_params.get("thickness", 2),
                show_value=True,
                disabled=(view_method == "crop_to_percentile"),
            ),
            "overlay": mo.ui.switch(
                value=default_view_params.get("overlay", True),
                disabled=(view_method != "heatmap"),
            ),
        },
        label="Visualization settings",
    )
    view_parameters
    return (view_parameters,)


@app.cell(hide_code=True)
def _(
    attribution_selector,
    checkpoint_path,
    explanation_parameters,
    model,
    view_parameters,
    view_selector,
    viz_config_file,
    viz_module,
    viz_type,
):
    viz_config = {
        "module": viz_module,
        "type": viz_type,
        "attribution": {
            "type": attribution_selector.value,
            "params": explanation_parameters.value,
        },
        "view": {"type": view_selector.value, "params": view_parameters.value},
    }

    existing_viz_config = None
    if viz_config_file.exists():
        with open(viz_config_file) as _f:
            existing_viz_config = yaml.safe_load(_f)

    visualizer = ProtoDepictor.build_from_config(
        viz_config, model=model, dataset_config=load_config(checkpoint_path / DatasetManager.DEFAULT_DATASET_CONFIG)
    )
    return existing_viz_config, visualizer, viz_config


@app.cell
def _(existing_viz_config, viz_config):
    run_extract_proto = mo.ui.run_button(
        label="Extract prototypes" if viz_config != existing_viz_config else "Force re-extract prototype"
    )
    run_extract_proto
    return (run_extract_proto,)


@app.cell(hide_code=True)
def _(
    checkpoint_path,
    class_indices,
    datasets,
    device_selector,
    existing_viz_config,
    model,
    prototype_path,
    run_extract_proto,
    visualizer,
    viz_config,
    viz_config_file,
):
    mo.stop(
        not run_extract_proto.value and existing_viz_config != viz_config,
        mo.callout(
            "Prototypes must be re-generated, click on 'Extract prototypes'",
            "warn",
        ),
    )
    prototype_path.mkdir(exist_ok=True)

    if run_extract_proto.value:
        model.extract_prototypes(
            raw_dataset=datasets["projection_set"]["raw_dataset"],
            projection_info=load_projection_info(filename=checkpoint_path / CaBRNet.DEFAULT_PROJECTION_INFO),
            depictor=visualizer,
            dir_path=prototype_path,
            device=device_selector.value,
            verbose=True,
            class_indices=class_indices,
        )

    # Save visualization config to prototypes folder

    with open(viz_config_file, "w") as _f:
        yaml.dump(viz_config, _f)

    # create an artificial dependency so that marimo can reload
    model_with_prototypes = model
    return (model_with_prototypes,)


@app.cell(hide_code=True)
def _(existing_viz_config, run_extract_proto, viz_config):
    mo.stop(
        not run_extract_proto.value and existing_viz_config != viz_config,
        mo.callout(
            "Prototypes must be re-generated, click on 'Extract prototypes'",
            "warn",
        ),
    )
    run_explain_global = mo.ui.run_button(label="Generate global explanation")
    run_explain_global
    return (run_explain_global,)


@app.cell(hide_code=True)
def _(
    checkpoint_path,
    model,
    output_directory_picker,
    prototype_path,
    run_explain_global,
):
    mo.stop(not run_explain_global.value)

    if output_directory_picker.value:
        global_explanation_path = (output_directory_picker.value[0]) / "global"
    else:
        global_explanation_path = checkpoint_path / "global"

    model.explain_global(prototype_dir=prototype_path, output_dir=global_explanation_path, output_format="pdf")
    mo.pdf(global_explanation_path / "global_explanation.pdf")
    return


@app.function(hide_code=True)
def sample_examples_from_metadata(metadata, limit_per_class=5) -> dict[int, list[int]]:
    """Return at most ``limit_per_class`` non-repeated samples for each target class."""
    by_class = defaultdict(list)
    for sample_idx, sample_metadata in enumerate(metadata):
        for class_idx in sample_metadata.target_indices:
            by_class[class_idx].append(sample_idx)

    selected_samples = set()
    result = {}
    for class_idx, sample_indices in sorted(by_class.items()):
        selected_for_class = []
        for sample_position in torch.randperm(len(sample_indices)).tolist():
            sample_idx = sample_indices[sample_position]
            if sample_idx in selected_samples:
                continue
            selected_for_class.append(sample_idx)
            selected_samples.add(sample_idx)
            if len(selected_for_class) == limit_per_class:
                break
        if selected_for_class:
            result[class_idx] = selected_for_class
    return result


@app.cell(hide_code=True)
def _():
    def render_probability_histogram(labels, probabilities, max_bars=25):
        """Render the highest class probabilities as a horizontal bar chart."""
        probabilities = probabilities.detach().cpu()
        if probabilities.ndim != 1 or len(labels) != len(probabilities):
            raise ValueError("Class labels and probabilities must be equally sized one-dimensional sequences.")

        top_count = min(max_bars, len(probabilities))
        top_scores, top_positions = probabilities.topk(top_count)
        rows = []
        for position, score in zip(top_positions.tolist(), top_scores.tolist()):
            label = str(labels[position]).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            percentage = 100 * score
            rows.append(
                f'<div style="display:flex; align-items:center; gap:0.5rem; margin:0.2rem 0">'
                f'<div style="width:12rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap" title="{label}">{label}</div>'
                f'<div style="height:1rem; width:{percentage:.2f}%; min-width:1px; background:#4c78a8"></div>'
                f'<div style="width:4rem; text-align:right">{percentage:.1f}%</div>'
                "</div>"
            )
        return mo.Html('<div style="max-width:48rem">' + "".join(rows) + "</div>")

    def display_spectrogram(raw_spectrogram, spectrogram_image_transform):
        """Render a raw STFT with the dataset's model-input spectrogram transform."""
        if not isinstance(raw_spectrogram, torch.Tensor) or raw_spectrogram.ndim != 2:
            raise TypeError("Spectrogram previews require one raw STFT shaped (frequency, time).")

        spectrogram = spectrogram_image_transform(raw_spectrogram.unsqueeze(0)).squeeze(0).detach().cpu()
        if spectrogram.ndim != 2:
            raise ValueError(f"spectrogram_image must return one 2D spectrogram, got {tuple(spectrogram.shape)}.")
        spectrogram_min, spectrogram_max = spectrogram.min(), spectrogram.max()
        if spectrogram_max > spectrogram_min:
            spectrogram = (spectrogram - spectrogram_min) / (spectrogram_max - spectrogram_min)
        else:
            spectrogram = torch.zeros_like(spectrogram)
        image = Image.fromarray((spectrogram.flip(0).numpy() * 255).astype("uint8"), mode="L")
        return mo.image(image)

    return display_spectrogram, render_probability_histogram


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Select sample**

    A sample may contain multiple target classes. We first group samples by every
    class they contain, then show each sample only once and keep at most five
    samples per class. This avoids treating a multi-label target as one arbitrary
    scalar class.
    """)
    return


@app.cell(hide_code=True)
def _(
    classes,
    dataset_config_path,
    display_spectrogram,
    multilabel,
    selected_test_set,
    test_dataset_raw,
):
    samples_metadata = get_samples_metadata(test_dataset_raw)
    samples_for_selection = sample_examples_from_metadata(samples_metadata, 5)
    spectrogram_image_transform = None
    if multilabel:
        spectrogram_image_transform = DatasetManager.get_dataset_transform_stage(
            dataset_config_path,
            selected_test_set,
            "spectrogram_image",
        )

    def _create_row(class_number, indices):
        result = {"name": classes[class_number]}
        for i, index in enumerate(indices):
            if multilabel:
                result[str(i)] = mo.lazy(display_spectrogram(test_dataset_raw[index][0], spectrogram_image_transform))
            else:
                source_path = samples_metadata[index].source_path
                if source_path is None:
                    raise RuntimeError(f"Sample {index} has no source file for preview.")
                result[str(i)] = mo.lazy(mo.image(source_path))
        return result

    img_picker = mo.ui.file()
    table = mo.ui.table(
        [_create_row(class_number, indices) for (class_number, indices) in samples_for_selection.items()],
        selection="single-cell",
        freeze_columns_left=["name"],
    )
    example_picker = mo.ui.tabs({"File": img_picker, "Dataset": table})
    example_picker
    return (
        example_picker,
        img_picker,
        samples_for_selection,
        samples_metadata,
        spectrogram_image_transform,
        table,
    )


@app.cell(hide_code=True)
def _(
    display_spectrogram,
    example_picker,
    img_picker,
    multilabel,
    samples_for_selection,
    samples_metadata,
    spectrogram_image_transform,
    table,
    test_dataset_raw,
):
    img_id = None
    if example_picker.value == "File":
        mo.stop(
            len(img_picker.value) == 0,
            mo.callout("Select a file to compute an explanation", "warn"),
        )
        if multilabel:
            raise NotImplementedError(
                "Explaining uploaded audio files is not supported yet. AudioProtoPNet requires a raw complex STFT "
                "built with the dataset's sample rate, FFT, and preprocessing configuration; select a Dataset sample instead."
            )
        img = Image.open(BytesIO(img_picker.value[0].contents))
        preview = mo.image(img)
    else:
        mo.stop(
            len(table.value) == 0,
            mo.callout("Select a dataset sample to compute an explanation", "warn"),
        )
        img_id = list(samples_for_selection.values())[int(table.value[0].row)][int(table.value[0].column)]
        img = test_dataset_raw[img_id][0]
        if multilabel:
            preview = display_spectrogram(img, spectrogram_image_transform)
        else:
            source_path = samples_metadata[img_id].source_path
            if source_path is None:
                raise RuntimeError(f"Sample {img_id} has no source file for preview.")
            preview = mo.image(source_path)

    class_specific_switch = mo.ui.switch(
        value=True,
        label="Show only prototypes for chosen class",
        disabled=multilabel,
    )
    mo.vstack(
        [
            preview,
            class_specific_switch,
        ]
    )
    return class_specific_switch, img, img_id


@app.cell(hide_code=True)
def _(
    classes,
    device_selector,
    img,
    model,
    multilabel,
    render_probability_histogram,
    test_dataset,
):
    if multilabel:
        model_input = test_dataset.transform(img)
        if not isinstance(model_input, torch.Tensor):
            raise TypeError("Multi-label notebook explanations require a tensor preprocessing transform.")
        if model_input.ndim == 3:
            model_input = model_input.unsqueeze(0)
        with torch.no_grad():
            logits = model(model_input.to(device_selector.value))[0][0]
        declared_indices = torch.tensor(
            get_declared_class_indices(test_dataset),
            dtype=torch.long,
            device=logits.device,
        )
        scores = logits.index_select(0, declared_indices).sigmoid()
        score_class_indices = declared_indices
    else:
        model_input = test_dataset.transform(img)
        if not isinstance(model_input, torch.Tensor):
            raise TypeError("Single-label notebook explanations require a tensor preprocessing transform.")
        if model_input.ndim == 3:
            model_input = model_input.unsqueeze(0)
        with torch.no_grad():
            logits = model(model_input.to(device_selector.value))[0][0]
        scores = logits.softmax(dim=0)
        score_class_indices = torch.arange(len(scores), device=logits.device)

    score_labels = [classes[int(class_idx)] for class_idx in score_class_indices.tolist()]
    top_scores, top_positions = scores.topk(min(5, len(scores)))
    top_labels = [score_labels[position] for position in top_positions.tolist()]
    probability_histogram = render_probability_histogram(top_labels, top_scores, max_bars=5)
    target_options = {
        f"{classes[int(score_class_indices[position])]} ({score:.3f})": int(score_class_indices[position])
        for position, score in zip(top_positions.tolist(), top_scores.tolist())
    }
    target_selector = mo.ui.radio(list(target_options), label="Class to explain")
    run_button_explanation = mo.ui.run_button(label="Compute explanation")

    mo.vstack(
        [
            mo.md("### Top-five class probabilities"),
            probability_histogram,
            target_selector,
            run_button_explanation,
        ]
    )
    return run_button_explanation, target_options, target_selector


@app.cell
def _(
    checkpoint_path,
    class_specific_switch,
    device_selector,
    img,
    model_with_prototypes,
    prototype_path,
    run_button_explanation,
    target_options,
    target_selector,
    test_dataset,
    visualizer,
):
    mo.stop(
        not run_button_explanation.value,
        mo.callout("Click on previous button to run explanation", "info"),
    )

    target = None if target_selector is None else target_options[target_selector.value]
    model_with_prototypes.to(device_selector.value).explain(
        img=img,
        preprocess=test_dataset.transform,
        depictor=visualizer,
        device=device_selector.value,
        prototype_dir=prototype_path,
        output_dir=checkpoint_path / "explanations",
        exist_ok=True,
        output_format="pdf",
        class_specific=class_specific_switch.value,
        target=target,
    )
    mo.pdf(checkpoint_path / "explanations" / "explanation.pdf")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Explanation metrics

    This part provides different ways to measure the correctness / robustness of the provided explanations
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Local perturbation analysis

    Tests prototype robustness to image perturbations (brightness, contrast, saturation, hue, blur, distortion).
    """)
    return


@app.cell
def _():
    pert_options = mo.ui.dictionary(
        {
            "num_prototypes": mo.ui.slider(
                start=1,
                stop=10,
                step=1,
                value=2,
                show_value=True,
            ),
            "dual_mode": mo.ui.switch(value=True),
        },
        label="Analysis settings",
    )
    pert_options
    return (pert_options,)


@app.cell(hide_code=True)
def _():
    perturbation_type = mo.ui.radio(
        options=[
            "brightness",
            "contrast",
            "saturation",
            "hue",
            "blur",
            "distortion",
            "all",
        ],
        inline=True,
        value="brightness",
    )
    perturbation_type
    return (perturbation_type,)


@app.cell(hide_code=True)
def _(perturbation_type):
    _perturbation_elements = {
        "brightness": mo.ui.slider(
            start=0,
            stop=1,
            step=0.1,
            value=0.3,
            show_value=True,
        ),
        "contrast": mo.ui.slider(
            start=0,
            stop=1,
            step=0.1,
            value=0.2,
            show_value=True,
        ),
        "saturation": mo.ui.slider(
            start=0,
            stop=1,
            step=0.1,
            value=0.3,
            show_value=True,
        ),
        "hue": mo.ui.slider(
            start=-0.5,
            stop=0.5,
            step=0.1,
            value=0.3,
            show_value=True,
        ),
        "gaussian_ksize": mo.ui.slider(
            start=1,
            stop=29,
            step=2,
            value=21,
            show_value=True,
        ),
        "gaussian_sigma": mo.ui.slider(
            start=0,
            stop=5,
            step=0.5,
            value=2.0,
            show_value=True,
        ),
        "distortion_periods": mo.ui.slider(
            start=0,
            stop=10,
            step=1,
            value=5,
            show_value=True,
        ),
        "distortion_amplitude": mo.ui.slider(
            start=0,
            stop=10,
            step=0.5,
            value=7.0,
            show_value=True,
        ),
        "distortion_direction": mo.ui.dropdown(
            options=["horizontal", "vertical", "both"],
            value="both",
        ),
    }

    # Only include relevant parameters based on selection
    _perturbation_type = perturbation_type.value
    if _perturbation_type == "all":
        perturbation_parameters = mo.ui.dictionary(_perturbation_elements, label="Perturbation strength")
    else:
        # Map perturbation type to its required parameter keys
        param_map = {
            "brightness": ["brightness"],
            "contrast": ["contrast"],
            "saturation": ["saturation"],
            "hue": ["hue"],
            "blur": ["gaussian_ksize", "gaussian_sigma"],
            "distortion": [
                "distortion_periods",
                "distortion_amplitude",
                "distortion_direction",
            ],
        }
        perturbation_parameters = mo.ui.dictionary(
            {k: v for k, v in _perturbation_elements.items() if k in param_map.get(_perturbation_type, [])},
            label="Perturbation strength",
        )
    perturbation_parameters
    return (perturbation_parameters,)


@app.cell(hide_code=True)
def _():
    PERTURBATION_CONFIGS = {
        "brightness": lambda p: {
            "type": "brightness",
            "params": {"brightness_factor": p["brightness"]},
        },
        "contrast": lambda p: {
            "type": "contrast",
            "params": {"contrast_factor": p["contrast"]},
        },
        "saturation": lambda p: {
            "type": "saturation",
            "params": {"saturation_factor": p["saturation"]},
        },
        "hue": lambda p: {"type": "hue", "params": {"hue_factor": p["hue"]}},
        "blur": lambda p: {
            "type": "blur",
            "params": {
                "gaussian_blur_ksize": int(p["gaussian_ksize"]),
                "gaussian_blur_sigma": p["gaussian_sigma"],
            },
        },
        "distortion": lambda p: {
            "type": "distortion",
            "params": {
                "distortion_periods": int(p["distortion_periods"]),
                "distortion_amplitude": p["distortion_amplitude"],
                "distortion_direction": p["distortion_direction"],
            },
        },
    }

    PERTURBATION_NAMES = list(PERTURBATION_CONFIGS.keys())

    def run_all_perturbations(
        model,
        img,
        preprocess,
        visualizer,
        device,
        params: dict,
        num_prototypes: int,
        dual_mode: bool,
        output_dir,
        prototype_dir,
    ) -> tuple[dict, dict]:
        """Run all perturbations and return delta scores per prototype."""
        r = {}
        original_scores = {}

        for perturbation_name in PERTURBATION_NAMES:
            cfg = PERTURBATION_CONFIGS[perturbation_name](params)
            perturbations = {perturbation_name: cfg}

            stats = perturbation_analyze(
                model=model,
                img=img,
                img_id="selected",
                preprocess=preprocess,
                visualizer=visualizer,
                device=device,
                perturbations=perturbations,
                num_prototypes=num_prototypes,
                enable_dual_mode=dual_mode,
                debug_dir=output_dir,
                debug_format="png",
                prototype_dir=prototype_dir,
            )

            for stat in stats:
                delta_score = abs(stat["original_score"] - stat["score_after_perturbation"])
                proto_idx = stat["proto_idx"]
                if proto_idx not in r:
                    original_scores[proto_idx] = stat["original_score"]
                    r[proto_idx] = [delta_score]
                else:
                    r[proto_idx].append(delta_score)

        return r, original_scores

    return PERTURBATION_CONFIGS, PERTURBATION_NAMES, run_all_perturbations


@app.function(hide_code=True)
def build_analysis_graph(
    names: list,
    delta_scores: dict,
    original_scores: dict,
    output_dir: Path,
    prototype_dir: Path,
) -> Path:
    """Build radar plots and aggregate graph. Return path to final image."""
    max_value = ceil(max([max(scores) for scores in delta_scores.values()]))

    graph = PrototypeAnalysisGraph()
    images_dir = output_dir / "images"
    images_dir.mkdir(exist_ok=True, parents=True)

    for proto_idx, scores in delta_scores.items():
        radar_path = output_dir / f"proto_{proto_idx}.png"
        radar_plot(
            labels=names,
            data=scores,
            output_file=radar_path,
            title=f"Prototype {proto_idx}",
            max_value=max_value,
        )

        patch_path = images_dir / f"img_p{proto_idx}_patch.png"
        prototype_img_path = prototype_dir / f"prototype_{proto_idx}.png"

        graph.add_block(
            prototype_label=f"Prototype {proto_idx}",
            prototype_img_path=prototype_img_path,
            test_patch_img_path=patch_path,
            radar_plot_path=radar_path,
            original_sim_score=original_scores[proto_idx],
        )

    output_path = output_dir / "img_sensitivity_radar.pdf"
    graph.render(output_path.with_suffix(""), output_format="pdf")
    return output_path


@app.cell
def _():
    run_perturbation_btn = mo.ui.run_button(label="Run perturbation analysis")
    run_perturbation_btn
    return (run_perturbation_btn,)


@app.cell(hide_code=True)
def _(
    PERTURBATION_CONFIGS,
    PERTURBATION_NAMES,
    checkpoint_path,
    device_selector,
    img,
    model_with_prototypes,
    pert_options,
    perturbation_parameters,
    perturbation_type,
    prototype_path,
    run_all_perturbations,
    run_perturbation_btn,
    test_dataset,
    visualizer,
):
    mo.stop(
        not run_perturbation_btn.value,
        mo.callout("Click on previous button to run perturbation analysis", "info"),
    )
    try:
        model_with_prototypes.check_analysis_support("perturbation")
    except NotImplementedError as error:
        mo.stop(True, mo.callout(str(error), "warn"))

    # Prepare output directory
    perturbation_dir = checkpoint_path / "perturbation_analysis"
    perturbation_dir.mkdir(exist_ok=True, parents=True)

    p = perturbation_parameters.value
    selected = perturbation_type.value
    delta_scores = None

    if selected != "all":
        # Single perturbation analysis
        cfg = PERTURBATION_CONFIGS[selected](p)
        perturbations = {selected: cfg}
        stats_perturbation = perturbation_analyze(
            model=model_with_prototypes,
            img_id="",
            img=img,
            preprocess=test_dataset.transform,
            visualizer=visualizer,
            device=device_selector.value,
            perturbations=perturbations,
            num_prototypes=pert_options.value["num_prototypes"],
            enable_dual_mode=pert_options.value["dual_mode"],
            debug_dir=perturbation_dir,
            debug_format="pdf",
            prototype_dir=prototype_path,
        )
        result_path = perturbation_dir / "img_sensitivity.pdf"
        mo.ui.table(stats_perturbation, label="Perturbation analysis results")
    else:
        # Analyze all perturbations
        delta_scores, original_scores = run_all_perturbations(
            model=model_with_prototypes,
            img=img,
            preprocess=test_dataset.transform,
            visualizer=visualizer,
            device=device_selector.value,
            params=p,
            num_prototypes=pert_options.value["num_prototypes"],
            dual_mode=pert_options.value["dual_mode"],
            output_dir=perturbation_dir,
            prototype_dir=prototype_path,
        )

        # Build visualization
        result_path = build_analysis_graph(
            names=PERTURBATION_NAMES,
            delta_scores=delta_scores,
            original_scores=original_scores,
            output_dir=perturbation_dir,
            prototype_dir=prototype_path,
        )

    mo.pdf(result_path)
    return


@app.cell
def _():
    num_prototypes_pointing = mo.ui.slider(
        start=1,
        stop=10,
        step=1,
        value=2,
        show_value=True,
    )
    area_percentage = mo.ui.slider(
        start=0.01,
        stop=1,
        step=0.01,
        value=0.1,
        show_value=True,
    )
    mo.ui.dictionary(
        {
            "num_prototypes": num_prototypes_pointing,
            "area_percentage": area_percentage,
        },
        label="Analysis settings",
    )
    return area_percentage, num_prototypes_pointing


@app.cell
def _():
    run_pointing_btn = mo.ui.run_button(label="Run pointing game analysis")
    run_pointing_btn
    return (run_pointing_btn,)


@app.cell
def _(
    area_percentage,
    checkpoint_path,
    device_selector,
    example_picker,
    img,
    img_id,
    model_with_prototypes,
    num_prototypes_pointing,
    prototype_path,
    run_pointing_btn,
    test_dataset,
    visualizer,
):
    mo.stop(
        example_picker.value != "Dataset",
        mo.callout(
            mo.md(
                "Pointing game analysis is only supported with dataset images: "
                "select the image from the dataset instead of from file (see image selector; tab 'Dataset')",
            ),
            "danger",
        ),
    )
    mo.stop(
        not run_pointing_btn.value,
        mo.callout("Click on previous button to run pointing game analysis", "info"),
    )
    try:
        model_with_prototypes.check_analysis_support("pointing_game")
    except NotImplementedError as error:
        mo.stop(True, mo.callout(str(error), "warn"))

    # Look for segmentations directory
    segmentation_dir = Path(test_dataset.root).parent.parent / "segmentations"

    mo.stop(
        not segmentation_dir.exists(),
        mo.callout(
            mo.md(
                f"Segmentation directory not found at {segmentation_dir}. \n"
                f"Please add segmentation masks to {segmentation_dir} to use pointing game analysis. You may use this command:\n\n"
                f"`.venv/bin/python3 tools/download_datasets.py --use-segmentation --target <dataset_name>`\n",
            ),
            "warn",
        ),
    )

    # Find corresponding segmentation file (search for common image extensions)
    segmentation_file = (segmentation_dir / "/".join(test_dataset.imgs[img_id][0].split("/")[-2:])).with_suffix(".png")

    # Load segmentation with PIL
    seg = Image.open(segmentation_file)

    pointing_dir = checkpoint_path / "relevance"
    pointing_dir.mkdir(exist_ok=True, parents=True)

    pointing_game_analyze(
        model=model_with_prototypes,
        img=img,
        img_id="selected",
        seg=seg,
        preprocess=test_dataset.transform,
        visualizer=visualizer,
        device=device_selector.value,
        area_percentage=area_percentage.value,
        num_prototypes=num_prototypes_pointing.value,
        debug_dir=pointing_dir,
        debug_format="pdf",
        prototype_dir=prototype_path,
    )

    mo.pdf(pointing_dir / "imgselected_relevance_analysis.pdf")
    return


if __name__ == "__main__":
    app.run()
