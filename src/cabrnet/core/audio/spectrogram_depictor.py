from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, cast, get_args

import numpy as np
import torch
import torchaudio
from loguru import logger
from PIL import Image
from torch import Tensor, nn

from cabrnet.archs.generic.model import CaBRNet
from cabrnet.core.attribution.prp_utils import get_cabrnet_lrp_composite_model
from cabrnet.core.audio.attribution import attribution_to_audio, compute_attribution
from cabrnet.core.audio.datasets import LabeledSpectroDataset, SpectroConfig
from cabrnet.core.audio.noise import ColoredNoiseAugmentor
from cabrnet.core.audio.spectrogram import SpectrogramImage, UnsqueezeChannel, get_spectrogram_depiction_transforms
from cabrnet.core.utils.data import DatasetManager
from cabrnet.core.utils.exceptions import check_mandatory_fields
from cabrnet.core.utils.parser import load_config
from cabrnet.core.visualization.depictor import ProtoDepictor
from cabrnet.core.visualization.view import SUPPORTED_VIEWING_FUNCTIONS

# Type alias for attribution methods
AttributionMethod = Literal["saliency", "prp", "randgrad", "ig"]


def _image_to_tensor(image: Image.Image) -> Tensor:
    """Convert an RGB PIL image to a normalized channel-first tensor.

    Args:
        image (Image.Image): Image to convert.

    Returns:
        Normalized channel-first image tensor.
    """
    return torch.from_numpy(np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0)


def _tensor_to_image(tensor: Tensor) -> Image.Image:
    """Convert a normalized channel-first tensor to an RGB PIL image.

    Args:
        tensor (Tensor): Tensor to convert.

    Returns:
        RGB image.
    """
    array = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray((array * 255).astype(np.uint8))


class SpectrogramDepictor(ProtoDepictor):
    """Generates visual explanations of the classified sounds using the spectrogram.

    The algorithm always consists in generating a spectrogram image, sometimes with augmentations such as artificial noise,
    followed by computing the attribution on the spectrogram pixels.

    Attributes:
        model: Model whose prototypes are visualized.
        attribution_method: Method used to compute prototype attributions.
        spectro_config: STFT configuration of the source dataset.
    """

    SUPPORTED_ATTRIBUTION_METHODS: tuple[str, ...] = get_args(AttributionMethod)

    @property
    def extension(self) -> str:
        """Returns the image file extension.

        Returns:
            PNG extension.
        """
        return "png"

    def __init__(
        self,
        model: CaBRNet,
        attribution_method: AttributionMethod,
        view_fn: Callable[..., Image.Image],
        spectro_config: SpectroConfig,
        spectro_to_img: SpectrogramImage,
        attribution_params: dict[str, Any],
        view_params: dict[str, Any],
        config_file: Path | None = None,
        feature_transform: nn.Module | None = None,
        latent_width: int | None = None,
        *args,
        **kwargs,
    ):
        """Initializes an image depictor for complex-STFT inputs.

        Args:
            model (CaBRNet): Model whose prototype is depicted.
            attribution_method (AttributionMethod): Attribution algorithm.
            view_fn (Callable[..., Image.Image]): Function combining image and attribution.
            spectro_config (SpectroConfig): Source STFT configuration.
            spectro_to_img (SpectrogramImage): Transform used for spectrogram rendering.
            attribution_params (dict[str, Any]): Attribution algorithm parameters.
            view_params (dict[str, Any]): Rendering parameters.
            config_file (Path | None, optional): Visualization configuration path. Default: None.
            feature_transform (Module | None, optional): Model-input transform. Default: None.
            latent_width (int | None, optional): Width of the raw (pre-resize) similarity/
                activation grid that a resolved ``location``'s time component is expressed in
                (e.g. a ProtoMelody ProtoNote's raw activation trace width). Forwarded to
                ``view_fn`` so it can rescale ``location`` onto the rendered spectrogram; unused
                when ``view_fn`` doesn't accept it. Default: None.
        """
        if attribution_params is None:
            raise ValueError("attribution_params must be provided.")
        if view_params is None:
            raise ValueError("view_params must be provided.")

        super().__init__(*args, **kwargs)
        self.attribution_method: AttributionMethod = attribution_method
        self.attribution_params = attribution_params
        self.view_fn = view_fn
        self.view_params = view_params
        self.config_file = config_file
        self.latent_width = latent_width
        self.spectro_config = spectro_config
        self.spectro_to_img = spectro_to_img
        self.transform: nn.Module = (
            feature_transform
            if feature_transform is not None
            else torch.nn.Sequential(spectro_to_img, UnsqueezeChannel(size=3))
        )

        assert spectro_config.width is not None

        # Create colored-noise augmentor from spectro config
        self.brown_noise_augmentor = ColoredNoiseAugmentor(
            n_fft=spectro_config.n_fft,
            width=spectro_config.width,
            hop_length=spectro_config.hop_length,
            color=attribution_params.pop("color", "brown"),
            num_samples=attribution_params.pop("num_samples", 16),
            noise_ratio=attribution_params.pop("noise_ratio", 0.1),
            bank_size=attribution_params.pop("bank_size", 256),
        )

        self.model = model
        if self.attribution_method == "prp":
            logger.info("Canonizing model for PRP")
            self.model = get_cabrnet_lrp_composite_model(
                model=model,
                set_bias_to_zero=True,
                stability_factor=self.attribution_params.get("stability_factor", 1e-6),
                use_zbeta=True,
            )

    def forward(
        self,
        complex_stft: Tensor,
        proto_idx: int,
        device: torch.device,
        location: tuple[int, int] | str | None = None,
    ) -> Tensor:
        """Renders one prototype attribution over a mel spectrogram.

        Args:
            complex_stft (Tensor): Complex STFT to render.
            proto_idx (int): Prototype to attribute.
            device (torch.device): Device used for attribution.
            location (tuple[int, int] | str | None, optional): Requested prototype location. Default: None.

        Returns:
            Rendered RGB tensor.
        """
        # Get attribution (augmentation, channel-collapse, blur, resize and normalize are
        # all handled inside get_attribution's single post_process call).
        sim_map = self.get_attribution(
            complex_stft=complex_stft,
            proto_idx=proto_idx,
            device=device,
            location=location,
        )
        assert not np.any(np.isnan(sim_map)), f"sim map contains nan: {sim_map}"

        # Convert complex STFT to spectrogram image for visualization
        spectrogram_img_tensor = self.spectro_to_img(complex_stft.unsqueeze(0)).squeeze(0).detach().cpu()

        # spectro_to_img is dB-scaled (~[-80, 0]); min-max normalize to [0, 1] for display,
        # otherwise *255 -> uint8 wraps the negatives into black-and-white noise.
        spec = spectrogram_img_tensor.numpy().astype(np.float32)
        spec_min, spec_max = spec.min(), spec.max()
        spec = (spec - spec_min) / (spec_max - spec_min) if spec_max > spec_min else np.zeros_like(spec)

        # (freq, time) -> uint8 grayscale -> RGB
        spectrogram_np = (spec * 255).astype(np.uint8)

        # spectrogram frequencies must be reversed
        sim_map = np.flip(sim_map, 0)
        spectrogram_img = Image.fromarray(np.flip(spectrogram_np, 0), mode="L").convert("RGB")

        # Apply viewing function, then convert to the image-tensor convention (3, H, W) in [0, 1].
        # Only a concretely-resolved (h, w) location can be rescaled and drawn; "max"/None
        # requests are resolved internally by attribution and never come back out, so they're
        # passed through as no line rather than guessed at here.
        return _image_to_tensor(
            self.view_fn(
                img=spectrogram_img,
                sim_map=sim_map,
                location=location if isinstance(location, tuple) else None,
                latent_width=self.latent_width,
                **self.view_params,
            )
        )

    def save(
        self,
        raw_input: Tensor,
        folder: Path,
        filename: str,
        proto_idx: int,
        device: torch.device,
        location: tuple[int, int] | str | None = None,
    ) -> Path:
        """Saves one rendered spectrogram attribution as a PNG file.

        Args:
            raw_input (Tensor): Complex STFT to render.
            folder (Path): Destination directory.
            filename (str): Output basename.
            proto_idx (int): Prototype to attribute.
            device (torch.device): Device used for attribution.
            location (tuple[int, int] | str | None, optional): Requested prototype location. Default: None.

        Returns:
            Path to the saved image.
        """
        visualization = self.forward(
            complex_stft=raw_input,
            proto_idx=proto_idx,
            device=device,
            location=location,
        )
        folder.mkdir(parents=True, exist_ok=True)
        output_path = folder / f"{filename}.{self.extension}"
        _tensor_to_image(visualization).save(output_path)
        return output_path

    def get_attribution(
        self,
        complex_stft: Tensor,
        proto_idx: int,
        device: torch.device,
        location: tuple[int, int] | str | None = None,
    ) -> np.ndarray:
        """Computes and post-processes an attribution map for one prototype.

        Args:
            complex_stft (Tensor): Complex STFT to attribute.
            proto_idx (int): Prototype to attribute.
            device (torch.device): Device used for attribution.
            location (tuple[int, int] | str | None, optional): Requested prototype location. Default: None.

        Returns:
            Two-dimensional normalized attribution map.
        """
        # Shared with SpectroAudioDepictor via compute_attribution (see cabrnet.core.audio.
        # attribution): the raw per-channel mel-space attribution is post-processed exactly
        # once there (collapses the channel axis, blurs, resizes, normalizes) into the final
        # 2D (n_mels, T) importance map. forward() must NOT post_process again -- a second
        # call would run the axis-0 collapse on the already-2D map, averaging away the
        # frequency axis and producing horizontal-stripe artifacts.
        return compute_attribution(
            model=self.model,
            algorithm=self.attribution_method,
            complex_stft=complex_stft,
            proto_idx=proto_idx,
            device=device,
            augmentor=self.brown_noise_augmentor,
            transform=self.transform,
            location=location,
            attribution_params=self.attribution_params,
        )

    @staticmethod
    def build_from_config(
        config: Path | dict[str, Any],
        model: CaBRNet,
        dataset_config: dict[str, Any],
    ) -> SpectrogramDepictor:
        """Builds a spectrogram depictor from visualization and dataset configs.

        Args:
            config (Path | dict[str, Any]): Visualization configuration.
            model (CaBRNet): Model whose prototypes are depicted.
            dataset_config (dict[str, Any]): Dataset configuration.

        Returns:
            Configured spectrogram depictor.
        """
        if "projection_set" not in dataset_config:
            raise ValueError("Dataset config must contain 'projection_set' section.")

        # Build SpectroConfig from dataset params
        datasets, _ = DatasetManager.get_datasets_and_indices(dataset_config)
        dataset = datasets["projection_set"]["raw_dataset"]
        if not isinstance(dataset, LabeledSpectroDataset):
            raise ValueError("Dataset should be a spectrogram dataset")
        spectro_config: SpectroConfig = dataset.spectro_config

        if isinstance(config, Path):
            logger.info(f"Loading spectrogram depictor from {config}.")
            config_dict = load_config(config)
        else:
            config_dict = config

        # Sanity checks on mandatory fields
        check_mandatory_fields(
            config_dict=config_dict,
            mandatory_fields=["attribution", "view"],
            location="spectrogram depictor configuration",
        )

        # Attribution method
        attribution_method = config_dict["attribution"]["type"]
        if attribution_method not in SpectrogramDepictor.SUPPORTED_ATTRIBUTION_METHODS:
            raise NotImplementedError(f"Unknown attribution method {attribution_method}")
        attribution_params = config_dict["attribution"].get("params", {})

        # Viewing function
        view_config = config_dict["view"]
        if view_config["type"] in SUPPORTED_VIEWING_FUNCTIONS:
            view_fn = SUPPORTED_VIEWING_FUNCTIONS[view_config["type"]]
        else:
            raise NotImplementedError(f"Unknown viewing function {view_config['type']}")
        view_params = view_config.get("params")

        # Pull the transforms straight from the projection_set config (single source of truth),
        # selecting named stages so preprocessing matches training exactly:
        #  - feature_transform: the featurization fed to the model for attribution
        #    (SpectrogramImage -> UnsqueezeChannel -> Normalize), minus the batch bookkeeping.
        #  - spectro_to_img: the magnitude-only display transform (just SpectrogramImage).
        feature_transform, spectro_to_img = get_spectrogram_depiction_transforms(dataset_config)

        return SpectrogramDepictor(
            model=model,
            attribution_method=cast(AttributionMethod, attribution_method),
            view_fn=view_fn,
            spectro_config=spectro_config,
            spectro_to_img=spectro_to_img,
            attribution_params=attribution_params,
            view_params=view_params,
            config_file=config if isinstance(config, Path) else None,
            feature_transform=feature_transform,
        )


class SpectroAudioDepictor(ProtoDepictor):
    """Explains the classification of an audio sample using spectrogram-filtering.

    It's the same algorithm in spirit as the ``SpectrogramDepictor``, except that the audio is regenerated using the
    amplitude and phase of the true spectrogram, modulated by the attribution scores.

    Attributes:
        model: Model whose prototypes are visualized.
        attribution_method: Method used to compute prototype attributions.
        spectro_config: STFT configuration of the source dataset.
    """

    SUPPORTED_ATTRIBUTION_METHODS: tuple[str, ...] = get_args(AttributionMethod)

    @property
    def extension(self) -> str:
        """Returns the audio file extension.

        Returns:
            WAV extension.
        """
        return "wav"

    def __init__(
        self,
        model: CaBRNet,
        attribution_method: AttributionMethod,
        spectro_config: SpectroConfig,
        spectro_to_img: SpectrogramImage,
        attribution_params: dict[str, Any],
        audio_params: dict[str, Any],
        config_file: Path | None = None,
        feature_transform: nn.Module | None = None,
        *args,
        **kwargs,
    ) -> None:
        """Initializes an audio depictor for complex-STFT inputs.

        Args:
            model (CaBRNet): Model whose prototype is depicted.
            attribution_method (AttributionMethod): Attribution algorithm.
            spectro_config (SpectroConfig): Source STFT configuration.
            spectro_to_img (SpectrogramImage): Transform used for feature construction.
            attribution_params (dict[str, Any]): Attribution algorithm parameters.
            audio_params (dict[str, Any]): Audio reconstruction parameters.
            config_file (Path | None, optional): Visualization configuration path. Default: None.
            feature_transform (Module | None, optional): Model-input transform. Default: None.
        """
        if attribution_params is None:
            raise ValueError("attribution_params must be provided.")

        super().__init__(*args, **kwargs)
        self.attribution_method = attribution_method
        self.attribution_params = attribution_params
        self.audio_params = audio_params
        self.config_file = config_file
        self.spectro_config = spectro_config
        self.transform: nn.Module = (
            feature_transform
            if feature_transform is not None
            else torch.nn.Sequential(spectro_to_img, UnsqueezeChannel(size=3))
        )

        if spectro_config.width is None:
            raise ValueError("Spectrogram audio depiction requires a fixed spectrogram width.")
        self.brown_noise_augmentor = ColoredNoiseAugmentor(
            n_fft=spectro_config.n_fft,
            width=spectro_config.width,
            hop_length=spectro_config.hop_length,
            color=attribution_params.pop("color", "brown"),
            num_samples=attribution_params.pop("num_samples", 16),
            noise_ratio=attribution_params.pop("noise_ratio", 0.1),
            bank_size=attribution_params.pop("bank_size", 256),
            include_identity=attribution_params.pop("include_identity", False),
        )

        self.model = model
        if self.attribution_method == "prp":
            logger.info("Canonizing model for PRP")
            self.model = get_cabrnet_lrp_composite_model(
                model=model,
                set_bias_to_zero=True,
                stability_factor=self.attribution_params.get("stability_factor", 1e-6),
                use_zbeta=True,
            )

    def forward(
        self,
        complex_stft: Tensor,
        proto_idx: int,
        device: torch.device,
        location: tuple[int, int] | str | None = None,
    ) -> Tensor:
        """Reconstructs audio for one prototype attribution.

        Args:
            complex_stft (Tensor): Complex STFT to attribute.
            proto_idx (int): Prototype to attribute.
            device (torch.device): Device used for attribution.
            location (tuple[int, int] | str | None, optional): Requested prototype location. Default: None.

        Returns:
            Reconstructed mono waveform.
        """
        attribution = compute_attribution(
            model=self.model,
            algorithm=cast(AttributionMethod, self.attribution_method),
            complex_stft=complex_stft,
            proto_idx=proto_idx,
            device=device,
            augmentor=self.brown_noise_augmentor,
            transform=self.transform,
            location=location,
            attribution_params=self.attribution_params,
        )
        waveform = attribution_to_audio(
            attribution=attribution,
            complex_stft=complex_stft.detach().cpu(),
            spectro_config=self.spectro_config,
            **self.audio_params,
        )
        return torch.as_tensor(waveform, dtype=torch.float32).unsqueeze(0)

    def save(
        self,
        raw_input: Tensor,
        folder: Path,
        filename: str,
        proto_idx: int,
        device: torch.device,
        location: tuple[int, int] | str | None = None,
    ) -> Path:
        """Saves reconstructed prototype audio as a WAV file.

        Args:
            raw_input (Tensor): Complex STFT to attribute.
            folder (Path): Destination directory.
            filename (str): Output basename.
            proto_idx (int): Prototype to attribute.
            device (torch.device): Device used for attribution.
            location (tuple[int, int] | str | None, optional): Requested prototype location. Default: None.

        Returns:
            Path to the saved waveform.
        """
        waveform = self.forward(raw_input, proto_idx, device, location)
        folder.mkdir(parents=True, exist_ok=True)
        output_path = folder / f"{filename}.{self.extension}"
        torchaudio.save(str(output_path), waveform, sample_rate=self.spectro_config.sample_rate)
        return output_path

    @staticmethod
    def build_from_config(
        config: Path | dict[str, Any],
        model: CaBRNet,
        dataset_config: dict[str, Any],
    ) -> "SpectroAudioDepictor":
        """Builds an audio depictor from visualization and dataset configs.

        Args:
            config (Path | dict[str, Any]): Visualization configuration.
            model (CaBRNet): Model whose prototypes are depicted.
            dataset_config (dict[str, Any]): Dataset configuration.

        Returns:
            Configured audio depictor.
        """
        if "projection_set" not in dataset_config:
            raise ValueError("Dataset config must contain 'projection_set' section.")
        datasets, _ = DatasetManager.get_datasets_and_indices(dataset_config)
        dataset = datasets["projection_set"]["raw_dataset"]
        if not isinstance(dataset, LabeledSpectroDataset):
            raise ValueError("Dataset should be a spectrogram dataset")

        config_dict = load_config(config) if isinstance(config, Path) else config
        check_mandatory_fields(
            config_dict=config_dict,
            mandatory_fields=["attribution"],
            location="spectrogram audio depictor configuration",
        )
        attribution_method = config_dict["attribution"]["type"]
        if attribution_method not in SpectroAudioDepictor.SUPPORTED_ATTRIBUTION_METHODS:
            raise NotImplementedError(f"Unknown attribution method {attribution_method}")

        feature_transform, spectro_to_img = get_spectrogram_depiction_transforms(dataset_config)

        return SpectroAudioDepictor(
            model=model,
            attribution_method=cast(AttributionMethod, attribution_method),
            spectro_config=dataset.spectro_config,
            spectro_to_img=spectro_to_img,
            attribution_params=config_dict["attribution"].get("params", {}),
            audio_params=config_dict.get("audio", {}).get("params", {}),
            config_file=config if isinstance(config, Path) else None,
            feature_transform=feature_transform,
        )
