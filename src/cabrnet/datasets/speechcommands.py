from pathlib import Path

import torch
from torchaudio.datasets import SPEECHCOMMANDS

from cabrnet.core.audio.datasets import LabeledSpectroDataset


class SpeechCommandsSpectroDataset(LabeledSpectroDataset, SPEECHCOMMANDS):
    """Speech Commands dataset represented as fixed-length spectrograms."""

    def __init__(
        self,
        root: Path | str,
        subset: str,
        *,
        n_fft: int,
        hop_time: float,
        width: int,
        window: "str" = "hann_window",
        padding: bool = False,
        transform: torch.nn.Module | None = None,
    ):
        """Initializes the downloaded Speech Commands dataset.

        Args:
            root (Path | str): Dataset root directory.
            subset (str): Speech Commands split.
            n_fft (int): STFT FFT size.
            hop_time (float): STFT hop duration in seconds.
            width (int): Expected spectrogram width.
            window (str, optional): STFT window factory. Default: hann_window.
            padding (bool, optional): Whether spectrograms may be padded. Default: False.
            transform (Module | None, optional): Sample transform. Default: None.
        """
        root = Path(root)
        root_audio = root / "audio"
        root_audio.mkdir(exist_ok=True)
        SPEECHCOMMANDS.__init__(self, root=root_audio, subset=subset, download=True)
        self.classname_to_label = {}
        self.max_length = 16_000
        all_classes = {self.get_metadata(i)[2] for i in range(len(self))}
        all_classes = sorted(all_classes)
        self.classname_to_label = {classname: i for i, classname in enumerate(all_classes)}
        self._classes = list(self.classname_to_label)

        self._root = Path(root)
        LabeledSpectroDataset.__init__(
            self,
            sample_rate=16_000,
            n_fft=n_fft,
            hop_time=hop_time,
            total_length=16_000,
            width=width,
            window=window,
            padding=padding,
            transform=transform,
        )

    def __len__(self):
        """Returns the number of samples in the selected split.

        Returns:
            Number of samples.
        """
        return SPEECHCOMMANDS.__len__(self)

    def get_class(self, idx: int):
        """Returns the numeric label for one sample.

        Args:
            idx (int): Sample index.

        Returns:
            Numeric speech-command label.
        """
        _, _, classname, _, _ = SPEECHCOMMANDS.get_metadata(self, idx)
        return self.classname_to_label[classname]

    @property
    def classes(self):
        """Returns the available speech-command names.

        Returns:
            Ordered class names.
        """
        return self.classes

    def num_classes(self):
        """Returns the number of speech-command classes.

        Returns:
            Number of classes.
        """
        return len(self._classes)

    def get_identifier(self, idx: int):
        """Returns a stable identifier for one sample.

        Args:
            idx (int): Sample index.

        Returns:
            File-derived sample identifier.
        """
        audio_path, _, _, _, _ = SPEECHCOMMANDS.get_metadata(self, idx)
        return Path(audio_path).parts[-2] + "_" + Path(audio_path).stem

    def get_audio(self, idx: int):
        """Loads and pads one waveform to the fixed sample length.

        Args:
            idx (int): Sample index.

        Returns:
            Padded mono waveform.
        """
        sound, _sample_rate, _, _, _ = SPEECHCOMMANDS.__getitem__(self, idx)
        assert sound.ndim == 2
        assert sound.shape[1] <= self.max_length
        padded_sound = torch.zeros(1, self.max_length)
        padded_sound[:, : len(sound[0])] = sound[0]
        return padded_sound

    @property
    def root_path(self):
        """Returns the dataset root directory.

        Returns:
            Root directory.
        """
        return self._root
