from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Sequence
import contextlib
import functools
import math
from typing import Optional

import torch
import torch.nn as nn
import torchaudio


def _power_mel_db(
    spec_real_imag: torch.Tensor,
    mel_fb: torch.Tensor,
    inv_window_energy: torch.Tensor,
    multiplier: float,
    amin: float,
    db_multiplier: float,
    top_db: Optional[float],
) -> torch.Tensor:
    # |X / sqrt(sum w^2)|^2 == (re^2 + im^2) / sum w^2, without complex abs/pow passes.
    power = spec_real_imag.square().sum(-1) * inv_window_energy
    mel = torch.matmul(power.transpose(-1, -2), mel_fb).transpose(-1, -2)
    return torchaudio.functional.amplitude_to_DB(
        mel, multiplier, amin, db_multiplier, top_db
    )


@functools.lru_cache(maxsize=1)
def _compiled_power_mel_db() -> Callable[..., torch.Tensor]:
    # Module-level so checkpoints/deepcopy never retain a compiled closure.
    return torch.compile(_power_mel_db)


def _deltas(
    spec: torch.Tensor, win_length: int, period: Optional[float] = None
) -> torch.Tensor:
    """torchaudio.functional.compute_deltas (replicate padding) as FP32 elementwise ops.

    compute_deltas is a conv1d, which autocast runs in BF16 and cuDNN in TF32; the
    shifted differences keep full FP32 precision under any autocast setting.
    With `period`, each difference is wrapped into [-period/2, period/2) first, so
    a circular quantity such as phase has no jump at the wrap point.
    """
    n = (win_length - 1) // 2
    denom = n * (n + 1) * (2 * n + 1) / 3
    length = spec.shape[-1]
    padded = torch.cat(
        [
            spec[..., :1].expand(*spec.shape[:-1], n),
            spec,
            spec[..., -1:].expand(*spec.shape[:-1], n),
        ],
        dim=-1,
    )
    delta = None
    for k in range(1, n + 1):
        difference = (
            padded[..., n + k : n + k + length] - padded[..., n - k : n - k + length]
        )
        if period is not None:
            difference = difference - period * torch.floor(difference / period + 0.5)
        term = k * difference
        delta = term if delta is None else delta + term
    return delta / denom


def _complex_log_radius(
    real: torch.Tensor, imag: torch.Tensor, dynamic_range_db: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the log-compressed radius in [0, 1] and the clamped linear magnitude."""
    magnitude = torch.hypot(real, imag)
    eps = torch.finfo(magnitude.dtype).eps
    reference = magnitude.amax(dim=(-2, -1), keepdim=True)
    relative_magnitude = magnitude / reference.clamp_min(eps)
    floor_ratio = 10.0 ** (-dynamic_range_db / 20.0)
    log_magnitude_db = 20.0 * torch.log10(relative_magnitude.clamp_min(floor_ratio))
    log_radius = ((log_magnitude_db + dynamic_range_db) / dynamic_range_db).clamp(
        0.0, 1.0
    )
    log_radius = torch.where(reference > eps, log_radius, torch.zeros_like(log_radius))
    return log_radius, magnitude.clamp_min(eps)


def _complex_log_polar(
    complex_mel_real_imag: torch.Tensor, dynamic_range_db: float
) -> torch.Tensor:
    """Log-compress the radius of a complex mel spectrogram and keep its phase.

    Input [B, F, T, 2] (real/imaginary parts); output [B, 2, F, T]. Real-valued
    arithmetic so the same function can be compiled.
    """
    real, imag = complex_mel_real_imag.unbind(-1)
    log_radius, safe_magnitude = _complex_log_radius(real, imag, dynamic_range_db)
    return torch.stack(
        [real / safe_magnitude * log_radius, imag / safe_magnitude * log_radius],
        dim=1,
    )


def _complex_mel_features(
    complex_mel_real_imag: torch.Tensor,
    dynamic_range_db: float,
    add_delta: bool,
    add_delta_delta: bool,
    delta_win_length: int,
) -> torch.Tensor:
    spec = _complex_log_polar(complex_mel_real_imag, dynamic_range_db)
    return _append_deltas(spec, add_delta, add_delta_delta, delta_win_length)


@functools.lru_cache(maxsize=1)
def _compiled_complex_mel_features() -> Callable[..., torch.Tensor]:
    return torch.compile(_complex_mel_features)


def _append_deltas(
    spec: torch.Tensor, add_delta: bool, add_delta_delta: bool, win_length: int
) -> torch.Tensor:
    if not add_delta and not add_delta_delta:
        return spec
    delta = _deltas(spec, win_length)
    channels = [spec]
    if add_delta:
        channels.append(delta)
    if add_delta_delta:
        channels.append(_deltas(delta, win_length))
    return torch.cat(channels, dim=1)


# Input channels selectable with Spectrogram(channels=[...]): name -> channel count.
# Each name may take a `_delta` or `_delta2` suffix (first/second time derivative).
SPECTROGRAM_CHANNELS = {
    # Power mel spectrogram in dB (the classic log-mel).
    "log_mel": 1,
    # Complex mel with log-compressed radius and preserved phase: real, imaginary.
    "complex_mel": 2,
    # Log-compressed radius of the complex mel, in [0, 1].
    "complex_mel_magnitude": 1,
    # Phase of the complex mel / pi, in [-1, 1]; zero where the radius is floored.
    "complex_mel_phase": 1,
}
_DELTA_SUFFIXES = (("_delta2", 2), ("_delta", 1))


def parse_spectrogram_channel(name: str) -> tuple[str, int]:
    """Split a channel name into (base feature, derivative order)."""
    for suffix, order in _DELTA_SUFFIXES:
        if name.endswith(suffix) and name[: -len(suffix)] in SPECTROGRAM_CHANNELS:
            return name[: -len(suffix)], order
    if name in SPECTROGRAM_CHANNELS:
        return name, 0
    choices = ", ".join(SPECTROGRAM_CHANNELS)
    raise ValueError(
        f"Unknown spectrogram channel {name!r}; use one of {choices}, "
        "optionally with a _delta or _delta2 suffix"
    )


def _spectral_channels(
    mel_real: Optional[torch.Tensor],
    mel_imag: Optional[torch.Tensor],
    mel_power: Optional[torch.Tensor],
    plan: tuple[tuple[str, int], ...],
    dynamic_range_db: float,
    delta_win_length: int,
    amin: float,
) -> torch.Tensor:
    """Build the requested channels [B, C, F, T] from mel projections [B, F, T]."""
    base: dict[str, torch.Tensor] = {}
    if mel_power is not None:
        # torchaudio AmplitudeToDB(stype="power", top_db=None) with reference 1.
        base["log_mel"] = (10.0 * torch.log10(mel_power.clamp_min(amin))).unsqueeze(1)
    if mel_real is not None:
        log_radius, safe_magnitude = _complex_log_radius(
            mel_real, mel_imag, dynamic_range_db
        )
        base["complex_mel"] = torch.stack(
            [
                mel_real / safe_magnitude * log_radius,
                mel_imag / safe_magnitude * log_radius,
            ],
            dim=1,
        )
        base["complex_mel_magnitude"] = log_radius.unsqueeze(1)
        phase = torch.atan2(mel_imag, mel_real) / math.pi
        base["complex_mel_phase"] = torch.where(
            log_radius > 0, phase, torch.zeros_like(phase)
        ).unsqueeze(1)

    derived: dict[tuple[str, int], torch.Tensor] = {}

    def channel(name: str, order: int) -> torch.Tensor:
        if order == 0:
            return base[name]
        if (name, order) not in derived:
            # Phase is circular only before differentiation.
            period = 2.0 if name == "complex_mel_phase" and order == 1 else None
            derived[(name, order)] = _deltas(
                channel(name, order - 1), delta_win_length, period
            )
        return derived[(name, order)]

    return torch.cat([channel(name, order) for name, order in plan], dim=1)


@functools.lru_cache(maxsize=1)
def _compiled_spectral_channels() -> Callable[..., torch.Tensor]:
    return torch.compile(_spectral_channels)


@contextlib.contextmanager
def _ieee_fp32_matmul(device_type: str) -> Iterator[None]:
    """Full FP32 matmuls: no autocast and no TF32, whatever the training settings."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        with torch.autocast(device_type=device_type, enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(previous)


class Spectrogram(nn.Module):
    """
    Mel-frequency audio representation with optional temporal derivatives.

    Args:
        sample_rate (int): Sample rate of the audio.
        n_fft (int): Size of FFT.
        win_length (Optional[int]): Window length. Defaults to n_fft.
        win_length_ms (Optional[float]): Window length in milliseconds. Overrides win_length if provided.
        hop_length (Optional[int]): Hop length. Defaults to win_length // 2.
        hop_length_ms (Optional[float]): Hop length in milliseconds. Overrides hop_length if provided.
        n_mels (int): Number of mel filterbanks.
        f_min (float): Minimum frequency.
        f_max (Optional[float]): Maximum frequency.
        power (float): Power of the magnitude.
        representation (str): ``log_mel`` or phase-aware ``complex_mel``.
        complex_log_dynamic_range_db (float): Retained complex-mel log range.
        add_delta (bool): Append one temporal derivative per base channel.
        add_delta_delta (bool): Append a second derivative per base channel.
        delta_win_length (int): Odd regression window used for derivatives.
        fused_log_mel (bool): Compile the post-STFT feature math during training;
            same values up to float rounding. For ``log_mel`` (power 2), log-mel power
            comes from the STFT's real/imaginary parts in one fused kernel. For
            ``complex_mel``, the log-polar compression and any deltas are fused.
            With ``channels``, all channel math after the mel projections is fused.
        channels (Optional[Sequence[str]]): Explicit input channels, in order, from
            SPECTROGRAM_CHANNELS (log_mel, complex_mel, complex_mel_magnitude,
            complex_mel_phase), each optionally suffixed with _delta or _delta2,
            e.g. [complex_mel, complex_mel_delta2] or [log_mel, log_mel_delta].
            Replaces representation/add_delta/add_delta_delta. All channels share
            one STFT; the mel projections run in full FP32 (no autocast, no TF32).

    Deltas are computed in FP32 even under autocast.
    """

    def __init__(
        self,
        sample_rate: int = 32000,
        n_fft: int = 4096,
        win_length: Optional[int] = None,
        win_length_ms: Optional[float] = None,
        hop_length: Optional[int] = None,
        hop_length_ms: Optional[float] = None,
        n_mels: int = 128,
        f_min: float = 0.0,
        f_max: Optional[float] = None,
        power: float = 2.0,
        representation: str = "log_mel",
        complex_log_dynamic_range_db: float = 80.0,
        add_delta: bool = False,
        add_delta_delta: bool = False,
        delta_win_length: int = 5,
        fused_log_mel: bool = False,
        channels: Optional[Sequence[str]] = None,
    ):
        super().__init__()

        if win_length is None:
            if win_length_ms is None:
                win_length = n_fft
            else:
                win_length = int(sample_rate * win_length_ms / 1000)

        if hop_length is None:
            if hop_length_ms is None:
                hop_length = win_length // 2
            else:
                hop_length = int(sample_rate * hop_length_ms / 1000)

        representation = representation.strip().lower().replace("-", "_")
        if representation not in {"log_mel", "complex_mel"}:
            raise ValueError(
                "representation must be 'log_mel' or 'complex_mel', "
                f"got {representation!r}"
            )
        if complex_log_dynamic_range_db <= 0.0:
            raise ValueError(
                "complex_log_dynamic_range_db must be positive, "
                f"got {complex_log_dynamic_range_db}"
            )
        if delta_win_length < 3 or delta_win_length % 2 == 0:
            raise ValueError(
                f"delta_win_length must be an odd integer >= 3, got {delta_win_length}"
            )

        self.channels: Optional[tuple[str, ...]] = None
        self.channel_plan: tuple[tuple[str, int], ...] = ()
        if channels is not None:
            if representation != "log_mel" or add_delta or add_delta_delta:
                raise ValueError(
                    "channels replaces representation/add_delta/add_delta_delta; "
                    "leave those at their defaults"
                )
            self.channels = tuple(str(name) for name in channels)
            if not self.channels:
                raise ValueError("channels must name at least one channel")
            if len(set(self.channels)) != len(self.channels):
                raise ValueError(f"channels must be unique, got {list(self.channels)}")
            self.channel_plan = tuple(
                parse_spectrogram_channel(name) for name in self.channels
            )
            if power != 2.0 and any(base == "log_mel" for base, _ in self.channel_plan):
                raise ValueError("log_mel channels use the power spectrum (power=2)")
            representation = "channels"

        if fused_log_mel and representation == "log_mel" and power != 2.0:
            raise ValueError(
                "fused_log_mel with representation='log_mel' requires power=2"
            )
        self.fused_log_mel = bool(fused_log_mel)
        self.representation = representation
        self.complex_log_dynamic_range_db = float(complex_log_dynamic_range_db)
        self.add_delta = bool(add_delta)
        self.add_delta_delta = bool(add_delta_delta)
        self.delta_win_length = int(delta_win_length)
        if self.channels is not None:
            self.channel_widths = tuple(
                SPECTROGRAM_CHANNELS[base] for base, _ in self.channel_plan
            )
            self.base_output_channels = sum(self.channel_widths)
            self.output_channels = self.base_output_channels
        else:
            self.base_output_channels = 1 if representation == "log_mel" else 2
            derivative_orders = int(self.add_delta) + int(self.add_delta_delta)
            self.output_channels = self.base_output_channels * (1 + derivative_orders)

        if representation == "log_mel":
            self.mel_spec = torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate,
                n_fft=n_fft,
                win_length=win_length,
                hop_length=hop_length,
                n_mels=n_mels,
                f_min=f_min,
                f_max=f_max,
                power=power,
                normalized=True,
            )
            self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()
        else:
            # Keep the historical ``mel_spec`` attribute for sample-rate and
            # hop-length discovery in callbacks and HEAR adapters.
            self.mel_spec = torchaudio.transforms.Spectrogram(
                n_fft=n_fft,
                win_length=win_length,
                hop_length=hop_length,
                power=None,
                normalized=True,
            )
            self.mel_spec.sample_rate = sample_rate
            self.amplitude_to_db = (
                torchaudio.transforms.AmplitudeToDB()
                if self.channels is not None
                else None
            )
            mel_fb = torchaudio.functional.melscale_fbanks(
                n_freqs=n_fft // 2 + 1,
                f_min=f_min,
                f_max=float(sample_rate / 2 if f_max is None else f_max),
                n_mels=n_mels,
                sample_rate=sample_rate,
                norm=None,
                mel_scale="htk",
            )
            self.register_buffer("mel_fb", mel_fb)

    def channel_indices(self, names: Sequence[str]) -> list[int]:
        """Output channel indices of the named `channels` entries, in output order."""
        if self.channels is None:
            raise ValueError("channel_indices requires Spectrogram(channels=[...])")
        offsets = {}
        start = 0
        for name, width in zip(self.channels, self.channel_widths, strict=True):
            offsets[name] = range(start, start + width)
            start += width
        unknown = [name for name in names if name not in offsets]
        if unknown:
            raise ValueError(
                f"Channels {unknown} are not inputs; configured: {list(self.channels)}"
            )
        return [index for name in names for index in offsets[name]]

    @property
    def channel_labels(self) -> list[str]:
        """One label per output channel, for plots and logs."""
        if self.channels is None:
            return [f"channel_{index}" for index in range(self.output_channels)]
        labels = []
        for name, (base, _) in zip(self.channels, self.channel_plan, strict=True):
            if base == "complex_mel":
                labels.extend([f"{name} (real)", f"{name} (imaginary)"])
            else:
                labels.append(name)
        return labels

    def _explicit_channels(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != 1:
            raise ValueError(
                f"channels expects mono waveform input [B, 1, T], got {tuple(x.shape)}"
            )
        bases = {base for base, _ in self.channel_plan}
        needs_power = "log_mel" in bases
        needs_complex = bool(bases - {"log_mel"})
        mel_real = mel_imag = mel_power = None
        with _ieee_fp32_matmul(x.device.type):
            stft = torch.view_as_real(self.mel_spec(x[:, 0].float()))  # [B, F, T, 2]
            if needs_complex:
                # One real matmul for both parts: [B, 2, T, F] @ [F, M].
                mel = torch.matmul(stft.permute(0, 3, 2, 1), self.mel_fb)
                mel_real, mel_imag = mel.transpose(-1, -2).unbind(1)
            if needs_power:
                power = stft.square().sum(-1)
                mel_power = torch.matmul(power.transpose(-1, -2), self.mel_fb)
                mel_power = mel_power.transpose(-1, -2)
        features = (
            _compiled_spectral_channels()
            if self.fused_log_mel and self.training and torch.is_grad_enabled()
            else _spectral_channels
        )
        return features(
            mel_real,
            mel_imag,
            mel_power,
            self.channel_plan,
            self.complex_log_dynamic_range_db,
            self.delta_win_length,
            float(self.amplitude_to_db.amin),
        )

    def _complex_mel(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != 1:
            raise ValueError(
                "complex_mel expects mono waveform input [B, 1, T], "
                f"got {tuple(x.shape)}"
            )

        complex_spec = self.mel_spec(x[:, 0])
        mel_fb = self.mel_fb.to(dtype=complex_spec.dtype)
        complex_mel = torch.matmul(
            complex_spec.transpose(-1, -2),
            mel_fb,
        ).transpose(-1, -2)

        features = (
            _compiled_complex_mel_features()
            if self.fused_log_mel and self.training and torch.is_grad_enabled()
            else _complex_mel_features
        )
        return features(
            torch.view_as_real(complex_mel),
            self.complex_log_dynamic_range_db,
            self.add_delta,
            self.add_delta_delta,
            self.delta_win_length,
        )

    def _fused_log_mel(self, x: torch.Tensor) -> torch.Tensor:
        """Match MelSpectrogram(power=2, normalized=True) + AmplitudeToDB."""
        spectrogram = self.mel_spec.spectrogram
        window = spectrogram.window
        if spectrogram.pad:
            x = nn.functional.pad(x, (spectrogram.pad, spectrogram.pad), "constant")
        stft = torch.stft(
            x.reshape(-1, x.shape[-1]),
            n_fft=spectrogram.n_fft,
            hop_length=spectrogram.hop_length,
            win_length=spectrogram.win_length,
            window=window,
            center=spectrogram.center,
            pad_mode=spectrogram.pad_mode,
            normalized=False,
            onesided=spectrogram.onesided,
            return_complex=True,
        )
        to_db = self.amplitude_to_db
        post = (
            _compiled_power_mel_db()
            if self.training and torch.is_grad_enabled()
            else _power_mel_db
        )
        spec = post(
            torch.view_as_real(stft),
            self.mel_spec.mel_scale.fb,
            window.pow(2.0).sum().reciprocal(),
            to_db.multiplier,
            to_db.amin,
            to_db.db_multiplier,
            to_db.top_db,
        )
        return spec.reshape(x.shape[:-1] + spec.shape[-2:])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x (torch.Tensor): Input waveform [B, C, T] or [B, T].

        Returns:
            torch.Tensor: Mel-frequency features [B, C, F, T].
        """
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3:
            raise ValueError(f"Expected waveform [B, C, T], got {tuple(x.shape)}")

        if self.channels is not None:
            return self._explicit_channels(x)
        if self.representation == "complex_mel":
            # Deltas are part of the (optionally compiled) complex feature function.
            return self._complex_mel(x)
        if self.fused_log_mel:
            spec = self._fused_log_mel(x)
        else:
            spec = self.mel_spec(x)
            spec = self.amplitude_to_db(spec)

        return _append_deltas(
            spec, self.add_delta, self.add_delta_delta, self.delta_win_length
        )
