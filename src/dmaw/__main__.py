import logging
import os
import sys
import time
from argparse import ArgumentParser
from logging import critical, info, warning
from pathlib import Path

import audioread
import librosa
import numpy as np
import soundfile as sf
from bitarray import bitarray
from bitarray.util import ba2hex, hex2ba

from dmaw.algorithms.fsvc.results import FSVCExtractResult
from dmaw.algorithms.neural.model_repository import ModelRepositoryError
from dmaw.algorithms.neural.results import NeuralExtractResult
from dmaw.misc.metrics import EmbedMetrics, ExtractMetrics
from dmaw.results import EmbedResult
from dmaw.settings import Settings
from dmaw.tasks import build_embed_task, build_extract_task, build_neural_tasks

OUTPUT_FORMATS = {
    ".aif": "AIFF",
    ".aiff": "AIFF",
    ".au": "AU",
    ".flac": "FLAC",
    ".mp3": "MP3",
    ".oga": "OGG",
    ".ogg": "OGG",
    ".opus": "OGG",
    ".wav": "WAV",
    ".wave": "WAV",
}


def _output_audio_settings(path: Path, settings: Settings) -> tuple[str, str]:
    """Select an available container and compatible encoding from the suffix."""
    file_format = OUTPUT_FORMATS.get(path.suffix.lower())
    if file_format is None:
        supported = ", ".join(sorted(OUTPUT_FORMATS))
        raise ValueError(
            f"Unsupported output extension '{path.suffix}'. Supported extensions: "
            f"{supported}"
        )
    if file_format not in sf.available_formats():
        raise ValueError(
            f"The installed soundfile/libsndfile does not support {file_format} output"
        )

    subtype = settings.io.subtype
    if path.suffix.lower() == ".opus":
        subtype = "OPUS"
    if not sf.check_format(file_format, subtype):
        subtype = sf.default_subtype(file_format)
    if subtype is None or not sf.check_format(file_format, subtype):
        raise ValueError(
            f"No supported encoding subtype is available for {file_format}"
        )
    return file_format, subtype


def _ensure_output_directory(path: Path) -> None:
    """Create the destination directory when it does not exist."""
    directory = path.parent
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise OSError(
            f"Unable to create output directory '{directory}': {error}"
        ) from error


def load_audio(path: Path, stereo: bool = False) -> tuple[np.ndarray, int]:
    """Load audio and report its source properties, optionally preserving channels.

    Args:
        path: Path to an audio file.
        stereo: Preserve separate channels instead of downmixing to mono.

    Returns:
        Audio and its original sample rate. Audio is channel-first when stereo is
        enabled, and mono otherwise.

    Raises:
        FileNotFoundError: If the input path does not exist.
        ValueError: If the path is not a file or audio cannot be decoded.
    """
    if not path.exists():
        raise FileNotFoundError(f"Input audio file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Input audio path is not a file: {path}")

    try:
        audio, sample_rate = librosa.load(path, sr=None, mono=False)
    except (audioread.NoBackendError, OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"Unable to read audio file '{path}': {error}") from error

    if audio.ndim == 1:
        channel_audio = audio[np.newaxis, :]
    elif audio.ndim == 2:
        channel_audio = audio
    else:
        raise ValueError(f"Unsupported audio shape {audio.shape} in '{path}'")
    channels = channel_audio.shape[0]
    loaded_audio = channel_audio if stereo else librosa.to_mono(channel_audio)

    try:
        audio_format = sf.info(path).format
    except (OSError, RuntimeError, sf.SoundFileRuntimeError):
        audio_format = path.suffix.lstrip(".").upper() or "unknown"

    duration = channel_audio.shape[1] / sample_rate
    info(
        "input audio: %s | format: %s | duration: %.3f s | sample rate: %d Hz | "
        "channels: %d",
        path,
        audio_format,
        duration,
        sample_rate,
        channels,
    )
    return loaded_audio, sample_rate


def _log_saved_audio(path: Path) -> None:
    """Log the audio properties of a file that was just saved."""
    file_info = sf.info(path)
    info(
        "audio file saved: %s | format: %s | duration: %.3f s | sample rate: %d Hz | "
        "channels: %d | subtype: %s",
        path,
        file_info.format,
        file_info.duration,
        file_info.samplerate,
        file_info.channels,
        file_info.subtype,
    )


def _log_embed_metrics(
    result: EmbedResult, channel_number: int | None = None
) -> None:
    """Log audio quality metrics for an embedding result."""
    metrics = EmbedMetrics(result)
    prefix = f"channel {channel_number} " if channel_number is not None else ""
    info(f"{prefix}metric SNR: {metrics.snr():.3f} dB")
    info(f"{prefix}metric PESQ: {metrics.pesq():.3f}")
    info(f"{prefix}metric STOI: {metrics.stoi():.3f}")


def _log_extraction_status(
    result: FSVCExtractResult | NeuralExtractResult,
    confidence: float,
    channel_number: int | None = None,
) -> None:
    """Log the detection status that applies to the extraction backend."""
    prefix = f"channel {channel_number} " if channel_number is not None else ""
    info(f"{prefix}{ExtractMetrics(result).status_line(confidence)}")


def _log_extraction_metrics(
    result: FSVCExtractResult | NeuralExtractResult,
    reference: bitarray | None = None,
    channel_number: int | None = None,
) -> bool:
    """Log an extraction result and optional reference comparison."""
    metrics = ExtractMetrics(result, reference=reference)
    watermark, confidence = metrics.watermark()
    prefix = f"channel {channel_number} " if channel_number is not None else ""
    info(f"{prefix}watermark: 0x{ba2hex(watermark)}")
    info(
        f"{prefix}watermark (ascii): "
        f"'{watermark.tobytes().decode(errors='replace')}'"
    )
    _log_extraction_status(result, confidence, channel_number)

    if reference is None:
        return True

    try:
        ber = metrics.ber(watermark)
    except ValueError as error:
        critical("%s%s", prefix, error)
        return False
    info(f"{prefix}BER: {ber * 100:.2f}%")
    info(f"{prefix}match: {'yes' if ber == 0.0 else 'no'}")
    return True


def _parse_reference(reference: str | None) -> bitarray | None:
    if reference is None:
        return None
    reference_hex = reference[2:] if reference.lower().startswith("0x") else reference
    return hex2ba(reference_hex)


def embed_io(
    settings: Settings,
    input: Path,
    output: Path,
    data: str,
    self_test: bool = False,
    stereo: bool = False,
) -> bool:
    try:
        output_format, output_subtype = _output_audio_settings(output, settings)
        input_audio, sample_rate = load_audio(input, stereo=stereo)
        watermark = hex2ba(data)
        _ensure_output_directory(output)
    except (FileNotFoundError, OSError, ValueError) as error:
        critical(str(error))
        return False

    info(f"watermark to embed: {len(watermark)} bits")
    if self_test and settings.profile_spec.backend == "neural":
        embed_task, extract_task = build_neural_tasks(settings)
    else:
        embed_task = build_embed_task(settings)
        extract_task = build_extract_task(settings) if self_test else None
    if hasattr(embed_task.coder, "device"):
        info(f"PyTorch device: {embed_task.coder.device}")
    info("watermark embed task created")

    input_channels = list(input_audio) if stereo else [input_audio]
    embed_results = []
    watermarked_channels = []
    embed_started = time.perf_counter()
    for channel_audio in input_channels:
        embed_result = embed_task.embed(channel_audio, watermark, sample_rate)
        if embed_result.wm_audio is None:
            raise RuntimeError("Embedding task returned no watermarked audio")
        embed_results.append(embed_result)
        watermarked_channels.append(embed_result.wm_audio)
    embed_elapsed = time.perf_counter() - embed_started
    info(f"audio watermark embed completed in {embed_elapsed:.3f} s")
    watermarked_audio = (
        np.stack(watermarked_channels, axis=1) if stereo else watermarked_channels[0]
    )

    sf.write(
        output,
        watermarked_audio,
        sample_rate,
        format=output_format,
        subtype=output_subtype,
    )
    _log_saved_audio(output)
    for channel_index, embed_result in enumerate(embed_results):
        channel_number = channel_index + 1 if stereo else None
        _log_embed_metrics(embed_result, channel_number=channel_number)

    if self_test and extract_task is not None:
        info("self-test extraction task created")
        extract_started = time.perf_counter()
        extract_results = [
            extract_task.extract(channel_audio, sample_rate)
            for channel_audio in watermarked_channels
        ]
        extract_elapsed = time.perf_counter() - extract_started
        info(
            "audio watermark extraction completed "
            f"in {extract_elapsed:.3f} s (self-test)"
        )
        successful = True
        for channel_index, extract_result in enumerate(extract_results):
            channel_number = channel_index + 1 if stereo else None
            if not _log_extraction_metrics(
                extract_result,
                reference=watermark,
                channel_number=channel_number,
            ):
                successful = False
        if not successful:
            return False

    return True


def extract_io(
    settings: Settings,
    input: Path,
    reference: str | None = None,
    stereo: bool = False,
) -> bool:
    try:
        input_audio, sample_rate = load_audio(input, stereo=stereo)
        reference_bits = _parse_reference(reference)
    except (FileNotFoundError, ValueError) as error:
        critical(str(error))
        return False

    extract_task = build_extract_task(settings)
    if hasattr(extract_task.coder, "device"):
        info(f"PyTorch device: {extract_task.coder.device}")
    info("watermark extract task created")

    input_channels = list(input_audio) if stereo else [input_audio]
    extract_started = time.perf_counter()
    extract_results = [
        extract_task.extract(channel_audio, sample_rate)
        for channel_audio in input_channels
    ]
    extract_elapsed = time.perf_counter() - extract_started
    info(f"audio watermark extraction completed in {extract_elapsed:.3f} s")
    successful = True
    for channel_index, extract_result in enumerate(extract_results):
        channel_number = channel_index + 1 if stereo else None
        if not _log_extraction_metrics(
            extract_result,
            reference=reference_bits,
            channel_number=channel_number,
        ):
            successful = False
    return successful


def main() -> None:
    parser = ArgumentParser()
    task_parser = parser.add_mutually_exclusive_group(required=True)
    task_parser.add_argument("--embed", help="Embed data (hex format) into audio")
    task_parser.add_argument(
        "--extract", action="store_true", help="Extract data from audio"
    )
    parser.add_argument("-i", "--input", type=Path, help="Input audio file path")
    parser.add_argument("-o", "--output", type=Path, help="Output audio file path")
    parser.add_argument(
        "-p",
        "--profile",
        choices=Settings.list_profiles(),
        help="Select an FSVC or neural watermark profile",
    )
    parser.add_argument(
        "--device",
        help=(
            "PyTorch device for neural profiles: auto, cpu, cuda or cuda:N; "
            "ignored for FSVC profiles"
        ),
    )
    parser.add_argument(
        "--model-version",
        help=(
            "Neural model version from the Hugging Face manifest; defaults to latest"
        ),
    )
    parser.add_argument(
        "-r",
        "--reference",
        help="Reference watermark in hexadecimal; extraction reports BER when supplied",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Apply self-test verification after watermark embedding",
    )
    parser.add_argument(
        "--stereo",
        action="store_true",
        help="Process audio channels independently without downmixing",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose mode"
    )

    args = parser.parse_args()
    if args.input is None:
        parser.error("--input is required")
    if args.embed is not None and args.output is None:
        parser.error("--output is required with --embed")
    if args.extract and args.self_test:
        parser.error("--self-test can only be used with --embed")
    if args.embed is not None and args.reference is not None:
        parser.error("--reference can only be used with --extract")

    settings = Settings.from_profile(args.profile) if args.profile else Settings()
    if settings.profile_spec.backend == "neural" and args.device is not None:
        settings.neural.device = args.device
    if settings.profile_spec.backend == "neural" and args.model_version is not None:
        settings.neural.model_version = args.model_version

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)7s |%(asctime)s| %(message)s",
    )

    try:
        if args.embed is not None:
            if args.stereo:
                succeeded = embed_io(
                    settings,
                    args.input,
                    args.output,
                    args.embed,
                    args.self_test,
                    stereo=True,
                )
            else:
                succeeded = embed_io(
                    settings, args.input, args.output, args.embed, args.self_test
                )
        else:
            if args.stereo:
                succeeded = extract_io(
                    settings, args.input, args.reference, stereo=True
                )
            else:
                succeeded = extract_io(settings, args.input, args.reference)
    except ModelRepositoryError as error:
        critical("Unable to load neural model: %s", error)
        return sys.exit(os.EX_UNAVAILABLE)
    except KeyboardInterrupt:
        warning("Operation interrupted by user (Ctrl-C)")
        return sys.exit(130)
    return sys.exit(os.EX_OK if succeeded else os.EX_USAGE)


if __name__ == "__main__":
    main()
