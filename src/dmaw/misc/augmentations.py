import os
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from uuid import uuid4

import librosa
import numpy as np
import scipy
import soundfile as sf
from numpy.typing import DTypeLike
from pydub import AudioSegment


class Augmentation(ABC):
    @abstractmethod
    def __call__(self, signal: np.ndarray, rate: int) -> np.ndarray: ...

    @abstractmethod
    def __str__(self) -> str: ...


class Sequential(Augmentation):
    def __init__(self, augmentations: list[Augmentation]):
        self.augmentations = augmentations

    def __call__(self, signal: np.ndarray, rate: int) -> np.ndarray:
        aug_signal = signal.copy()
        for aug in self.augmentations:
            aug_signal = aug(aug_signal, rate)
        return aug_signal

    def __str__(self) -> str:
        return "+".join(map(str, self.augmentations))


class ClosedLoop(Augmentation):
    def __call__(self, signal: np.ndarray, _: int) -> np.ndarray:
        return signal.copy()

    def __str__(self) -> str:
        return "closed-loop"


class Resampling(Augmentation):
    def __init__(self, target_rate: int):
        self.target_rate = target_rate

    def __call__(self, signal: np.ndarray, rate: int) -> np.ndarray:
        signal_resampled = librosa.resample(
            signal, orig_sr=rate, target_sr=self.target_rate, res_type="fft"
        )
        return librosa.resample(
            signal_resampled, orig_sr=self.target_rate, target_sr=rate, res_type="fft"
        )

    def __str__(self):
        return f"resampling<{self.target_rate}>"


class Requantization(Augmentation):
    def __init__(self, target_type: DTypeLike):
        self.target_type = target_type

    def __call__(self, signal: np.ndarray, rate: int) -> np.ndarray:
        original_type = signal.dtype
        return signal.astype(self.target_type).astype(original_type)

    def __str__(self) -> str:
        return f"requantization<{np.dtype(self.target_type).name}>"


class Scaling(Augmentation):
    def __init__(self, k: float):
        self.k = k

    def __call__(self, signal: np.ndarray, rate: int) -> np.ndarray:
        return signal * self.k

    def __str__(self) -> str:
        return f"scaling<{self.k}>"


class Noise(Augmentation):
    def __init__(self, power: int):
        self.power = power

    def __call__(self, signal: np.ndarray, rate: int) -> np.ndarray:
        x_watts = signal**2
        target_snr_db = self.power
        sig_avg_watts = np.mean(x_watts)
        sig_avg_db = 10 * np.log10(sig_avg_watts)
        noise_avg_db = sig_avg_db - target_snr_db
        noise_avg_watts = 10 ** (noise_avg_db / 10)
        mean_noise = 0
        noise_volts = np.random.normal(
            mean_noise, np.sqrt(noise_avg_watts), len(x_watts)
        )
        return signal + noise_volts

    def __str__(self):
        return f"noise<{self.power}>"


class Mpeg(Augmentation):
    def __init__(
        self, bitrate: int, tmp_folder: Path = Path("/tmp"), cleanup: bool = True
    ):
        self.bitrate = bitrate
        self.tmp_folder = tmp_folder
        self.cleanup = cleanup

    def __call__(self, signal: np.ndarray, rate: int) -> np.ndarray:
        tmp_filename = uuid4().hex
        tmp_orig_path = self.tmp_folder / f"{tmp_filename}.flac"
        tmp_mpeg_path = self.tmp_folder / f"{tmp_filename}.mp3"
        tmp_log_path = self.tmp_folder / f"{tmp_filename}.log"
        sf.write(tmp_orig_path, signal, rate, format="flac", subtype="PCM_24")
        with tmp_log_path.open("w") as f:
            rs = subprocess.run(
                [
                    "ffmpeg",
                    "-i",
                    str(tmp_orig_path),
                    "-codec:a",
                    "libmp3lame",
                    "-b:a",
                    f"{self.bitrate}k",
                    str(tmp_mpeg_path),
                    "-y",  # overwrite if output already exists
                ],
                stdout=f,
                stderr=f,
            )
            mpeg_signal, _ = librosa.load(tmp_mpeg_path, sr=rate)

            if self.cleanup and rs.returncode == 0:
                os.remove(tmp_orig_path)
                os.remove(tmp_mpeg_path)
                os.remove(tmp_log_path)

        return mpeg_signal

    def __str__(self) -> str:
        return f"mpeg<{self.bitrate}>"


class Filter(Augmentation):
    def __init__(
        self, type: str, freq_1: int, freq_2: int | None = None, order: int = 5
    ):
        self.freq_1 = freq_1
        self.freq_2 = freq_2
        self.type = type
        self.order = order

    def __call__(self, signal: np.ndarray, rate: int) -> np.ndarray:
        freq: int | tuple[int, int]
        if self.type == "bandpass":
            if self.freq_2 is None:
                raise ValueError("freq_2 is required for a bandpass filter")
            freq = (self.freq_1, self.freq_2)
        else:
            freq = self.freq_1
        sos = scipy.signal.butter(self.order, freq, self.type, fs=rate, output="sos")
        filtered_data = scipy.signal.sosfiltfilt(sos, signal)
        return filtered_data

    def __str__(self):
        if self.type == "bandpass":
            return f"bandpass-filter<{self.freq_1} - {self.freq_2}>"
        elif self.type == "lowpass":
            return f"lowpass-filter<{self.freq_1}>"
        elif self.type == "highpass":
            return f"highpass-filter<{self.freq_1}>"


class Echo(Augmentation):
    def __init__(self, delay: float):
        self.delay = delay

    def __call__(self, signal: np.ndarray, rate: int) -> np.ndarray:
        res = np.zeros(len(signal))
        output_delay = self.delay * rate

        for count, e in enumerate(signal):
            res[count] = e + signal[count - int(output_delay)]
        return res

    def __str__(self):
        return f"echo<{self.delay}>"


class Aac(Augmentation):
    def __init__(
        self, bitrate: int, tmp_folder: Path = Path("/tmp"), cleanup: bool = True
    ):
        self.bitrate = bitrate
        self.tmp_folder = tmp_folder
        self.cleanup = cleanup

    def __call__(self, signal: np.ndarray, rate: int) -> np.ndarray:
        tmp_filename = uuid4().hex
        tmp_orig_path = self.tmp_folder / f"{tmp_filename}.flac"
        tmp_m4a_path = self.tmp_folder / f"{tmp_filename}.m4a"
        tmp_log_path = self.tmp_folder / f"{tmp_filename}.log"
        sf.write(tmp_orig_path, signal, rate, format="flac", subtype="PCM_24")
        with tmp_log_path.open("w") as f:
            rs = subprocess.run(
                [
                    "ffmpeg",
                    "-i",
                    str(tmp_orig_path),
                    "-codec:a",
                    "libfdk_aac",
                    "-b:a",
                    f"{self.bitrate}k",
                    str(tmp_m4a_path),
                    "-y",  # overwrite if output already exists
                ],
                stdout=f,
                stderr=f,
            )
            aac_signal, _ = librosa.load(tmp_m4a_path, sr=rate)

            if self.cleanup and rs.returncode == 0:
                os.remove(tmp_orig_path)
                os.remove(tmp_m4a_path)
                os.remove(tmp_log_path)

        return aac_signal

    def __str__(self) -> str:
        return f"aac<{self.bitrate}>"


class Speed(Augmentation):
    def __init__(self, k: float, tmp_folder: Path = Path("/tmp"), cleanup: bool = True):
        self.k = k
        self.tmp_folder = tmp_folder
        self.cleanup = cleanup

    def __call__(self, signal: np.ndarray, rate: int) -> np.ndarray:
        tmp_filename = uuid4().hex
        tmp_orig_path = self.tmp_folder / f"{tmp_filename}.flac"
        tmp_speed_path = self.tmp_folder / f"{tmp_filename}.wav"
        sf.write(tmp_orig_path, signal, rate, format="flac", subtype="PCM_24")
        audio = AudioSegment.from_file(str(tmp_orig_path), format="flac")
        sound_with_altered_frame_rate = audio._spawn(
            audio.raw_data, overrides={"frame_rate": int(audio.frame_rate * self.k)}
        )
        audio_speed = sound_with_altered_frame_rate.set_frame_rate(audio.frame_rate)
        audio_speed.export(str(tmp_speed_path))
        speeded_signal, _ = librosa.load(str(tmp_speed_path), sr=rate)

        if self.cleanup:
            os.remove(tmp_orig_path)
            os.remove(tmp_speed_path)

        return speeded_signal

    def __str__(self) -> str:
        return f"speed<{self.k}>"


class Boost(Augmentation):
    def __init__(self, k: float, tmp_folder: Path = Path("/tmp"), cleanup: bool = True):
        self.k = k
        self.tmp_folder = tmp_folder
        self.cleanup = cleanup

    def __call__(self, signal: np.ndarray, rate: int) -> np.ndarray:
        tmp_filename = uuid4().hex
        tmp_orig_path = self.tmp_folder / f"{tmp_filename}.flac"
        tmp_boost_path = self.tmp_folder / f"{tmp_filename}.wav"
        sf.write(tmp_orig_path, signal, rate, format="flac", subtype="PCM_24")
        audio = AudioSegment.from_file(str(tmp_orig_path), format="flac")
        audio_boost = audio + self.k
        audio_boost.export(str(tmp_boost_path))
        boosted_audio, _ = librosa.load(str(tmp_boost_path), sr=rate)

        if self.cleanup:
            os.remove(tmp_orig_path)
            os.remove(tmp_boost_path)

        return boosted_audio

    def __str__(self) -> str:
        return f"boost<{self.k}>"
