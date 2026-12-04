import numpy as np
from bitarray import bitarray
from numpy.linalg import svd
from numpy.typing import ArrayLike
from reedsolo import ReedSolomonError, RSCodec
from scipy.fftpack import dct, idct

from dmaw.algorithms.base import Coder


class FSVC(Coder[np.ndarray, bitarray]):
    def __init__(
        self,
        segment_size: int,
        g1_inx: int,
        g2_inx: int,
        alpha: float = 3,
        sr: int = 44100,
    ):
        """
        *Frequency Singular Value Coefficient Audio Watermarking*

        Based on [paper](https://ieeexplore.ieee.org/document/9468371) and
        [code](https://github.com/kosta-pmf/audio-watermarking).

        Parameters
        ----------

        segment_size: int
            Size of single DCT block, two neighbor blocks encode 1 bit.
            * Coefficients *[g1_inx, g2_inx)* in DCT blocks used to watermark encoding.
        g1_inx: int
            Index of lowest (including) coefficient (1-band) in DCT block.
        g2_inx: int
            Index of senior (not including) coefficient (1-band) in DCT block.
        alpha: float, optional
            Signal distortion strength.
        sr : int, default = 44100
            Audio sampling rate.
        """
        self.segment_size = segment_size
        self.g1_inx = g1_inx
        self.g2_inx = g2_inx
        self.alpha = alpha
        self.sr = sr

        assert segment_size > 0
        assert sr > 0
        assert self.g1_inx < self.g2_inx

    @property
    def g1_frequency(self) -> float:
        return self.g1_inx * self.sr / self.segment_size / 2

    @property
    def g2_frequency(self) -> float:
        return self.g2_inx * self.sr / self.segment_size / 2

    def _modify_svd_pair(
        self, l1: float, l2: float, watermark_bit: int
    ) -> tuple[float, float]:

        if watermark_bit == 0:
            if l2 == 0 or l1 / l2 > 1 / (1 + self.alpha):
                l1 = (l1 + l2 * (1 + self.alpha)) / (self.alpha**2 + 2 * self.alpha + 2)
                l2 = (1 + self.alpha) * l1

        else:
            if l2 != 0 and l1 / l2 < 1 + self.alpha:
                l2 = (l2 + l1 * (1 + self.alpha)) / (self.alpha**2 + 2 * self.alpha + 2)
                l1 = (1 + self.alpha) * l2
        return l1, l2

    def _embed_bit(
        self, X1: np.ndarray, X2: np.ndarray, low: int, high: int, bit: int
    ) -> tuple[np.ndarray, np.ndarray]:
        X1p = np.expand_dims(X1[low:high], axis=-1)
        X2p = np.expand_dims(X2[low:high], axis=-1)

        u1, s1, v1 = svd(X1p, full_matrices=False)
        u2, s2, v2 = svd(X2p, full_matrices=False)

        l1 = s1[0]
        l2 = s2[0]

        l1p, l2p = self._modify_svd_pair(l1, l2, bit)

        s1p = np.array([l1p])
        s2p = np.array([l2p])

        X1p_em = u1 @ np.diag(s1p) @ v1
        X2p_em = u2 @ np.diag(s2p) @ v2

        X1p_em = np.squeeze(X1p_em)
        X2p_em = np.squeeze(X2p_em)

        X1[low:high] = X1p_em
        X2[low:high] = X2p_em

        return X1, X2

    def embed(self, signal: ArrayLike, data: bitarray) -> np.ndarray:
        """
        Embed data into audio signal using FSVC method.

        Parameters
        ----------
        signal : (N) array_like
            Audio signal samples array of size `N`.
        data : (M) bitarray
            Binary data of size `M` for embedding into audio.
            Requirement: `N / len(segment) / 2 = M`.

        Returns
        -------
        Audio signal array of size `N` with embedded *data*.
        """
        signal = np.asarray(signal)
        assert len(signal) / len(data) / 2 == self.segment_size

        segments = np.array_split(signal, len(data))
        wm_segments = []

        for i, segment in enumerate(segments):
            x1, x2 = np.array_split(segment, 2)

            X1 = dct(x1, type=2, norm="ortho")
            X2 = dct(x2, type=2, norm="ortho")

            X1, X2 = self._embed_bit(X1, X2, self.g1_inx, self.g2_inx, data[i])

            x1_em = idct(X1, type=2, norm="ortho")
            x2_em = idct(X2, type=2, norm="ortho")

            wm_segment = np.concatenate([x1_em, x2_em])
            wm_segments.append(wm_segment)

        return np.concatenate(wm_segments)

    def _extract_bit(self, X1: np.ndarray, X2: np.ndarray, low: int, high: int) -> int:
        X1p = np.expand_dims(X1[low:high], axis=-1)
        X2p = np.expand_dims(X2[low:high], axis=-1)

        u1, s1, v1 = svd(X1p, full_matrices=False)
        u2, s2, v2 = svd(X2p, full_matrices=False)

        l1 = s1[0]
        l2 = s2[0]

        return 1 if l2 != 0 and l1 / l2 > 1 else 0

    def extract(self, signal: ArrayLike) -> bitarray:
        """
        Extract data from audio signal using FSVC method.

        Parameters
        ----------
        signal : (N) array_like
            Audio signal samples array of size `N`.

        Returns
        -------
        data : (M) bitarray
            Binary data of size `M` for embedding into audio.
            Requirement: `N / (2 * len(segment)) = M`.
        """

        signal = np.asarray(signal)
        sg_count = len(signal) // (2 * self.segment_size)
        assert len(signal) % (2 * self.segment_size) == 0

        data = bitarray(sg_count)
        for sg_inx, segment in enumerate(np.split(signal, sg_count)):
            x1, x2 = np.array_split(segment, 2)

            X1 = dct(x1, type=2, norm="ortho")
            X2 = dct(x2, type=2, norm="ortho")

            data[sg_inx] = self._extract_bit(X1, X2, self.g1_inx, self.g2_inx)

        return data


class FSVC_ECC(FSVC):
    def __init__(
        self,
        segment_size: int,
        g1_inx: int,
        g2_inx: int,
        g3_inx: int,
        alpha: float = 3,
        sr: int = 44100,
    ):
        """
        *Frequency Singular Value Coefficient Audio Watermarking*

        Based on [paper](https://ieeexplore.ieee.org/document/9468371) and
        [code](https://github.com/kosta-pmf/audio-watermarking).

        Parameters
        ----------

        segment_size: int
            Size of single DCT block, two neighbor blocks encode 1 bit.
            * Coefficients *[g1_inx, g2_inx)* in DCT blocks used to watermark encoding.
            * Coefficients *[g2_inx, g3_inx)* in DCT blocks used to ECC.
        g1_inx: int
            Index of lowest (including) coefficient (1-band) in DCT block.
        g2_inx: int
            Index of senior (not including) coefficient (1-band) in DCT block and
            index of lowest (including) coefficient (2-band) in DCT block.
        g3_inx: int
            Index of senior (not including) coefficient (2-band) in DCT block.
        alpha: float, optional
            Signal distortion strength.
        sr : int, default = 44100
            Audio sampling rate.
        """
        super(FSVC_ECC, self).__init__(
            segment_size=segment_size, g1_inx=g1_inx, g2_inx=g2_inx, alpha=alpha, sr=sr
        )
        self.g3_inx = g3_inx
        self._rsc: RSCodec | None = None

        assert self.g2_inx < self.g3_inx

    def _calculate_ecc(self, data: bitarray) -> bitarray:
        if self._rsc is None or self._rsc != len(data) // 8:
            self._rsc = RSCodec(len(data) // 8)

        data_bytes = data.tobytes()
        codeword = self._rsc.encode(data_bytes)
        ecc = bitarray()
        ecc.frombytes(codeword[-self._rsc.nsym :])
        return ecc

    def embed(self, signal: ArrayLike, data: bitarray) -> np.ndarray:
        """
        Embed data into audio signal using FSVC method:

        * 1-band [g1-inx, g2-inx) used for payload;
        * 2-band [g2-inx, g3-inx) used for ECC.

        Parameters
        ----------
        signal : (N) array_like
            Audio signal samples array of size `N`.
        data : (M) bitarray
            Binary data of size `M` for embedding into audio.
            Requirement: `N / len(segment) / 2 = M`.

        Returns
        -------
        Audio signal array of size `N` with embedded *data*.
        """
        signal = np.asarray(signal)
        assert len(signal) / len(data) / 2 == self.segment_size
        assert len(signal) % 8 == 0

        ecc = self._calculate_ecc(data)
        segments = np.array_split(signal, len(data))
        wm_segments = []

        for i, segment in enumerate(segments):
            x1, x2 = np.array_split(segment, 2)

            X1 = dct(x1, type=2, norm="ortho")
            X2 = dct(x2, type=2, norm="ortho")

            X1, X2 = self._embed_bit(X1, X2, self.g2_inx, self.g3_inx, ecc[i])
            X1, X2 = self._embed_bit(X1, X2, self.g1_inx, self.g2_inx, data[i])

            x1_em = idct(X1, type=2, norm="ortho")
            x2_em = idct(X2, type=2, norm="ortho")

            wm_segment = np.concatenate([x1_em, x2_em])
            wm_segments.append(wm_segment)

        return np.concatenate(wm_segments)

    def _ecc_fix(self, data: bitarray, ecc: bitarray) -> int:
        if self._rsc is None or self._rsc != len(data) // 8:
            self._rsc = RSCodec(len(data) // 8)

        try:
            codeword = data.tobytes() + ecc.tobytes()
            _, codeword, errdata_pos = self._rsc.decode(codeword)
            data.clear()
            ecc.clear()
            ecc.frombytes(codeword[-self._rsc.nsym :])
            data.frombytes(codeword[: -self._rsc.nsym])
            return len(errdata_pos)
        except ReedSolomonError:
            return -1

    def extract(self, signal: ArrayLike) -> bitarray:
        """
        Extract data from audio signal using FSVC method:

        * 1-band [g1-inx, g2-inx) used for payload;
        * 2-band [g2-inx, g3-inx) used for ECC.

        Parameters
        ----------
        signal : (N) array_like
            Audio signal samples array of size `N`.

        Returns
        -------
        data : (M) bitarray
            Binary data of size `M` for embedding into audio.
            Requirement: `N / (2 * len(segment)) = M`.
        """

        signal = np.asarray(signal)
        sg_count = len(signal) // (2 * self.segment_size)
        assert len(signal) % (2 * self.segment_size) == 0

        data, ecc = bitarray(sg_count), bitarray(sg_count)
        for sg_inx, segment in enumerate(np.split(signal, sg_count)):
            x1, x2 = np.array_split(segment, 2)

            X1 = dct(x1, type=2, norm="ortho")
            X2 = dct(x2, type=2, norm="ortho")

            data[sg_inx] = self._extract_bit(X1, X2, self.g1_inx, self.g2_inx)
            ecc[sg_inx] = self._extract_bit(X1, X2, self.g2_inx, self.g3_inx)

        self._ecc_fix(data, ecc)
        return data
