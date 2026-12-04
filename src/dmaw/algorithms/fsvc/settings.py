"""Configuration and presets for FSVC watermarking."""

from dataclasses import dataclass

from pydantic import BaseModel, Field
from typing_extensions import Literal


@dataclass(frozen=True)
class FsvcMode:
    """Fixed coder and framing parameters for an FSVC profile."""

    segment_size: int
    g1_inx: int
    g2_inx: int
    g3_inx: int
    alpha: int = 2
    coder_mode: Literal["fsvc", "fsvc+ecc"] = "fsvc+ecc"

    @property
    def frame_length(self) -> int:
        return 2 * self.segment_size * 256


class FsvcSettings(BaseModel):
    """Configuration used exclusively by the FSVC backend."""

    mode: Literal["fsvc", "fsvc+ecc"] | None = Field(
        default="fsvc+ecc", description="FSVC coder implementation"
    )
    segment_size: int = Field(default=64, description="Segment size")
    g1_inx: int = Field(default=9, description="1-band low DCT coef. index")
    g2_inx: int = Field(default=13, description="1-band high DCT coef. index")
    g3_inx: int = Field(default=17, description="2-band high DCT coef. index")
    alpha: int = Field(default=3, description="Audio watermark strength")
    frame_length: int = Field(
        default=2**15, description="Length of single frame (samples)"
    )


FSVC_PROFILES: dict[str, FsvcMode] = {
    "fsvc-light": FsvcMode(segment_size=32, g1_inx=9, g2_inx=12, g3_inx=15),
    "fsvc-medium": FsvcMode(segment_size=64, g1_inx=11, g2_inx=14, g3_inx=17),
    "fsvc-hard": FsvcMode(segment_size=96, g1_inx=11, g2_inx=14, g3_inx=17),
}
