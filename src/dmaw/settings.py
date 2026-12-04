from dataclasses import dataclass

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)
from soundfile import default_subtype
from typing_extensions import Literal, Self

from dmaw.algorithms.fsvc.settings import FSVC_PROFILES, FsvcMode, FsvcSettings
from dmaw.algorithms.neural.settings import NEURAL_PROFILES, NeuralMode, NeuralSettings
from dmaw.errors import UnknownProfile


@dataclass(frozen=True)
class ProfileSpec:
    """Backend and fixed parameters selected by one public profile name."""

    backend: Literal["fsvc", "neural"]
    fsvc: FsvcMode | None = None
    neural: NeuralMode | None = None


PROFILES: dict[str, ProfileSpec] = {
    **{
        name: ProfileSpec(backend="fsvc", fsvc=mode)
        for name, mode in FSVC_PROFILES.items()
    },
    **{
        name: ProfileSpec(backend="neural", neural=mode)
        for name, mode in NEURAL_PROFILES.items()
    },
}


class IoSettings(BaseModel):
    subtype: str = Field(
        default=default_subtype("wav"),
        description="Preferred audio encoding subtype when supported by the format",
    )


class Settings(BaseSettings):
    profile: str = Field(default="loc256", description="Watermark profile")
    fsvc: FsvcSettings | None = None
    io: IoSettings = Field(default_factory=IoSettings)
    neural: NeuralSettings = Field(default_factory=NeuralSettings)

    model_config = SettingsConfigDict(extra="ignore")

    @field_validator("profile")
    @classmethod
    def validate_profile(cls, profile: str) -> str:
        """Reject unknown profile identifiers during settings construction."""
        if profile not in PROFILES:
            raise ValueError(f"Unknown settings profile name: {profile}")
        return profile

    @property
    def profile_spec(self) -> ProfileSpec:
        """Backend and parameters for the selected profile."""
        try:
            return PROFILES[self.profile]
        except KeyError as exc:
            raise UnknownProfile(self.profile) from exc

    @classmethod
    def from_profile(cls, name: str) -> Self:
        try:
            spec = PROFILES[name]
        except KeyError as exc:
            raise UnknownProfile(name) from exc
        fsvc_settings = None
        if spec.backend == "fsvc":
            if spec.fsvc is None:
                raise UnknownProfile(name)
            fsvc_settings = FsvcSettings(
                mode=spec.fsvc.coder_mode,
                segment_size=spec.fsvc.segment_size,
                g1_inx=spec.fsvc.g1_inx,
                g2_inx=spec.fsvc.g2_inx,
                g3_inx=spec.fsvc.g3_inx,
                alpha=spec.fsvc.alpha,
                frame_length=spec.fsvc.frame_length,
            )
        return cls(profile=name, fsvc=fsvc_settings)

    @classmethod
    def list_profiles(cls) -> list[str]:
        return list(PROFILES)
