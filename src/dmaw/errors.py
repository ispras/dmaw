class BaseDmAudioError(Exception):
    pass


class UnknownProfile(BaseDmAudioError):
    def __init__(self, name: str):
        super().__init__(f"Unknown settings profile name: {name}")
