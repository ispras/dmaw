__version__ = "2.0.0"

from dmaw.algorithms.fsvc.settings import FsvcSettings  # noqa: E402
from dmaw.algorithms.neural.settings import NeuralMode, NeuralSettings  # noqa: E402
from dmaw.settings import Settings  # noqa: E402
from dmaw.tasks import (  # noqa: E402
    EmbedResult,
    EmbedTask,
    ExtractResult,
    ExtractTask,
    FSVCEmbedResult,
    FSVCEmbedTask,
    FSVCExtractResult,
    FSVCExtractTask,
    NeuralEmbedResult,
    NeuralEmbedTask,
    NeuralExtractResult,
    NeuralExtractTask,
    build_embed_task,
    build_extract_task,
)
from dmaw.tasks import (
    build_neural_tasks as build_neural_tasks,
)
