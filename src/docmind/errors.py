"""Expected failures. Callers catch these instead of bare Exception."""


class DocMindError(Exception):
    """Base class for every expected failure."""


class ConfigError(DocMindError):
    """Settings are missing or invalid."""


class IngestionError(DocMindError):
    """A document could not be parsed or indexed."""


class RetrievalError(DocMindError):
    """The vector store could not be searched."""


class GenerationError(DocMindError):
    """The LLM call failed or returned unusable output."""
