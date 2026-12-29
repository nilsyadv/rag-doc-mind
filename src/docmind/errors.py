"""Expected failures. Callers catch these instead of bare Exception."""


class DocMindError(Exception):
    """Base class for every expected failure."""


class ConfigError(DocMindError):
    """Settings are missing or invalid."""


class IngestionError(DocMindError):
    """A document could not be parsed or indexed."""


class EmbeddingError(DocMindError):
    """An embedding model could not be loaded."""


class AuthError(DocMindError):
    """A login token is missing, wrong or expired."""


class AccountExistsError(DocMindError):
    """A client or user with this name is there already."""


class UnknownAccountError(DocMindError):
    """There is no such client or user."""


class TooManyQuestionsError(DocMindError):
    """The client has used up its questions for now."""

    def __init__(self, message: str, retry_after_s: int) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class TooManyDocumentsError(DocMindError):
    """The client may not store any more documents."""


class StorageError(DocMindError):
    """The vector database could not be reached or used."""


class MailboxError(DocMindError):
    """The emails could not be read."""


class WebSearchError(DocMindError):
    """The web could not be searched. The text is for the person who asked."""


class RetrievalError(DocMindError):
    """The vector store could not be searched."""


class GenerationError(DocMindError):
    """The LLM call failed or returned unusable output."""


class AnswerTooLongError(GenerationError):
    """The LLM reached its limit before it finished. A narrower question can help."""


class ModelBusyError(GenerationError):
    """The LLM is overloaded or too slow. Trying again later can help."""
