"""Load, chunk and save one document, or skip it when nothing about it has changed."""

import hashlib
import json
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from threading import Lock

from langchain_core.documents import Document

from docmind.config import Settings
from docmind.domain import DocumentInfo
from docmind.embeddings import load_embeddings
from docmind.errors import IngestionError, TooManyDocumentsError
from docmind.index import ChunkStore, open_store
from docmind.ingestion.chunker import Chunker, load_token_counter
from docmind.ingestion.loader import load_file, load_text
from docmind.logging import step
from docmind.utils import sha256_file

# Raise this when loading or chunking code changes in a way that needs a re-index.
_FORMAT = 1


class Outcome(StrEnum):
    SAVED = "saved"
    UNCHANGED = "unchanged"


class IngestPipeline:
    def __init__(self, chunker: Chunker, store: ChunkStore) -> None:
        self._chunker = chunker
        self._store = store
        # One document at a time: the PDF library is not thread-safe, and two versions of a
        # document saved together could mix.
        self._lock = Lock()

    def ingest_file(
        self,
        path: Path,
        info: DocumentInfo,
        source: str | None = None,
        max_documents: int | None = None,
    ) -> Outcome:
        """`source` is the name used in citations. It defaults to the file name.

        With `max_documents`, a client that has that many can only replace the ones it has.
        """
        name = source or path.name
        try:
            content_hash = sha256_file(path)
        except OSError as err:
            raise IngestionError(f"{name}: cannot open file ({err.strerror})") from err
        return self._ingest(name, content_hash, info, lambda: load_file(path, name), max_documents)

    def ingest_text(
        self, text: str, source: str, info: DocumentInfo, max_documents: int | None = None
    ) -> Outcome:
        documents = load_text(text, source)
        origin = documents[0].metadata
        return self._ingest(
            origin["source"], origin["content_hash"], info, lambda: documents, max_documents
        )

    def clear_client(self, client: str) -> int:
        """Delete all of a client's documents. Waits for a running upload, so none is left half."""
        with self._lock:
            return self._store.delete_client(client)

    def clear_every_client(self) -> int:
        with self._lock:
            return self._store.delete_every_client()

    def _ingest(
        self,
        source: str,
        content_hash: str,
        info: DocumentInfo,
        load: Callable[[], list[Document]],
        max_documents: int | None,
    ) -> Outcome:
        version = self._version(content_hash, info)
        with self._lock:
            if self._store.has_version(info.client, source, version):
                return Outcome.UNCHANGED
            if (
                max_documents is not None
                and self._store.count_documents(info.client) >= max_documents
                and not self._store.has_document(info.client, source)
            ):
                raise TooManyDocumentsError(
                    f"your organization may store {max_documents} documents, delete one first"
                )
            with step("load") as result:
                documents = load()
                result["sections"] = len(documents)
            with step("chunk") as result:
                chunks = self._chunker.transform_documents(documents)
                result["chunks"] = len(chunks)
            with step("save"):
                self._store.save(chunks, info, version)
            return Outcome.SAVED

    def _version(self, content_hash: str, info: DocumentInfo) -> str:
        """Changes when anything that affects the stored chunks changes."""
        parts = [
            _FORMAT,
            content_hash,
            self._chunker.settings,
            sorted(info.allowed_users or ()),
            info.doc_type,
            sorted(info.tags),
        ]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def open_pipeline(settings: Settings, store: ChunkStore | None = None) -> IngestPipeline:
    store = store or open_store(settings, *load_embeddings(settings))
    chunker = Chunker(
        load_token_counter(settings.embedding_model),
        settings.chunk_size,
        settings.chunk_overlap_percent,
        settings.heading_room,
    )
    return IngestPipeline(chunker, store)
