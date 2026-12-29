"""Stores chunks in Qdrant and searches them by meaning and exact words together."""

import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from langchain_qdrant.qdrant import QdrantVectorStoreError
from langchain_qdrant.sparse_embeddings import SparseEmbeddings
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException

from docmind.config import Settings
from docmind.domain import Access, DocumentInfo, SearchFilter, StoredDocument
from docmind.errors import StorageError
from docmind.logging import get_logger

log = get_logger(__name__)

# Stored in allowed_users when the whole client may read a document. A chunk without the
# field matches nobody, so missing data hides a document instead of exposing it.
EVERYONE = "*"

_NAMESPACE = uuid.UUID("0b7c9a52-3f0e-4d3b-8f57-5a1f7f0c2d94")
_SPARSE_VECTOR = "bm25"
_TIMEOUT_S = 30

_INDEXES: dict[str, models.PayloadSchemaType | models.KeywordIndexParams] = {
    # Qdrant keeps each tenant's vectors together, which speeds up per-client search.
    "client": models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
    "allowed_users": models.PayloadSchemaType.KEYWORD,
    "source": models.PayloadSchemaType.KEYWORD,
    "doc_type": models.PayloadSchemaType.KEYWORD,
    "tags": models.PayloadSchemaType.KEYWORD,
    "uploaded_at": models.PayloadSchemaType.DATETIME,
    "chunk_index": models.PayloadSchemaType.INTEGER,
}


# Every document has exactly one, so this finds each document once.
_FIRST_CHUNK = models.FieldCondition(key="metadata.chunk_index", match=models.MatchValue(value=0))


def _utc_now() -> datetime:
    return datetime.now(UTC)


class ChunkStore:
    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        dense: Embeddings,
        sparse: SparseEmbeddings,
        now: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._client = client
        self._collection = collection
        self._now = now
        with _storage_errors("cannot open the document store"):
            self._create_collection(vector_size=len(dense.embed_query("size")))
            self._vectors = QdrantVectorStore(
                client,
                collection,
                dense,
                RetrievalMode.HYBRID,
                sparse_embedding=sparse,
                sparse_vector_name=_SPARSE_VECTOR,
            )

    def save(self, chunks: Sequence[Document], info: DocumentInfo, version: str) -> None:
        """Store one document's chunks, replacing any earlier version of it."""
        sources = {chunk.metadata["source"] for chunk in chunks}
        if len(sources) != 1:
            raise ValueError("save needs the chunks of exactly one document")
        source = sources.pop()

        details = {
            "client": info.client,
            "allowed_users": list(info.allowed_users or (EVERYONE,)),
            "uploaded_at": self._now().isoformat(),
            "doc_type": info.doc_type,
            "tags": list(info.tags),
            "version": version,
            "chunk_count": len(chunks),
        }
        stored = [
            Document(
                chunk.page_content,
                id=_stored_id(info.client, chunk),
                metadata={**chunk.metadata, **details},
            )
            for chunk in chunks
        ]
        with _storage_errors(f"cannot save {source}"):
            # Add before deleting, so a failure never leaves the document unsearchable.
            self._vectors.add_documents(stored)
            new_ids = models.HasIdCondition(has_id=[chunk.id for chunk in stored if chunk.id])
            self._delete(info.client, source, keep=new_ids)
        log.info("document_saved", client=info.client, source=source, chunks=len(stored))

    def has_version(self, client: str, source: str, version: str) -> bool:
        """True only if exactly this version is stored, with every chunk and nothing older."""
        with _storage_errors(f"cannot check {source}"):
            points, _ = self._client.scroll(
                self._collection,
                scroll_filter=_document(client, source, must=[_equals("version", version)]),
                limit=1,
            )
            if not points or points[0].payload is None:
                return False
            expected = points[0].payload["metadata"]["chunk_count"]
            others = _document(client, source, must_not=[_equals("version", version)])
            return self._count(_document(client, source)) == expected and self._count(others) == 0

    def has_document(self, client: str, source: str) -> bool:
        with _storage_errors(f"cannot check {source}"):
            return self._count(_document(client, source)) > 0

    def count_documents(self, client: str) -> int:
        with _storage_errors("cannot count documents"):
            return self._count(models.Filter(must=[_equals("client", client), _FIRST_CHUNK]))

    def _count(self, where: models.Filter) -> int:
        return self._client.count(self._collection, count_filter=where, exact=True).count

    def is_up(self) -> bool:
        try:
            return self._client.collection_exists(self._collection)
        except ApiException:
            return False

    def delete(self, client: str, source: str) -> None:
        with _storage_errors(f"cannot delete {source}"):
            self._delete(client, source)
        log.info("document_deleted", client=client, source=source)

    def delete_client(self, client: str) -> int:
        """Delete all documents of one client. Returns the number of chunks."""
        with _storage_errors("cannot delete the client's documents"):
            deleted = self._clear(models.Filter(must=[_equals("client", client)]))
        log.warning("client_cleared", client=client, chunks=deleted)
        return deleted

    def delete_every_client(self) -> int:
        """Delete all documents. The empty collection stays, ready for new ones."""
        with _storage_errors("cannot delete the documents"):
            deleted = self._clear(models.Filter())  # matches everything
        log.warning("every_client_cleared", chunks=deleted)
        return deleted

    def _clear(self, where: models.Filter) -> int:
        count = self._count(where)
        self._client.delete(self._collection, models.FilterSelector(filter=where))
        return count

    def search(
        self, question: str, access: Access, limit: int, where: SearchFilter | None = None
    ) -> list[Document]:
        """Best matches this user may read. They are the closest found, not always relevant."""
        with _storage_errors("cannot search documents"):
            return self._vectors.similarity_search(
                question, k=limit, filter=_search_filter(access, where or SearchFilter())
            )

    def list_readable(
        self, access: Access, where: SearchFilter, limit: int, after: str | None = None
    ) -> tuple[list[StoredDocument], str | None]:
        """The documents this user may read, in no useful order.

        The second value is the `after` of the next page, or None on the last one.
        """
        return self._list(_search_filter(access, where), limit, after)

    def list_client(
        self, client: str, where: SearchFilter, limit: int, after: str | None = None
    ) -> tuple[list[StoredDocument], str | None]:
        """Every document of the client, private ones included. Only for people who manage them."""
        must = [_equals("client", client), *_limits(where)]
        return self._list(models.Filter(must=must), limit, after)

    def _list(
        self, where: models.Filter, limit: int, after: str | None
    ) -> tuple[list[StoredDocument], str | None]:
        # Each chunk has all the details of its document.
        with _storage_errors("cannot list documents"):
            points, following = self._client.scroll(
                self._collection,
                scroll_filter=models.Filter(must=[where, _FIRST_CHUNK]),
                limit=limit,
                offset=after,
                with_payload=["metadata"],
            )
        found = [_stored_document(point.payload["metadata"]) for point in points if point.payload]
        return found, None if following is None else str(following)

    def _delete(self, client: str, source: str, keep: models.HasIdCondition | None = None) -> None:
        old = _document(client, source, must_not=[keep] if keep else [])
        self._client.delete(self._collection, models.FilterSelector(filter=old))

    def _create_collection(self, vector_size: int) -> None:
        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                self._collection,
                vectors_config=models.VectorParams(
                    size=vector_size, distance=models.Distance.COSINE
                ),
                sparse_vectors_config={
                    _SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
        # Safe to repeat, and repairs a collection whose setup was interrupted.
        for name, schema in _INDEXES.items():
            self._client.create_payload_index(self._collection, f"metadata.{name}", schema)


def open_store(settings: Settings, dense: Embeddings, sparse: SparseEmbeddings) -> ChunkStore:
    key = settings.qdrant_api_key
    client = QdrantClient(
        location=settings.qdrant_url,
        api_key=key.get_secret_value() if key else None,
        timeout=_TIMEOUT_S,
    )
    return ChunkStore(client, settings.collection_name, dense, sparse)


def _document(
    client: str,
    source: str,
    must: Sequence[models.Condition] = (),
    must_not: Sequence[models.Condition] = (),
) -> models.Filter:
    """One client's document, narrowed by any further conditions."""
    return models.Filter(
        must=[_equals("client", client), _equals("source", source), *must],
        must_not=list(must_not),
    )


def _search_filter(access: Access, where: SearchFilter) -> models.Filter:
    must: list[models.Condition] = [
        _equals("client", access.client),
        _any_of("allowed_users", [access.user, EVERYONE]),
        *_limits(where),
    ]
    return models.Filter(must=must)


def _limits(where: SearchFilter) -> list[models.Condition]:
    must: list[models.Condition] = []
    if where.source:
        must.append(_equals("source", where.source))
    if where.doc_type:
        must.append(_equals("doc_type", where.doc_type))
    if where.tags:
        must.append(_any_of("tags", list(where.tags)))
    if where.uploaded_from or where.uploaded_to:
        dates = models.DatetimeRange(gte=where.uploaded_from, lte=where.uploaded_to)
        must.append(models.FieldCondition(key="metadata.uploaded_at", range=dates))
    return must


def _stored_document(metadata: dict[str, Any]) -> StoredDocument:
    users = metadata["allowed_users"]
    return StoredDocument(
        source=metadata["source"],
        doc_type=metadata["doc_type"],
        tags=metadata["tags"],
        uploaded_at=metadata["uploaded_at"],
        passages=metadata["chunk_count"],
        allowed_users=None if EVERYONE in users else users,
    )


def _equals(name: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=f"metadata.{name}", match=models.MatchValue(value=value))


def _any_of(name: str, values: list[str]) -> models.FieldCondition:
    return models.FieldCondition(key=f"metadata.{name}", match=models.MatchAny(any=values))


def _stored_id(client: str, chunk: Document) -> str:
    """Two clients may upload the same file, so the client is part of the id."""
    if chunk.id is None:
        raise ValueError("chunks need an id before they are saved")
    return str(uuid.uuid5(_NAMESPACE, f"{client}\n{chunk.id}"))


@contextmanager
def _storage_errors(message: str) -> Iterator[None]:
    try:
        yield
    except (ApiException, QdrantVectorStoreError) as err:
        raise StorageError(message) from err
