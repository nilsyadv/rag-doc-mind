"""Questions about the caller's documents."""

from typing import Annotated

from fastapi import APIRouter
from pydantic import BaseModel, StringConstraints

from docmind.api.deps import LoggedIn, RecordDep, ServicesDep
from docmind.domain import Access, Answer, Name, SearchFilter, Turn

router = APIRouter(tags=["ask"])

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class AskRequest(BaseModel):
    question: Question
    # Earlier turns of this chat, oldest first. Only the last few are used, and none are stored.
    history: tuple[Turn, ...] = ()
    # Optional limits. Who is asking comes from the token, never from here.
    source: Name | None = None
    doc_type: Name | None = None
    tags: tuple[Name, ...] = ()


@router.post("/ask", name="ask")
def ask(body: AskRequest, identity: LoggedIn, services: ServicesDep, line: RecordDep) -> Answer:
    # Before the search, so that a refused question costs nothing.
    services.accounts.count_question(identity.client)
    access = Access(client=identity.client, user=identity.user)
    where = SearchFilter(source=body.source, doc_type=body.doc_type, tags=body.tags)
    answer = services.rag.ask(body.question, access, where, body.history)
    # Shows who read what.
    line.describe(documents=sorted({citation.source for citation in answer.citations}))
    return answer
