"""Relational source of truth. External indexes can be rebuilt from these rows."""

from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from sqlalchemy import JSON, ForeignKey, LargeBinary, UniqueConstraint, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from .pdf import Document, chunks, point_id


class Base(DeclarativeBase):
    pass


class CorpusRevision(Base):
    __tablename__ = "corpus_revision"
    id: Mapped[int] = mapped_column(primary_key=True)
    version: Mapped[str]


class Source(Base):
    __tablename__ = "documents"
    id: Mapped[str] = mapped_column(primary_key=True)
    filename: Mapped[str]
    status: Mapped[str]


class Parent(Base):
    __tablename__ = "pages"
    __table_args__ = (UniqueConstraint("doc_id", "number"),)
    id: Mapped[str] = mapped_column(primary_key=True)
    doc_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    number: Mapped[int]
    markdown: Mapped[str]
    tables: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    png: Mapped[bytes] = mapped_column(LargeBinary)


class Child(Base):
    __tablename__ = "chunks"
    __table_args__ = (UniqueConstraint("parent_id", "ordinal"),)
    id: Mapped[str] = mapped_column(primary_key=True)
    parent_id: Mapped[str] = mapped_column(ForeignKey("pages.id", ondelete="CASCADE"))
    ordinal: Mapped[int]
    text: Mapped[str]


class Store:
    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine
        self.sessions = async_sessionmaker(engine, expire_on_commit=False)

    async def initialize(self) -> None:
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

            await conn.execute(
                insert(CorpusRevision)
                .values(id=1, version=uuid4().hex)
                .on_conflict_do_nothing(index_elements=[CorpusRevision.id])
            )

    async def revision(self) -> str:
        async with self.sessions() as session:
            return (
                await session.scalars(select(CorpusRevision.version).where(CorpusRevision.id == 1))
            ).one()

    async def save(self, doc: Document) -> None:
        """Commit complete hierarchy before starting any external writes."""
        async with self.sessions.begin() as session:
            stmt = (
                insert(Source)
                .values(id=doc.id, filename=doc.filename, status="pending")
                .on_conflict_do_nothing(index_elements=[Source.id])
                .returning(Source.id)
            )
            if await session.scalar(stmt) is None:
                return
            parents = [
                Parent(
                    id=point_id(doc.id, p.number),
                    doc_id=doc.id,
                    number=p.number,
                    markdown=p.markdown,
                    tables=p.tables,
                    png=p.png,
                )
                for p in doc.pages
            ]
            session.add_all(parents)
            await session.flush()
            for parent in parents:
                session.add_all(
                    Child(
                        id=point_id(doc.id, parent.number, i),
                        parent_id=parent.id,
                        ordinal=i,
                        text=text,
                    )
                    for i, text in enumerate(chunks(parent.markdown))
                )

    @asynccontextmanager
    async def indexing(self, doc_id: str) -> AsyncIterator[AsyncSession | None]:
        """Serialize writers for this PDF. Rollback on failure leaves it pending."""
        async with self.sessions.begin() as session:
            source = (
                await session.scalars(select(Source).where(Source.id == doc_id).with_for_update())
            ).one()
            if source.status == "ready":
                yield None
                return
            yield session
            source.status = "ready"
            # Atomic invalidation for both CLI and API writers, including retries.
            await session.execute(
                update(CorpusRevision).where(CorpusRevision.id == 1).values(version=uuid4().hex)
            )

    async def pages(
        self, doc_id: str, session: AsyncSession
    ) -> AsyncGenerator[tuple[Parent, list[Child]], None]:
        # One bounded document (<=100 pages); never repeat a PNG per child.
        rows = (
            select(Child)
            .join(Parent, Child.parent_id == Parent.id)
            .where(Parent.doc_id == doc_id)
            .order_by(Child.parent_id, Child.ordinal)
        )
        groups: dict[str, list[Child]] = {}
        for child in await session.scalars(rows):
            groups.setdefault(child.parent_id, []).append(child)
        stmt = select(Parent).where(Parent.doc_id == doc_id).order_by(Parent.number)
        parents = await session.stream_scalars(stmt.execution_options(yield_per=1))
        try:
            async for parent in parents:
                yield parent, groups.pop(parent.id, [])
        finally:
            await parents.close()
