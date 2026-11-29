"""Live Neo4j checks for retrieval scope (run with docker infra up).

1. Crowd-out: another engagement holds 30 chunks nearer to the query than the
   caller's own 3. The caller must still get their own chunks back.
2. Jurisdiction leak: with a jurisdiction filter (Legal mode default), chunks
   from other engagements must never come back, with or without a Document.

Run: .venv/bin/pytest tests/integration/test_scope_crowdout.py -m neo4j -v
"""

import asyncio
import math
import uuid

import pytest
from neo4j import AsyncGraphDatabase

from src.config import settings
from src.stores.neo4j import queries

pytestmark = [pytest.mark.neo4j, pytest.mark.asyncio(loop_scope="module")]

RUN = uuid.uuid4().hex[:8]
OWN = f"own-{RUN}"
CROWD = f"crowd-{RUN}"
GID = settings.global_engagement_id
DIMS = settings.embedding_dimensions


def _vec(cos_to_axis: float) -> list[float]:
    """Unit vector whose cosine to the first axis is *cos_to_axis*."""
    v = [0.0] * DIMS
    v[0] = cos_to_axis
    v[1] = math.sqrt(max(0.0, 1.0 - cos_to_axis**2))
    return v


QUERY = _vec(1.0)


@pytest.fixture(scope="module")
async def driver():
    drv = AsyncGraphDatabase.driver(
        settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)
    )
    try:
        await drv.verify_connectivity()
    except Exception as exc:  # pragma: no cover - depends on local infra
        await drv.close()
        pytest.skip(f"Neo4j not reachable: {exc}")

    chunks = (
        [  # nearer to the query than anything the caller owns
            {"id": f"{CROWD}-{i}", "eid": CROWD, "doc": f"{CROWD}-doc", "emb": _vec(0.999)}
            for i in range(30)
        ]
        + [
            {"id": f"{OWN}-{i}", "eid": OWN, "doc": f"{OWN}-doc", "emb": _vec(0.95)}
            for i in range(3)
        ]
        + [
            {"id": f"{GID}-{RUN}-id", "eid": GID, "doc": f"{GID}-{RUN}-id-doc", "emb": _vec(0.9)},
            {"id": f"{GID}-{RUN}-sg", "eid": GID, "doc": f"{GID}-{RUN}-sg-doc", "emb": _vec(0.9)},
        ]
    )
    docs = [
        {"id": f"{CROWD}-doc", "eid": CROWD, "j": "ID"},
        {"id": f"{OWN}-doc", "eid": OWN, "j": None},
        {"id": f"{GID}-{RUN}-id-doc", "eid": GID, "j": "ID"},
        {"id": f"{GID}-{RUN}-sg-doc", "eid": GID, "j": "SG"},
    ]
    async with drv.session() as s:
        await s.run(
            "UNWIND $docs AS d MERGE (n:Document {id: d.id}) "
            "SET n.engagement_id = d.eid, n.jurisdiction = d.j, n.filename = d.id",
            docs=docs,
        )
        await s.run(
            "UNWIND $chunks AS c MERGE (n:Chunk {id: c.id}) "
            "SET n.engagement_id = c.eid, n.document_id = c.doc, n.content = c.id, "
            "n.doc_type = 'other', n.created_at = datetime() "
            "WITH n, c CALL db.create.setNodeVectorProperty(n, 'embedding', c.emb) "
            "WITH n, c MATCH (d:Document {id: c.doc}) MERGE (n)-[:BELONGS_TO]->(d)",
            chunks=chunks,
        )
    # Vector index updates are visible shortly after commit; wait for them.
    for _ in range(40):
        rows = await queries.vector_search(drv, QUERY, CROWD, top_k=5, include_global=False)
        if len(rows) == 5:
            break
        await asyncio.sleep(0.25)

    yield drv

    async with drv.session() as s:
        await s.run(
            "MATCH (n) WHERE (n:Chunk OR n:Document) AND n.id CONTAINS $run DETACH DELETE n",
            run=RUN,
        )
    await drv.close()


def _eids(rows):
    return {r["chunk"]["engagement_id"] for r in rows}


async def test_own_chunks_survive_crowd_out(driver):
    rows = await queries.vector_search(driver, QUERY, OWN, top_k=10, include_global=False)
    ids = {r["chunk"]["id"] for r in rows}
    assert {f"{OWN}-{i}" for i in range(3)} <= ids
    assert _eids(rows) == {OWN}


@pytest.mark.parametrize(
    "fn_name",
    ["vector_search", "hybrid_search", "graph_vector_fulltext_search"],
)
async def test_jurisdiction_filter_never_returns_other_engagements(driver, fn_name):
    kwargs = {"query_text": "own"} if fn_name != "vector_search" else {}
    rows = await getattr(queries, fn_name)(
        driver, QUERY, engagement_id=OWN, top_k=20, jurisdictions=["ID"], **kwargs
    )
    eids = _eids(rows)
    assert CROWD not in eids
    assert eids <= {OWN, GID}
    global_ids = {r["chunk"]["id"] for r in rows if r["chunk"]["engagement_id"] == GID}
    assert f"{GID}-{RUN}-sg" not in global_ids
