"""Change 0036: a sample knowledge base, so a new installation has something to ask about in minutes.

The documents (app/sample_docs/) describe a fictional bicycle maker. They are stored through the normal upload
path, readable by everyone in the tenant ({public}), at three privacy levels so the routing is visible: the
confidential one is only ever answered by the local model.
"""
from pathlib import Path

from . import cache, db, ingest

SLUG = "sample-handbook"
NAME = "Sample: Fernhill Cycles handbook"
DESCRIPTION = ("Made-up documents for trying Sutrava. Ask: How many days of annual leave do I get? "
               "What is the hotel limit per night? What should I do if my laptop is stolen? "
               "What is the salary range for band B2? (confidential: answered locally)")
DOCS = Path(__file__).parent / "sample_docs"
FILES = {"company-overview.md": "public", "leave-policy.md": "internal", "expenses-policy.md": "internal",
         "it-security.md": "internal", "salary-bands.md": "confidential"}


def seed(tenant_id: str, create_kb, slug: str = SLUG) -> str:
    """Create (or reuse) the sample knowledge base and store the sample documents; returns its id.
    Safe to run again: unchanged files are recognised and skipped. create_kb is main._create_kb."""
    with db.tx() as conn:
        row = conn.execute("SELECT id::text FROM rag.knowledge_bases WHERE tenant_id = %s AND slug = %s",
                           (tenant_id, slug)).fetchone()
        kb_id = row["id"] if row else create_kb(conn, tenant_id, slug, NAME, DESCRIPTION, None, None)
        source = ingest.find_upload_source(conn, kb_id)
    stored = 0
    for name, level in FILES.items():
        opts = ingest.Options(acl=["public"], tags=["sample"], classification=level,
                              metadata={"via": "sample knowledge base"})
        results = ingest.ingest_many(db.tx, tenant_id, kb_id, source,
                                     [(name, (DOCS / name).read_bytes(), "text/markdown")], opts, unzip=False)
        stored += sum(r.status == "stored" for r in results)
    if stored:
        cache.notify_jobs(tenant_id, "parse", stored)
    return kb_id
