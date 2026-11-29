"""Scheduled harvesting of public legal/regulatory sources into the global corpus.

Connectors list and fetch instruments from a source (e.g. peraturan.go.id),
the runner validates them (bad records go to quarantine, never ingested with
guessed values), stores the original in MinIO and enqueues it on the
existing ingestion pipeline under the reserved global engagement.

Entry points:
    python -m src.sourcing          scheduler + health/metrics on :8002
    POST /sourcing/run/{source_id}  on-demand run from the engine API
"""
