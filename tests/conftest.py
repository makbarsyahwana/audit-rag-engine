"""Shared pytest fixtures and configuration."""

import os

# Set test environment variables before any imports
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("NEO4J_URI", "bolt://localhost:7687")
os.environ.setdefault("NEO4J_USER", "neo4j")
os.environ.setdefault("NEO4J_PASSWORD", "audit_pass")
os.environ.setdefault(
    "MONGODB_URI",
    "mongodb://audit_user:audit_pass@localhost:27017/audit_rag_test?authSource=admin",
)
