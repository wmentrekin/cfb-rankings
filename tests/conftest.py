"""Suite-wide database isolation.

Every test runs with a fresh, empty in-process db.LocalSQLiteBackend (the real
database/schema/d1.sql) installed as the process-wide database backend, and with the
DB_FAILURE log cleared before and after. So no test can reach a live Postgres or D1 database
through database.db, an entry point that checks schema before writing finds the real tables,
and one test's deliberate database error cannot turn another test's run into a DB_FAILURE.
Tests that need data insert it through the backend (or install their own with db.set_backend).
"""
import pytest

from database import db


@pytest.fixture(autouse=True)
def _isolated_database():
    backend = db.LocalSQLiteBackend()
    db.set_backend(backend)
    db.clear_failures()
    yield backend
    db.set_backend(None)
    db.clear_failures()
    backend.close()
