"""
backend/tests/conftest.py — Phase 14.2 Test Isolation Configuration

Ensures that running pytest tests does not pollute or corrupt production
databases (especially data/monitoring.db). All test-generated telemetry
and mock STT/TTS events are redirected to an isolated temporary SQLite database.
"""

import os
import tempfile
import pytest

from app.config import get_settings
from app.services.observability_service import init_monitoring_db


@pytest.fixture(autouse=True, scope="session")
def isolate_test_telemetry():
    """
    Session-wide fixture: redirects telemetry events to an isolated
    temporary monitoring database for the duration of the test run.
    """
    temp_dir = tempfile.mkdtemp(prefix="estatevoice_test_telemetry_")
    test_mon_db = os.path.join(temp_dir, "test_monitoring.db")
    
    # Store original env
    orig_env = os.environ.get("MONITORING_DB_PATH")
    os.environ["MONITORING_DB_PATH"] = test_mon_db
    
    # Clear settings cache so application uses the test database path
    get_settings.cache_clear()
    init_monitoring_db(test_mon_db)
    
    yield test_mon_db
    
    # Restore environment
    if orig_env is not None:
        os.environ["MONITORING_DB_PATH"] = orig_env
    else:
        os.environ.pop("MONITORING_DB_PATH", None)
    get_settings.cache_clear()
    
    # Clean up temporary test files
    try:
        if os.path.exists(test_mon_db):
            os.remove(test_mon_db)
        if os.path.exists(temp_dir):
            os.rmdir(temp_dir)
    except OSError:
        pass
