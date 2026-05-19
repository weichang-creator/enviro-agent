"""Tests for audit logger."""

import os
import tempfile

from enviro_agent.crosscutting.audit import AuditLogger


class TestAuditLogger:
    def test_records_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = os.path.join(tmp, "audit.log")
            audit = AuditLogger(log_path=log_path)
            audit.record("test_event", "sess-123", {"key": "val"})

            assert os.path.exists(log_path)
            content = open(log_path).read().strip()
            assert "test_event" in content
            assert "sess-123" in content
            assert "val" in content

    def test_handles_missing_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = os.path.join(tmp, "nested", "audit.log")
            audit = AuditLogger(log_path=log_path)
            audit.record("event", "id")
            assert os.path.exists(log_path)
