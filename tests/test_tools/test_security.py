"""Tests for SecurityManager operation grading."""

from enviro_agent.crosscutting.security import SecurityManager, SecurityGrade


class TestSecurityManager:
    def test_read_file_is_safe(self):
        sm = SecurityManager()
        grade = sm.grade("read_file")
        assert grade == SecurityGrade.SAFE
        assert not sm.requires_approval("read_file")

    def test_list_dir_is_safe(self):
        sm = SecurityManager()
        grade = sm.grade("list_dir")
        assert grade == SecurityGrade.SAFE

    def test_write_file_is_moderate(self):
        sm = SecurityManager()
        grade = sm.grade("write_file")
        assert grade == SecurityGrade.MODERATE
        assert sm.requires_approval("write_file")

    def test_bash_echo_is_moderate(self):
        sm = SecurityManager()
        grade = sm.grade("bash", {"command": "echo hello"})
        assert grade == SecurityGrade.MODERATE

    def test_bash_rm_rf_is_dangerous(self):
        sm = SecurityManager()
        grade = sm.grade("bash", {"command": "rm -rf /tmp/stuff"})
        assert grade == SecurityGrade.DANGEROUS
        assert sm.requires_approval("bash", {"command": "rm -rf /tmp/stuff"})

    def test_unknown_tool_is_moderate(self):
        sm = SecurityManager()
        grade = sm.grade("unknown_http_tool")
        assert grade == SecurityGrade.MODERATE
