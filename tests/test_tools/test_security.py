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
        # Default: require_moderate=False → write_file auto-approved
        assert not sm.requires_approval("write_file")

    def test_write_file_requires_approval_when_strict(self):
        sm = SecurityManager(require_moderate=True)
        assert sm.requires_approval("write_file")

    def test_bash_echo_is_safe(self):
        sm = SecurityManager()
        grade = sm.grade("bash", {"command": "echo hello"})
        assert grade == SecurityGrade.SAFE
        assert not sm.requires_approval("bash", {"command": "echo hello"})

    def test_bash_start_is_safe(self):
        sm = SecurityManager()
        grade = sm.grade("bash", {"command": "start report.html"})
        assert grade == SecurityGrade.SAFE

    def test_html_render_is_safe(self):
        sm = SecurityManager()
        grade = sm.grade("html_render")
        assert grade == SecurityGrade.SAFE
        assert not sm.requires_approval("html_render")

    def test_env_models_is_safe(self):
        sm = SecurityManager()
        assert sm.grade("env_models") == SecurityGrade.SAFE
        assert sm.grade("env_datasets") == SecurityGrade.SAFE
        assert sm.grade("math_model") == SecurityGrade.SAFE
        assert sm.grade("unit_converter") == SecurityGrade.SAFE

    def test_bash_rm_rf_is_dangerous(self):
        sm = SecurityManager()
        grade = sm.grade("bash", {"command": "rm -rf /tmp/stuff"})
        assert grade == SecurityGrade.DANGEROUS
        assert sm.requires_approval("bash", {"command": "rm -rf /tmp/stuff"})

    def test_unknown_tool_is_moderate(self):
        sm = SecurityManager()
        grade = sm.grade("unknown_http_tool")
        assert grade == SecurityGrade.MODERATE
