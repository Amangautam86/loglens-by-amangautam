"""Tests for log parser module."""

import pytest
from core.parser import LogParser, JSONLogParser, SyslogParser, TextLogParser


class TestJSONLogParser:
    """Tests for JSON log parsing."""

    def test_parse_valid_json_log(self) -> None:
        """Test parsing a valid JSON log line."""
        parser = JSONLogParser()
        line = '{"timestamp": "2024-01-15T10:00:00Z", "level": "ERROR", "message": "Connection failed"}'
        
        result = parser.parse(line)
        
        assert result is not None
        assert result.level == "ERROR"
        assert result.message == "Connection failed"

    def test_parse_json_with_numeric_fields(self) -> None:
        """Test extracting numeric fields from JSON."""
        parser = JSONLogParser()
        line = '{"timestamp": "2024-01-15T10:00:00Z", "level": "INFO", "message": "Request", "response_time": 150}'
        
        result = parser.parse(line)
        
        assert result is not None
        assert result.numeric_fields.get("response_time") == 150

    def test_parse_invalid_json_returns_none(self) -> None:
        """Test that malformed JSON returns None."""
        parser = JSONLogParser()
        line = "This is not JSON"
        
        result = parser.parse(line)
        
        assert result is None


class TestSyslogParser:
    """Tests for syslog parsing."""

    def test_parse_syslog_line(self) -> None:
        """Test parsing a standard syslog line."""
        parser = SyslogParser()
        line = "Jan 15 10:00:00 servername sshd[1234]: ERROR: Connection refused"
        
        result = parser.parse(line)
        
        assert result is not None
        assert result.level == "ERROR"
        assert "Connection refused" in result.message

    def test_parse_syslog_without_pid(self) -> None:
        """Test parsing syslog without PID."""
        parser = SyslogParser()
        line = "Jan 15 10:00:00 myserver kernel: INFO: System started"
        
        result = parser.parse(line)
        
        assert result is not None
        assert result.level == "INFO"


class TestTextLogParser:
    """Tests for plain text log parsing."""

    def test_parse_text_with_timestamp_level(self) -> None:
        """Test parsing text log with timestamp and level."""
        parser = TextLogParser()
        line = "2024-01-15 10:00:00 ERROR Database connection failed"
        
        result = parser.parse(line)
        
        assert result is not None
        assert result.level == "ERROR"
        assert "Database connection failed" in result.message

    def test_parse_level_from_message(self) -> None:
        """Test extracting level from message content."""
        parser = TextLogParser()
        line = "2024-01-15 10:00:00 Failed to connect to server"
        
        result = parser.parse(line)
        
        assert result is not None
        assert result.level == "ERROR"


class TestLogParserFactory:
    """Tests for the main LogParser factory."""

    def test_parse_json_line(self) -> None:
        """Test factory detects and parses JSON."""
        parser = LogParser()
        line = '{"level": "WARN", "message": "Slow response"}'
        
        result = parser.parse(line)
        
        assert result is not None
        assert result.level == "WARN"

    def test_parse_text_line(self) -> None:
        """Test factory parses plain text."""
        parser = LogParser()
        line = "2024-01-15 ERROR Something went wrong"
        
        result = parser.parse(line)
        
        assert result is not None

    def test_parse_malformed_line(self) -> None:
        """Test factory handles malformed lines gracefully."""
        parser = LogParser()
        line = ""
        
        result = parser.parse(line)
        
        assert result is not None
