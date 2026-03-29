"""Log parser module for parsing various log formats."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass
class ParsedLogEntry:
    """Represents a parsed log entry."""
    timestamp: datetime | None
    level: str
    message: str
    raw: str
    line_number: int
    numeric_fields: dict[str, float]


class JSONLogParser:
    """Parser for JSON-formatted logs."""

    TIMESTAMP_KEYS = ("timestamp", "time", "ts", "@timestamp", "datetime", "date")
    LEVEL_KEYS = ("level", "severity", "log_level", "loglevel", "lvl")
    MESSAGE_KEYS = ("message", "msg", "text", "log", "body")

    def parse(self, line: str) -> ParsedLogEntry | None:
        """Parse a JSON log line."""
        try:
            data = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            return None

        if not isinstance(data, dict):
            return None

        timestamp = self._extract_timestamp(data)
        level = self._extract_level(data)
        message = self._extract_message(data)
        numeric_fields = self._extract_numeric_fields(data)

        return ParsedLogEntry(
            timestamp=timestamp,
            level=level,
            message=message,
            raw=line,
            line_number=0,
            numeric_fields=numeric_fields,
        )

    def _extract_timestamp(self, data: dict) -> datetime | None:
        for key in self.TIMESTAMP_KEYS:
            if key in data:
                value = data[key]
                if isinstance(value, (int, float)):
                    try:
                        return datetime.fromtimestamp(value if value > 1e10 else value * 1000)
                    except (ValueError, OSError):
                        continue
                elif isinstance(value, str):
                    return self._parse_timestamp_string(value)
        return None

    def _parse_timestamp_string(self, value: str) -> datetime | None:
        formats = [
            "%Y-%m-%dT%H:%M:%S.%fZ",
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%d %H:%M:%S",
        ]
        for fmt in formats:
            try:
                return datetime.strptime(value.replace("+00:00", "").replace("Z", ""), fmt)
            except ValueError:
                continue
        return None

    def _extract_level(self, data: dict) -> str:
        for key in self.LEVEL_KEYS:
            if key in data:
                return str(data[key]).upper()
        return "INFO"

    def _extract_message(self, data: dict) -> str:
        for key in self.MESSAGE_KEYS:
            if key in data:
                return str(data[key])
        return json.dumps(data)

    def _extract_numeric_fields(self, data: dict) -> dict[str, float]:
        result = {}
        for key, value in data.items():
            if isinstance(value, (int, float)) and key not in (*self.TIMESTAMP_KEYS, *self.LEVEL_KEYS):
                result[key] = float(value)
        return result


class SyslogParser:
    """Parser for syslog format."""

    SYSLOG_PATTERN = re.compile(
        r"^(\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s+"
        r"(\S+)\s+"
        r"(\S+?)(?:\[\d+\])?:\s*(.*)$"
    )

    def parse(self, line: str) -> ParsedLogEntry | None:
        """Parse a syslog line."""
        line = line.strip()
        match = self.SYSLOG_PATTERN.match(line)

        if not match:
            return None

        ts_str, hostname, service, message = match.groups()
        level = self._extract_level_from_message(message)

        return ParsedLogEntry(
            timestamp=self._parse_syslog_timestamp(ts_str),
            level=level,
            message=message,
            raw=line,
            line_number=0,
            numeric_fields={},
        )

    def _parse_syslog_timestamp(self, value: str) -> datetime:
        try:
            current_year = datetime.now().year
            return datetime.strptime(f"{current_year} {value}", "%Y %b %d %H:%M:%S")
        except ValueError:
            return datetime.now()

    def _extract_level_from_message(self, message: str) -> str:
        level_pattern = re.compile(r"\b(DEBUG|INFO|WARN(?:ING)?|ERROR|FATAL|CRITICAL|TRACE)\b", re.IGNORECASE)
        match = level_pattern.search(message)
        if match:
            level = match.group(1).upper()
            if level == "WARNING":
                level = "WARN"
            return level
        # Check for common error indicators
        if "failed" in message.lower() or "error" in message.lower():
            return "ERROR"
        return "INFO"


class TextLogParser:
    """Parser for plain text logs."""

    LEVEL_PATTERN = re.compile(r"\b(DEBUG|INFO|WARN(?:ING)?|ERROR|FATAL|CRITICAL|TRACE)\b", re.IGNORECASE)
    TIMESTAMP_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})")

    def parse(self, line: str) -> ParsedLogEntry | None:
        """Parse a plain text log line."""
        line = line.strip()
        if not line:
            return None

        level = self._extract_level_from_message(line)
        timestamp = self._extract_timestamp(line)

        return ParsedLogEntry(
            timestamp=timestamp,
            level=level,
            message=line,
            raw=line,
            line_number=0,
            numeric_fields={},
        )

    def _extract_level_from_message(self, message: str) -> str:
        # First check for common error indicators
        if "failed" in message.lower() or "exception" in message.lower() or "crash" in message.lower():
            return "ERROR"
        
        match = self.LEVEL_PATTERN.search(message)
        if match:
            level = match.group(1).upper()
            if level == "WARNING":
                level = "WARN"
            return level
        return "INFO"

    def _extract_timestamp(self, line: str) -> datetime | None:
        match = self.TIMESTAMP_PATTERN.match(line)
        if match:
            return self._parse_timestamp_string(match.group(1))
        return None

    def _parse_timestamp_string(self, value: str) -> datetime | None:
        formats = [
            "%Y-%m-%dT%H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%d %H:%M:%S",
        ]
        for fmt in formats:
            try:
                return datetime.strptime(value[:19], fmt)
            except ValueError:
                continue
        return None


class LogParser:
    """Main log parser that auto-detects format."""

    def __init__(self) -> None:
        self.parsers = [
            JSONLogParser(),
            SyslogParser(),
            TextLogParser(),
        ]

    def parse(self, line: str) -> ParsedLogEntry | None:
        """Parse a log line, auto-detecting the format."""
        if not line or not line.strip():
            return ParsedLogEntry(
                timestamp=None,
                level="INFO",
                message="",
                raw=line,
                line_number=0,
                numeric_fields={},
            )

        for parser in self.parsers:
            result = parser.parse(line)
            if result is not None:
                return result

        # Fallback to text parser
        return TextLogParser().parse(line)
