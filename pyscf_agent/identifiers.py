"""Stable run identifiers shared by task and Study preparation."""
from datetime import datetime, timezone
import re
import uuid


def validate_run_id(run_id: str) -> None:
    """Require a single portable Run name; submission and lookup share this rule."""
    if not isinstance(run_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,119}', run_id):
        raise ValueError('run_id must be 1-120 letters, digits, dots, underscores or hyphens, starting with a letter or digit')


def make_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
    return '{0}-{1}'.format(timestamp, uuid.uuid4().hex[:8])
