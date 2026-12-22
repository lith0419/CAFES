"""Content-derived asset URLs for both packaged Web surfaces."""

from __future__ import annotations

import hashlib
import re
from functools import wraps
from importlib import resources

_ASSETS = re.compile(
    r'(?P<attr>\b(?:src|href)=")(?P<prefix>(?:\.\./|/)?)(?:'
    + r'(?P<study>computational-study/assets/)|(?P<task>assets/))'
    + r'(?P<name>[\w.-]+\.(?:js|css))(?:\?[^"\s]*)?"'
)


def version_asset_urls(html: str) -> str:
    def replace(match):
        package = (
            'computational_study_agent.web_assets'
            if match['study']
            else 'pyscf_agent.web_assets'
        )
        # Read the content each time: file times and sizes can hide an edit.
        content = resources.files(package).joinpath(match['name']).read_bytes()
        version = hashlib.sha256(content).hexdigest()[:12]
        return f'{match["attr"]}{match["prefix"]}{match["study"] or match["task"]}{match["name"]}?v={version}"'

    return _ASSETS.sub(replace, html)


def versioned_assets(render):
    @wraps(render)
    def wrapped(*args, **kwargs):
        return version_asset_urls(render(*args, **kwargs))

    return wrapped
