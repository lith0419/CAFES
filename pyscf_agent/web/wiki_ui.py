"""The independent local Wiki review surface."""

from pathlib import Path

from pyscf_agent.resources.text import read_text_resource
from pyscf_agent.resources.web import versioned_assets


@versioned_assets
def render_wiki_page() -> str:
    return read_text_resource(
        'pyscf_agent.web_assets', 'wiki.html',
        source_dir=Path(__file__).resolve().parents[1] / 'web_assets',
    )
