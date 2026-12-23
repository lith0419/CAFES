"""Public API for LLM-backed request preparation."""

from .constants import (
    LLM_API_KEY_ENV,
    LLM_BASE_URL_ENV,
    LLM_MODEL_ENV,
    LLM_TIMEOUT_ENV,
    _STRUCTURED_OUTPUT_SUPPORT,
)
from .llm import (
    LLMServiceError,
    build_execution_feedback,
    build_result_analysis,
    get_llm_cache_scope,
    llm_request_builder_is_configured,
)
from .prepare import build_prepared_request
from .model_operations import build_model_hamiltonian_operations
from .wiki_candidates import build_wiki_candidates


__all__ = [
    'LLM_API_KEY_ENV',
    'LLM_BASE_URL_ENV',
    'LLM_MODEL_ENV',
    'LLM_TIMEOUT_ENV',
    'LLMServiceError',
    '_STRUCTURED_OUTPUT_SUPPORT',
    'build_execution_feedback',
    'build_model_hamiltonian_operations',
    'build_prepared_request',
    'build_result_analysis',
    'build_wiki_candidates',
    'get_llm_cache_scope',
    'llm_request_builder_is_configured',
]
