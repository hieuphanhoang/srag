"""SRAG LLM Package — Phase 1 stubs (SD.md §4) + Phase 2 enrichment classes.

Contains: base, factory, ollama_provider, anthropic_provider, enricher.
Provides the LLM abstraction for enrichment, rewrite, and rerank stages.

Import from the submodules directly (e.g. ``from llm.factory import
create_llm_provider``), not from this package root — keeping this file free
of imports means loading one submodule doesn't pull in every provider SDK.
"""

from __future__ import annotations
