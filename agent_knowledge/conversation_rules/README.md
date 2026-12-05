# Conversation Rule Inbox

This directory stores rules that emerge during Codex/user work sessions before
they are promoted into the main PySCF Agent wiki.

## Purpose

Use this inbox for:

- New implementation rules agreed during conversation
- UI or planner behavior decisions that are not yet in `sources/`
- Failure cases and fixes worth preserving
- Temporary notes that need maintainer review before becoming wiki material

## Promotion Flow

1. Capture the rule in a dated Markdown file in this directory.
2. Review whether the rule is stable, general, and still true in the codebase.
3. Merge the stable parts into `agent_knowledge/sources/`.
4. Recompile and curate the main wiki.
5. Delete or mark the inbox note as merged.

The planner does not read this directory at runtime. Runtime wiki evidence is
loaded from generated wiki pages or exports after the normal llmwiki flow.

## Suggested Note Format

```markdown
# YYYY-MM-DD Topic

Status: inbox
Merge target: agent_knowledge/sources/<topic>.md

## Rules

- ...

## Rationale

- ...

## Follow-up

- ...
```
