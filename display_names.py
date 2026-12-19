"""Shared display-name helpers for GUI/session presentation."""

UNKNOWN_AGENT_DISPLAY_NAME = "UnknownAgent"


def agent_display_name(agent) -> str:
    """Return the GUI display name for an agent-like object."""
    name = getattr(agent, "name", None)

    if isinstance(name, str):
        name = name.strip()
        if name:
            return name

    return UNKNOWN_AGENT_DISPLAY_NAME


def configured_or_agent_display_name(configured_name, agent) -> str:
    """Prefer a non-empty configured label; otherwise use the agent name."""
    if isinstance(configured_name, str):
        configured_name = configured_name.strip()
        if configured_name:
            return configured_name

    return agent_display_name(agent)
