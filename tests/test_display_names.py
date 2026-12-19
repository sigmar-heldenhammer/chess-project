import unittest

from display_names import (
    UNKNOWN_AGENT_DISPLAY_NAME,
    agent_display_name,
    configured_or_agent_display_name,
)
from game_session import GameSession


class AgentWithName:
    def __init__(self, name):
        self.name = name


class AgentWithoutName:
    pass


class DisplayNameTests(unittest.TestCase):
    def test_agent_name_is_used_when_available(self):
        self.assertEqual(
            agent_display_name(AgentWithName("QSearchMinimax")),
            "QSearchMinimax",
        )

    def test_missing_name_defaults_to_unknown_agent(self):
        self.assertEqual(
            agent_display_name(AgentWithoutName()),
            UNKNOWN_AGENT_DISPLAY_NAME,
        )

    def test_none_name_defaults_to_unknown_agent(self):
        self.assertEqual(
            agent_display_name(AgentWithName(None)),
            UNKNOWN_AGENT_DISPLAY_NAME,
        )

    def test_empty_name_defaults_to_unknown_agent(self):
        self.assertEqual(
            agent_display_name(AgentWithName("   ")),
            UNKNOWN_AGENT_DISPLAY_NAME,
        )

    def test_non_empty_configured_name_overrides_agent_name(self):
        self.assertEqual(
            configured_or_agent_display_name(
                "Configured Engine",
                AgentWithName("Agent Name"),
            ),
            "Configured Engine",
        )

    def test_empty_configured_name_falls_back_to_agent_name(self):
        self.assertEqual(
            configured_or_agent_display_name(
                "   ",
                AgentWithName("Agent Name"),
            ),
            "Agent Name",
        )

    def test_game_session_uses_agent_name_fallback(self):
        session = GameSession(
            white=AgentWithName("White Agent"),
            black=AgentWithoutName(),
        )

        self.assertEqual(session.white_display_name, "White Agent")
        self.assertEqual(session.black_display_name, UNKNOWN_AGENT_DISPLAY_NAME)


if __name__ == "__main__":
    unittest.main()
