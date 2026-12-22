import unittest
from unittest.mock import Mock, patch

import chess

from arena import play_game
from match import TimedAgent
from template_agent.agent_templates import TranspositionTable
from template_agent.core import ModularMinimaxAgent
from template_agent.ordering import HistoryOrdering
from template_agent.tt import NoTT, SimpleDictTT


MOVES = ("f3", "e5", "g4", "Qh4#")


class LifecycleAgent:
    """A table-free agent with its own game-start work, without the base class."""

    def __init__(self, name, events):
        self.name = name
        self.events = events
        self.game_starts = 0
        self.moves_played = ["previous game"]

    def new_game(self):
        self.game_starts += 1
        self.moves_played.clear()
        self.events.append("start:" + self.name)

    def select_move(self, board, **kwargs):
        self.events.append("move:" + self.name)
        move = board.parse_san(MOVES[len(board.move_stack)])
        self.moves_played.append(move)
        return move


class ScriptedTTAgent(ModularMinimaxAgent):
    def __init__(self):
        super().__init__(depth=1, tt=SimpleDictTT(), seed=7)
        self.game_starts = 0
        self.start_sizes = []
        self.move_sizes = []
        self.moves_played = ["previous game"]

    def new_game(self):
        super().new_game()
        self.game_starts += 1
        self.start_sizes.append(self.tt.size())
        self.moves_played.clear()

    def select_move(self, board, **kwargs):
        self.move_sizes.append(self.tt.size())
        move = board.parse_san(MOVES[len(board.move_stack)])
        self.moves_played.append(move)
        self.tt.store(board, root_color=board.turn, depth=1,
                      value=0.0, flag="EXACT", best_move=move)
        return move


class GameLifecycleTests(unittest.TestCase):
    def test_clear_discards_scores_and_hints_for_both_colors(self):
        table = SimpleDictTT()
        board = chess.Board()
        for color in (chess.WHITE, chess.BLACK):
            table.store(board, root_color=color, depth=2,
                        value=3.0, flag="EXACT",
                        best_move=chess.Move.from_uci("g1f3"))
        self.assertEqual(table.size(), 2)

        table.clear()
        self.assertEqual(table.size(), 0)
        for color in (chess.WHITE, chess.BLACK):
            probe = table.probe(board, root_color=color, depth=1,
                                alpha=float("-inf"), beta=float("inf"))
            self.assertFalse(probe.hit)
            self.assertIsNone(probe.value)
            self.assertIsNone(probe.best_move_hint)
        table.clear()
        self.assertEqual(table.size(), 0)

    def test_tableless_agent_skips_tt_clear_and_preserves_random_state(self):
        agent = ModularMinimaxAgent(seed=7)
        self.assertIsInstance(agent.tt, NoTT)
        agent._rng.random()
        random_state = agent._rng.getstate()
        with patch.object(agent.tt, "clear", side_effect=AssertionError("NoTT cleared")) as clear:
            agent.new_game()
            clear.assert_not_called()
        self.assertEqual(agent._rng.getstate(), random_state)

    def test_custom_transposition_table_owns_its_game_start_actions(self):
        table = Mock(spec=TranspositionTable)
        agent = ModularMinimaxAgent(tt=table)
        agent.new_game()
        table.new_game.assert_called_once_with()
        table.clear.assert_not_called()
        self.assertIs(agent.tt, table)

    def test_shared_strategy_receives_one_game_start_notification(self):
        strategy = Mock(spec=["new_game"])
        agent = ModularMinimaxAgent(evaluator=strategy, ordering=strategy)
        agent.new_game()
        strategy.new_game.assert_called_once_with()

    def test_replaced_strategy_receives_notification_instead_of_old_strategy(self):
        old_table = SimpleDictTT()
        new_table = SimpleDictTT()
        for table in (old_table, new_table):
            table.store(chess.Board(), root_color=chess.WHITE, depth=1,
                        value=0.0, flag="EXACT",
                        best_move=chess.Move.from_uci("g1f3"))
        agent = ModularMinimaxAgent(tt=old_table)
        agent.tt = new_table

        agent.new_game()

        self.assertEqual(old_table.size(), 1)
        self.assertEqual(new_table.size(), 0)

    def test_existing_ordering_history_is_not_reset(self):
        ordering = HistoryOrdering()
        move = chess.Move.from_uci("g1f3")
        ordering.on_cutoff(board=chess.Board(), root_color=chess.WHITE,
                           move=move, cutoff="beta", depth=1)
        agent = ModularMinimaxAgent(ordering=ordering)

        agent.new_game()

        self.assertEqual(ordering._history_count(chess.WHITE, move), 1)

    def test_other_game_start_actions_run_before_callbacks_and_moves(self):
        events = []
        white = LifecycleAgent("white", events)
        black = LifecycleAgent("black", events)
        result = play_game(
            white, black, quiet=True,
            on_root=lambda *args: events.append("root"),
        )

        self.assertEqual(events[:3], ["start:white", "start:black", "root"])
        self.assertEqual(result["termination"], "checkmate")
        for agent in (white, black):
            self.assertEqual(agent.game_starts, 1)
            self.assertEqual(len(agent.moves_played), 2)
            self.assertNotIn("previous game", agent.moves_played)

    def test_wrapped_agents_clear_between_games_and_reuse_within_games(self):
        agents = (ScriptedTTAgent(), ScriptedTTAgent())
        tables = [agent.tt for agent in agents]
        random_states = []
        for agent in agents:
            for color in (chess.WHITE, chess.BLACK):
                agent.tt.store(chess.Board(), root_color=color, depth=3,
                               value=99.0, flag="EXACT",
                               best_move=chess.Move.from_uci("g1f3"))
            agent._rng.random()
            random_states.append(agent._rng.getstate())
        white, black = (TimedAgent(agent) for agent in agents)

        first = play_game(white, black, quiet=True)
        for agent in agents:
            self.assertEqual(agent.tt.size(), 2)
            self.assertEqual(agent.move_sizes, [0, 1])
        second = play_game(black, white, quiet=True)

        self.assertEqual(first["termination"], "checkmate")
        self.assertEqual(second["termination"], "checkmate")
        for agent, table, random_state in zip(agents, tables, random_states):
            self.assertEqual(agent.game_starts, 2)
            self.assertEqual(agent.start_sizes, [0, 0])
            self.assertEqual(agent.move_sizes, [0, 1, 0, 1])
            self.assertEqual(len(agent.moves_played), 2)
            self.assertIs(agent.tt, table)
            self.assertEqual(agent._rng.getstate(), random_state)
        self.assertEqual(white.move_count, 4)
        self.assertEqual(black.move_count, 4)

    def test_shared_agent_is_notified_once_even_through_two_wrappers(self):
        for wrapped in (False, True):
            with self.subTest(wrapped=wrapped):
                agent = LifecycleAgent("shared", [])
                white = TimedAgent(agent) if wrapped else agent
                black = TimedAgent(agent) if wrapped else agent
                result = play_game(white, black, quiet=True)

                self.assertEqual(result["termination"], "checkmate")
                self.assertEqual(agent.game_starts, 1)
                self.assertEqual(len(agent.moves_played), 4)


if __name__ == "__main__":
    unittest.main()
