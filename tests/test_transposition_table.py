import unittest

import chess

from template_agent.agent_templates import SearchContext
from template_agent.core import ModularMinimaxAgent
from template_agent.evals import MaterialEvaluator
from template_agent.presets import make_tt_minimax
from template_agent.tt import NoTT, SimpleDictTT


class StableOrdering:
    def order_moves(self, board, moves, depth, **kwargs):
        return sorted(moves, key=lambda move: move.uci())

    def on_cutoff(self, **kwargs):
        pass


class CountingMaterialEvaluator(MaterialEvaluator):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def evaluate(self, board, root_color):
        self.calls += 1
        return super().evaluate(board, root_color)


class ControlledEvaluator:
    """One misleading first reply exposes bounds propagated from children."""

    def evaluate(self, board, root_color):
        path = [move.uci() for move in board.move_stack]
        value = 5.0 if path == ["a2a3", "a7a5"] else 0.0
        return value if root_color == chess.WHITE else -value


class RootDependentEvaluator:
    def evaluate(self, board, root_color):
        return 3.0 if root_color == chess.WHITE else 7.0


class TranspositionTableTests(unittest.TestCase):
    MATERIAL_FEN = "7k/8/8/8/8/8/Q7/K7 w - - 0 1"

    def make_agent(self, *, tt=None, evaluator=None, depth=1):
        return ModularMinimaxAgent(
            depth=depth,
            tt=SimpleDictTT() if tt is None else tt,
            evaluator=MaterialEvaluator() if evaluator is None else evaluator,
            ordering=StableOrdering(),
            randomize_ordering=False,
            randomize_ties=False,
        )

    def search(self, agent, board, *, root_color=chess.WHITE, depth=1,
               alpha=float("-inf"), beta=float("inf")):
        before = board.fen(), list(board.move_stack)
        result = agent._search(SearchContext(
            board=board,
            root_color=root_color,
            maximizing=board.turn == root_color,
            depth=depth,
            alpha=alpha,
            beta=beta,
            ply_from_root=1,
        ))
        self.assertEqual((board.fen(), board.move_stack), before)
        return result

    def probe(self, table, board, root_color, depth=1):
        return table.probe(
            board, root_color=root_color, depth=depth,
            alpha=float("-inf"), beta=float("inf"),
        )

    def test_table_keeps_both_score_perspectives(self):
        board = chess.Board(self.MATERIAL_FEN)
        table = SimpleDictTT()
        move = chess.Move.from_uci("a1b1")
        table.store(board, root_color=chess.WHITE, depth=1,
                    value=9.0, flag="EXACT", best_move=move)
        self.assertFalse(self.probe(table, board, chess.BLACK).hit)

        table.store(board, root_color=chess.BLACK, depth=1,
                    value=-9.0, flag="LOWER", best_move=move)
        self.assertEqual(table.size(), 2)
        for color, value, flag in ((chess.WHITE, 9.0, "EXACT"),
                                   (chess.BLACK, -9.0, "LOWER")):
            with self.subTest(color=color):
                probe = self.probe(table, board, color)
                self.assertTrue(probe.hit)
                self.assertEqual(probe.value, value)
                self.assertEqual(probe.flag, flag)
                self.assertEqual(probe.best_move_hint, move)

    def test_search_reuses_scores_only_for_the_matching_root_color(self):
        board = chess.Board(self.MATERIAL_FEN)
        for first in (chess.WHITE, chess.BLACK):
            evaluator = CountingMaterialEvaluator()
            agent = self.make_agent(evaluator=evaluator)
            seen = set()
            for color in (first, not first, first, not first):
                with self.subTest(first=first, color=color):
                    calls = evaluator.calls
                    result = self.search(agent, board, root_color=color)
                    fresh = self.search(self.make_agent(tt=NoTT()), board,
                                        root_color=color)
                    self.assertEqual(result.value, fresh.value)
                    self.assertEqual(result.value, 9.0 if color == chess.WHITE else -9.0)
                    if color in seen:
                        self.assertEqual(evaluator.calls, calls)
                    else:
                        self.assertGreater(evaluator.calls, calls)
                    seen.add(color)

    def test_public_move_selection_after_color_change(self):
        board = chess.Board(self.MATERIAL_FEN)
        evaluator = CountingMaterialEvaluator()
        agent = self.make_agent(evaluator=evaluator, depth=2)
        self.assertIn(agent.select_move(board), board.legal_moves)

        board.push_uci("a1b1")
        self.assertTrue(self.probe(agent.tt, board, chess.WHITE).hit)
        self.assertFalse(self.probe(agent.tt, board, chess.BLACK).hit)
        before = board.fen(), list(board.move_stack)
        agent.depth = 1
        move = agent.select_move(board)
        fresh = self.make_agent(tt=NoTT())
        fresh.select_move(board)
        self.assertEqual(agent.last_root_score, fresh.last_root_score)
        self.assertEqual(agent.last_root_score, -9.0)
        self.assertIn(move, board.legal_moves)

        calls = evaluator.calls
        self.assertEqual(agent.select_move(board), move)
        self.assertGreater(evaluator.calls, calls)
        self.assertEqual((board.fen(), board.move_stack), before)

    def test_root_ignores_cached_scores_and_does_not_overwrite_root_entry(self):
        for moves in ((), ("e2e4", "e7e5")):
            with self.subTest(moves=moves):
                board = chess.Board()
                for move in moves:
                    board.push_uci(move)
                before = board.fen(), list(board.move_stack)
                agent = self.make_agent(depth=2)
                hint = chess.Move.from_uci("h2h3")
                agent.tt.store(board, root_color=board.turn, depth=2,
                               value=99.0, flag="EXACT", best_move=hint)
                fresh = self.make_agent(tt=NoTT(), depth=2)

                self.assertEqual(agent.select_move(board), fresh.select_move(board))
                self.assertEqual(agent.last_root_score, fresh.last_root_score)
                self.assertNotEqual(agent.last_root_score, 99.0)
                root_entry = self.probe(agent.tt, board, board.turn, depth=2)
                self.assertEqual(root_entry.value, 99.0)
                self.assertEqual(root_entry.best_move_hint, hint)
                self.assertGreater(agent.tt.size(), 1)
                self.assertEqual((board.fen(), board.move_stack), before)

    def test_exact_hit_is_rejected_when_an_alternative_move_draws(self):
        board = chess.Board("6nk/8/8/8/8/8/Q7/KN6 w - - 0 1")
        for move in ("b1c3", "g8f6", "c3b1", "f6g8",
                     "b1c3", "g8f6", "c3b1"):
            board.push_uci(move)
        self.assertFalse(board.is_repetition(3))
        self.assertTrue(board.can_claim_threefold_repetition())
        hint = chess.Move.from_uci("h8h7")
        board.push(hint)
        try:
            self.assertFalse(board.can_claim_threefold_repetition())
        finally:
            board.pop()

        agent = self.make_agent()
        agent.tt.store(board, root_color=chess.WHITE, depth=1,
                       value=9.0, flag="EXACT", best_move=hint)
        result = self.search(agent, board)
        fresh = self.search(self.make_agent(tt=NoTT()), board)

        self.assertEqual(result.value, fresh.value)
        self.assertEqual(result.value, 0.0)
        self.assertEqual(result.best_move, chess.Move.from_uci("f6g8"))

    def test_scores_do_not_assume_opposite_evaluations_for_colors(self):
        board = chess.Board()
        agent = self.make_agent(evaluator=RootDependentEvaluator())
        for color, expected in ((chess.WHITE, 3.0), (chess.BLACK, 7.0),
                                (chess.WHITE, 3.0), (chess.BLACK, 7.0)):
            with self.subTest(color=color):
                self.assertEqual(self.search(agent, board, root_color=color).value, expected)

    def test_bound_flags_respect_window_edges_for_both_colors(self):
        board = chess.Board(self.MATERIAL_FEN)
        for color in (chess.WHITE, chess.BLACK):
            score = 9.0 if color == chess.WHITE else -9.0
            windows = (
                (score - 1, score + 1, "EXACT"),
                (score, score + 1, "UPPER"),
                (score - 1, score, "LOWER"),
                (score + 1, score + 2, "UPPER"),
                (score - 2, score - 1, "LOWER"),
            )
            for alpha, beta, flag in windows:
                with self.subTest(color=color, alpha=alpha, beta=beta):
                    agent = self.make_agent()
                    result = self.search(agent, board, root_color=color,
                                         alpha=alpha, beta=beta)
                    self.assertEqual(result.value, score)
                    probe = self.probe(agent.tt, board, color)
                    self.assertTrue(probe.hit)
                    self.assertEqual(probe.flag, flag)
                    self.assertEqual(probe.value, score)

    def test_non_cutoff_bounds_are_not_reused_as_exact(self):
        board = chess.Board()
        cases = (
            (chess.WHITE, 10.0, 20.0, 5.0, "UPPER"),
            (chess.BLACK, -20.0, -10.0, -5.0, "LOWER"),
        )
        for color, alpha, beta, narrow_value, flag in cases:
            with self.subTest(color=color):
                agent = self.make_agent(evaluator=ControlledEvaluator())
                narrow = self.search(agent, board, root_color=color, depth=2,
                                     alpha=alpha, beta=beta)
                self.assertEqual(narrow.value, narrow_value)
                self.assertEqual(narrow.cutoff, "none")
                self.assertEqual(self.probe(agent.tt, board, color, depth=2).flag, flag)

                cached = self.search(agent, board, root_color=color, depth=2)
                fresh = self.search(
                    self.make_agent(tt=NoTT(), evaluator=ControlledEvaluator()),
                    board, root_color=color, depth=2,
                )
                self.assertEqual(cached.value, fresh.value)
                self.assertEqual(cached.value, 0.0)
                self.assertEqual(self.probe(agent.tt, board, color, depth=2).flag, "EXACT")

    def test_tt_preset_full_search_after_narrow_window(self):
        board = chess.Board()
        for color, alpha, beta, flag in (
            (chess.WHITE, 10.0, 20.0, "UPPER"),
            (chess.BLACK, -20.0, -10.0, "LOWER"),
        ):
            with self.subTest(color=color):
                agent = make_tt_minimax(depth=2)
                agent.randomize_ordering = False
                narrow = self.search(agent, board, root_color=color, depth=2,
                                     alpha=alpha, beta=beta)
                self.assertEqual(self.probe(agent.tt, board, color, depth=2).flag, flag)

                cached = self.search(agent, board, root_color=color, depth=2)
                fresh_agent = make_tt_minimax(depth=2)
                fresh_agent.randomize_ordering = False
                fresh_agent.tt = NoTT()
                fresh = self.search(fresh_agent, board, root_color=color, depth=2)
                self.assertNotAlmostEqual(narrow.value, fresh.value)
                self.assertAlmostEqual(cached.value, fresh.value)
                self.assertIn(cached.best_move, board.legal_moves)


if __name__ == "__main__":
    unittest.main()
