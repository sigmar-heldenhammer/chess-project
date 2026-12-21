import random
import unittest

import chess

from template_agent.core import ModularMinimaxAgent
from template_agent.move_selection import QuiescentMoveSelection
from template_agent.ordering import ActivityOrdering, BasicOrdering, HistoryOrdering
from template_agent.presets import (
    make_basic_minimax,
    make_eval_minimax,
    make_history_minimax,
    make_id_minimax,
    make_qsearch_agent,
    make_tt_minimax,
)
from template_agent.search_drivers import IterativeDeepeningDriver
from template_agent.terminals import DefaultTerminal


class RecordingOrdering(ActivityOrdering):
    def __init__(self):
        self.calls = []

    def order_moves(self, board, moves, depth, **kwargs):
        self.calls.append((len(board.move_stack), kwargs.get("rng")))
        return super().order_moves(board, moves, depth, **kwargs)


class RandomizedOrderingTests(unittest.TestCase):
    def test_priorities_tt_hint_and_legal_moves_are_preserved(self):
        board = chess.Board("4k3/8/8/3q1n2/4P3/8/8/3RK3 w - - 0 1")
        moves = list(board.legal_moves)
        hint = chess.Move.from_uci("e1f1")
        before = board.fen()
        for ordering in (BasicOrdering(), ActivityOrdering(), HistoryOrdering()):
            if isinstance(ordering, HistoryOrdering):
                for move in moves[::3]:
                    ordering.on_cutoff(
                        board=board, root_color=board.turn, move=move,
                        cutoff="beta", depth=2,
                    )
            for seed in range(8):
                with self.subTest(ordering=type(ordering).__name__, seed=seed):
                    ordered = ordering.order_moves(
                        board, moves, 2, tt_move_hint=hint, rng=random.Random(seed),
                    )
                    self.assertEqual(ordered[0], hint)
                    self.assertCountEqual(ordered, moves)
                    priorities = [ordering._priority(board, move) for move in ordered[1:]]
                    self.assertEqual(priorities, sorted(priorities, reverse=True))
                    self.assertEqual(board.fen(), before)

    def test_seeded_agents_are_reproducible_and_independent(self):
        board = chess.Board()
        global_state = random.getstate()
        first = ModularMinimaxAgent(depth=1, randomize_ordering=True, seed=7)
        second = ModularMinimaxAgent(depth=1, randomize_ordering=True, seed=7)
        expected = [first.select_move(board) for _ in range(12)]
        actual = []
        for seed in range(12):
            unrelated = ModularMinimaxAgent(depth=1, randomize_ordering=True, seed=seed)
            unrelated.select_move(board)
            actual.append(second.select_move(board))
        self.assertEqual(actual, expected)
        self.assertGreater(len(set(actual)), 1)
        self.assertEqual(random.getstate(), global_state)
        self.assertEqual(board.fen(), chess.STARTING_FEN)

    def test_ordering_randomization_can_be_disabled(self):
        board = chess.Board()
        agent = ModularMinimaxAgent(depth=2, randomize_ordering=False, seed=7)
        self.assertEqual([agent.select_move(board) for _ in range(3)],
                         [chess.Move.from_uci("g1h3")] * 3)

    def test_only_roots_receive_randomness_in_iterative_deepening(self):
        board = chess.Board()
        board.push_san("e4")
        ordering = RecordingOrdering()
        agent = ModularMinimaxAgent(
            depth=2, ordering=ordering, driver=IterativeDeepeningDriver(),
            randomize_ordering=True, seed=7,
        )
        agent.select_move(board)
        self.assertEqual([ply for ply, rng in ordering.calls if rng is not None], [1, 1])
        self.assertTrue(any(ply > 1 for ply, _ in ordering.calls))
        self.assertTrue(all(rng is None for ply, rng in ordering.calls if ply > 1))
        self.assertEqual(len(board.move_stack), 1)

    def test_quiescent_selection_forwards_randomness_in_each_phase(self):
        tactical = chess.Board("4k3/8/8/3q1n2/4P3/8/8/3RK3 w - - 0 1")
        in_check = chess.Board("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")
        for board, depth in ((tactical, 1), (tactical, 0), (in_check, 0)):
            with self.subTest(fen=board.fen(), depth=depth):
                ordering = RecordingOrdering()
                selection = QuiescentMoveSelection(ordering)
                rng = random.Random(7)
                selected = selection.select_moves(board, list(board.legal_moves), depth, rng=rng)
                self.assertIs(ordering.calls[0][1], rng)
                self.assertTrue(selected.moves)
                self.assertTrue(all(move in board.legal_moves for move in selected.moves))

    def test_false_ties_do_not_allow_repetition_or_mate_in_one(self):
        # Games 8, 9, and 1 from the recorded randomized match. Keep the histories
        # so a claimable repetition is evaluated exactly as it was during play.
        positions = (
            ("""d4 Na6 a4 c6 f3 b6 b3 Nb8 Be3 h5 Bd2 e6 g3 Qf6 Bh3 Qxd4
                Nc3 Qf6 Bxe6 Qxe6 h3 Ba6 Rc1 d6 b4 Nd7 Ra1 Rd8 f4 Qf6 g4
                hxg4 Kf2 Qd4+ e3 Qxb4 Qxg4 Ndf6 Qd1 Rh4 e4 Rh6 Qe1 Rh8
                Kg3 Ke7 Qe3 Nh5+ Kg2 Rh6 Nge2 Rg6+ Kf2 Bxe2 Kxe2 Qc4+
                Ke1 f6 Nb1 Qxc2 Bb4 Nh6 Na3 Qxa4 Bxd6+ Kxd6 Qd3+ Ke7 Qf3
                Qa5+ Kf2 Qd2+ Kf1 Nxf4 h4 Ne6 h5 Rg5 e5 Rxe5 Qxc6 Qd3+
                Kg1 Qg3+ Kf1 Qd3+ Kg2""", 9.25),
            ("""Nh3 a6 Rg1 Nc6 Nf4 f5 g3 Nh6 f3 Nf7 Nc3 Rg8 Nb1 Nb4 h3
                b6 Nc3 Nh8 Rg2 Rb8 Nh5 g6 Nf4 g5 Nh5 Nf7 Rg1 Rh8 f4 gxf4
                Nxf4 Rg8 e3 a5 Rb1 Bb7 g4 fxg4 hxg4 Nh6 a4 Qc8 Nh5 Bc6
                d4 Ba8 Nb5 c6 Na7 Qb7 Nxc6 Nxc6 Bd2 e5 Nf6+ Kd8 Nxg8 Nxg8
                d5 Nce7 d6 Ng6 Bc4 Nh6 Ra1 Bxd6 g5 Nf5 Bb3 Bf8 c4 Bg7
                Ra2 Ke7 Ra1 Rg8 Ra3 Bf8 c5 Rg7 cxb6 Qxb6 Bc4 Qxb2 Bb4+
                Qxb4+ Kf2 Qxa3 Ke2 Qxe3+ Kf1 Qh3+ Ke1 Qe3+ Kf1 Qh3+ Ke2""", 11.25),
            ("""h3 g6 g3 a5 Bg2 Ra7 e3 b6 h4 c5 Nc3 d6 Rh2 Ra6 Qe2 Ra7
                Qc4 Bf5 Qb5+ Nc6 Bxc6+ Bd7 Bxd7+ Rxd7 Qb3 g5 hxg5 e5 Nd5
                Qxg5 Nxb6 Re7 Qb5+ Kd8 Qxa5 f5 Qa8+ Kc7 Qxf8 Kxb6 Qd8+
                Kb5 Qb8+ Ka6 Qxd6+ Ka5 Qxc5+""", -12.25),
        )
        for moves, expected in positions:
            board = chess.Board()
            for san in moves.split():
                board.push_san(san)
            for seed in range(8):
                with self.subTest(expected=expected, seed=seed):
                    agent = ModularMinimaxAgent(
                        depth=2, terminal=DefaultTerminal(draw_contempt=0.1),
                        randomize_ordering=True, seed=seed,
                    )
                    before = board.fen()
                    root_color = board.turn
                    selected = agent.select_move(board)
                    self.assertEqual(board.fen(), before)
                    self.assertEqual(agent.last_root_score, expected)
                    child = board.copy()
                    child.push(selected)
                    scores = []
                    for reply in list(child.legal_moves):
                        child.push(reply)
                        terminal = agent.terminal.terminal_value(child, root_color, agent.evaluator)
                        scores.append(terminal if terminal is not None else
                                      agent.evaluator.evaluate(child, root_color))
                        child.pop()
                    self.assertEqual(min(scores), expected)

    def test_all_presets_enable_ordering_randomness_and_disable_random_ties(self):
        for factory in (make_basic_minimax, make_eval_minimax, make_tt_minimax,
                        make_history_minimax, make_id_minimax, make_qsearch_agent):
            with self.subTest(factory=factory.__name__):
                agent = factory(depth=1)
                self.assertTrue(agent.randomize_ordering)
                self.assertFalse(agent.randomize_ties)


if __name__ == "__main__":
    unittest.main()
