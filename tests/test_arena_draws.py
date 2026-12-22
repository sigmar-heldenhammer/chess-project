import io
import unittest

import chess
import chess.pgn

from arena import _played_outcome, describe_termination, play_game


class ScriptedAgent:
    def __init__(self, moves):
        self.moves = moves

    def select_move(self, board, **kwargs):
        return board.parse_san(self.moves[len(board.move_stack)])


class ArenaDrawTests(unittest.TestCase):
    REPETITION_PREFIX = ["Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1"]
    FIFTY_MOVE_FEN = "7k/8/8/8/8/8/P7/KR6 w - - 99 51"

    def play_script(self, moves):
        agent = ScriptedAgent(moves)
        output = io.StringIO()
        positions = []
        result = play_game(
            agent, agent, quiet=True, pgn_out=output,
            on_update=lambda board, move, ply: positions.append(board.copy()),
        )
        game = chess.pgn.read_game(io.StringIO(output.getvalue()))
        self.assertFalse(game.errors)
        self.assertEqual(list(game.mainline_moves()), result["moves"])
        self.assertEqual(game.headers["Result"], result["result"])
        self.assertEqual(game.headers["Termination"], result["termination"])
        return result, positions

    def test_available_repetition_move_can_be_declined(self):
        # Black can repeat with Ng8 on ply 8, but chooses e5 and later mates.
        moves = self.REPETITION_PREFIX + ["e5", "f3", "Ng8", "g4", "Qh4#"]
        result, positions = self.play_script(moves)

        self.assertTrue(positions[6].can_claim_threefold_repetition())
        self.assertFalse(positions[6].is_repetition(3))
        self.assertEqual(result["moves"][7], chess.Move.from_uci("e7e5"))
        self.assertEqual(len(result["moves"]), 12)
        self.assertEqual(result["result"], "0-1")
        self.assertEqual(result["termination"], "checkmate")

    def test_third_occurrence_move_is_played_and_recorded(self):
        result, positions = self.play_script(self.REPETITION_PREFIX + ["Ng8"])

        self.assertEqual(len(result["moves"]), 8)
        self.assertEqual(result["moves"][-1], chess.Move.from_uci("f6g8"))
        self.assertTrue(positions[-1].is_repetition(3))
        self.assertEqual(result["result"], "1/2-1/2")
        self.assertEqual(result["termination"], "threefold repetition")

    def test_fifty_move_rule_uses_the_played_move(self):
        for move in ("b1b2", "a2a3"):
            with self.subTest(move=move):
                board = chess.Board(self.FIFTY_MOVE_FEN)
                self.assertTrue(board.can_claim_fifty_moves())
                self.assertIsNone(_played_outcome(board))
                self.assertEqual(describe_termination(board), "game over")

                board.push_uci(move)
                outcome = _played_outcome(board)
                if move == "b1b2":
                    self.assertEqual(board.halfmove_clock, 100)
                    self.assertEqual(outcome.termination, chess.Termination.FIFTY_MOVES)
                    self.assertEqual(outcome.result(), "1/2-1/2")
                    self.assertEqual(describe_termination(board), "50-move rule")
                else:
                    self.assertEqual(board.halfmove_clock, 0)
                    self.assertIsNone(outcome)

    def test_checkmate_takes_precedence_on_the_hundredth_halfmove(self):
        board = chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 99 51")
        board.push_san("Qg7#")

        self.assertEqual(board.halfmove_clock, 100)
        outcome = _played_outcome(board)
        self.assertEqual(outcome.termination, chess.Termination.CHECKMATE)
        self.assertEqual(outcome.result(), "1-0")
        self.assertEqual(describe_termination(board), "checkmate")


if __name__ == "__main__":
    unittest.main()
