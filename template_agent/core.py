# modular_search_agent.py
# First-draft “Strategy + Template” minimax framework:
# - One canonical alpha-beta search loop (no duplication)
# - Pluggable strategies: Evaluation, Terminal, Leaf, MoveSelection(+Ordering hooks), TT, Depth policy
# - Defaults implement a basic minimax agent equivalent in spirit to your current MinimaxAgent
#
# Notes:
# - This is a framework draft: intentionally conservative and readable.
# - It supports TT + history hooks structurally, but by default uses NoTT + basic ordering.
# - PV is always constructed by the search loop (TT returns only hints / cached scores, never PV).

from __future__ import annotations

from typing import Optional, List, Any

from game_lifecycle import perform_new_game_actions

from .agent_templates import (
    SearchContext,
    SearchResult,
    Evaluator,
    CutoffKind,
    TTFlag,
    TerminalPolicy,
    LeafPolicy,
    OrderingPolicy,
    TranspositionTable,
    DepthPolicy,
    SearchDriver,
)
from .evals import MaterialEvaluator
from .terminals import DefaultTerminal
from .leaves import DepthZeroLeaf
from .ordering import ActivityOrdering
from .move_selection import MoveSelectionPolicy, DefaultMoveSelection
from .tt import NoTT
from .depth import NoDepthAdjustment
from .search_drivers import SingleDepthDriver
from .trackers import SearchTracker

import random

import chess

try:
    import chess.polyglot
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "minimax_agent_tt.py requires python-chess with polyglot support."
    ) from e

try:
    # In your repo you likely have this.
    from agents import Agent  # type: ignore
except Exception:  # pragma: no cover
    class Agent:  # fallback so the file is importable standalone
        def new_game(self) -> None:
            pass


# ----------------------------
# The modular search agent (single canonical loop)
# ----------------------------

class ModularMinimaxAgent(Agent):
    """
    A configurable alpha-beta minimax agent.

    Strategies:
      - evaluator: static evaluation (non-terminal)
      - terminal: mate/draw/claim logic
      - leaf: depth handling
      - move_selection: move filtering/selection + move ordering
      - ordering: move ordering + optional on_cutoff hook, used by move_selection
      - randomize_ordering: shuffle equal ordering priorities at the root
      - tt: transposition table probe/store (NoTT by default)
      - depth_policy: time-based effective depth (NoDepthAdjustment by default)
    """
    def __init__(
        self,
        *,
        depth: int = 3,
        driver: Optional[SearchDriver] = None,
        evaluator: Optional[Evaluator] = None,
        terminal: Optional[TerminalPolicy] = None,
        leaf: Optional[LeafPolicy] = None,
        ordering: Optional[OrderingPolicy] = None,
        move_selection: Optional[MoveSelectionPolicy] = None,
        tt: Optional[TranspositionTable] = None,
        depth_policy: Optional[DepthPolicy] = None,
        randomize_ordering: bool = False,
        randomize_ties: bool = False,
        seed: Optional[int] = None,
        name: str = "ModularMinimaxAgent",
        **kwargs: Any,
    ):
        super().__init__()  # if Agent base has init; harmless otherwise

        self.name = name
        self.depth = int(depth)
        self.driver: SearchDriver = driver or SingleDepthDriver()
        self.evaluator: Evaluator = evaluator or MaterialEvaluator()
        self.terminal: TerminalPolicy = terminal or DefaultTerminal()
        self.leaf: LeafPolicy = leaf or DepthZeroLeaf()
        self.ordering: OrderingPolicy = ordering or ActivityOrdering()
        self.move_selection: MoveSelectionPolicy = move_selection or DefaultMoveSelection(self.ordering)
        self.tt: TranspositionTable = tt or NoTT()
        self.depth_policy: DepthPolicy = depth_policy or NoDepthAdjustment()
        self.tracker: Optional[SearchTracker] = None

        self.randomize_ordering = bool(randomize_ordering)
        self.randomize_ties = bool(randomize_ties)
        self._rng = random.Random(seed)

        # Last-search diagnostics (kept compatible with your current style)
        self.last_root_best_move: Optional[chess.Move] = None
        self.last_root_score: Optional[float] = None
        self.last_root_pv: List[chess.Move] = []

    # ---- public API expected by arena ----
    def new_game(self) -> None:
        """Notify configured strategies; overrides should call super().new_game()."""
        super().new_game()
        perform_new_game_actions((
            self.driver,
            self.evaluator,
            self.terminal,
            self.leaf,
            self.ordering,
            self.move_selection,
            self.tt,
            self.depth_policy,
        ))

    def select_move(
        self,
        board: chess.Board,
        *,
        color: Optional[chess.Color] = None,
        time_left: Optional[float] = None,
        orig_time: Optional[float] = None,
        **kwargs: Any,
    ) -> chess.Move:
        root_color = board.turn if color is None else color

        eff_depth = self.depth_policy.effective_depth(
            depth=self.depth,
            orig_time=orig_time,
            time_left=time_left,
        )

        # Track the move number.
        self._tracking_move_number = kwargs.get("move_number", board.fullmove_number)

        # Root search.
        def make_ctx(d: int) -> SearchContext:
            return SearchContext(
                board=board,
                root_color=root_color,
                maximizing=True,
                depth=d,
                alpha=float("-inf"),
                beta=float("+inf"),
                time_left=time_left,
                orig_time=orig_time,
                ply_from_root=0,
            )

        res = self.driver.run(max_depth=eff_depth, make_ctx=make_ctx, search=self._search)

        # Choose root move.
        if not res.pv:
            # Fallback: no PV. This can happen if no searched move improves on stand-pat,
            # or if no legal moves are available.
            moves = list(board.legal_moves)
            if not moves:
                raise ValueError("No legal moves available.")
            move = moves[0]
            self.last_root_best_move = move
            self.last_root_score = res.value
            self.last_root_pv = []
            return move

        best_move = res.pv[0]
        self.last_root_best_move = best_move
        self.last_root_score = res.value
        self.last_root_pv = list(res.pv)
        return best_move

    # ---- canonical alpha-beta loop (do not duplicate in subclasses) ----
    def _search(self, ctx: SearchContext) -> SearchResult:
        board = ctx.board

        # Track what's happening.
        if self.tracker is not None:
            self.tracker.record(
                move_number=self._tracking_move_number,
                depth=ctx.depth,
            )

        # 1) Terminal check (history-aware). Do this before TT.
        term = self.terminal.terminal_value(board, ctx.root_color, self.evaluator)
        if term is not None:
            return SearchResult(value=term, pv=[], cutoff="none", best_move=None)

        # 2) Leaf check. Do this before TT.
        leaf_val = self.leaf.leaf_value(ctx, self.evaluator, self.ordering)
        if leaf_val is not None:
            return SearchResult(value=leaf_val, pv=[], cutoff="none", best_move=None)

        # 3) Use the TT only at internal nodes, keeping root searches uncached.
        tt = self.tt if ctx.ply_from_root > 0 else NoTT()
        alpha_original = ctx.alpha
        beta_original = ctx.beta
        tt_probe = tt.probe(
            board,
            root_color=ctx.root_color,
            depth=ctx.depth,
            alpha=alpha_original,
            beta=beta_original,
        )
        tt_hint = tt_probe.best_move_hint
        can_reuse_tt = (
            tt_probe.hit
            and tt_probe.value is not None
            and tt_probe.flag == "EXACT"
        )
        tt_draw_risk = can_reuse_tt and board.can_claim_threefold_repetition()
        if can_reuse_tt and not tt_draw_risk and tt_hint is not None:
            board.push(tt_hint)
            try:
                tt_draw_risk = board.can_claim_threefold_repetition()
            finally:
                board.pop()

        # Only reuse exact scores when no move can claim threefold repetition.
        if can_reuse_tt and not tt_draw_risk:
            return SearchResult(
                value=tt_probe.value,
                pv=[tt_probe.best_move_hint],
                cutoff="none",
                best_move=tt_hint,
            )

        # 4) Generate and select/order moves.
        moves = list(board.legal_moves)
        selection = self.move_selection.select_moves(
            board,
            moves,
            depth=ctx.depth,
            ply_from_root=ctx.ply_from_root,
            tt_move_hint=tt_hint,
            rng=self._rng if self.randomize_ordering and ctx.ply_from_root == 0 else None,
        )
        ordered = selection.moves

        alpha = alpha_original
        beta = beta_original
        cutoff_kind: CutoffKind = "none"

        # 5) Optional stand-pat candidate for selective search.
        #
        # If a MoveSelectionPolicy searches only a subset of legal moves, stand-pat acts as
        # a generic proxy for omitted quiet/non-selected continuations. This is deliberately
        # not quiescence-specific. Stand-pat is disabled while in check because the side to
        # move must respond to check.
        stand_pat: Optional[float] = None
        if selection.is_selective and not board.is_check():
            stand_pat = self.evaluator.evaluate(board, ctx.root_color)

            if ctx.maximizing:
                if stand_pat >= beta:
                    return SearchResult(value=stand_pat, pv=[], cutoff="beta", best_move=None)
                if stand_pat > alpha:
                    alpha = stand_pat
            else:
                if stand_pat <= alpha:
                    return SearchResult(value=stand_pat, pv=[], cutoff="alpha", best_move=None)
                if stand_pat < beta:
                    beta = stand_pat

        if not ordered:
            # If selection produced no moves, terminal_value should have caught real
            # no-legal-move terminal states. For selective search, use stand-pat when
            # available; otherwise keep a safe static-eval fallback.
            val = stand_pat
            if val is None:
                val = self.evaluator.evaluate(board, ctx.root_color)
            return SearchResult(value=val, pv=[], cutoff="none", best_move=None)

        # 6) Recurse.
        if stand_pat is not None:
            best_val = stand_pat
            best_pvs: List[List[chess.Move]] = [[]]
        else:
            best_val = float("-inf") if ctx.maximizing else float("+inf")
            best_pvs = []

        best_move: Optional[chess.Move] = None

        for mv in ordered:
            board.push(mv)
            try:
                child_ctx = SearchContext(
                    board=board,
                    root_color=ctx.root_color,
                    maximizing=not ctx.maximizing,
                    depth=ctx.depth - 1,
                    alpha=alpha,
                    beta=beta,
                    time_left=ctx.time_left,
                    orig_time=ctx.orig_time,
                    ply_from_root=ctx.ply_from_root + 1,
                )
                child_res = self._search(child_ctx)
            finally:
                board.pop()

            child_val = child_res.value
            child_pv = child_res.pv

            pv_here = [mv] + child_pv

            if ctx.maximizing:
                if child_val > best_val:
                    best_val = child_val
                    best_move = mv
                    best_pvs = [pv_here]
                elif child_val == best_val:
                    best_pvs.append(pv_here)

                # alpha update
                if best_val > alpha:
                    alpha = best_val

                # beta cutoff
                if alpha >= beta:
                    cutoff_kind = "beta"
                    self.move_selection.on_cutoff(
                        board=ctx.board,
                        root_color=ctx.root_color,
                        move=mv,
                        cutoff=cutoff_kind,
                        depth=ctx.depth,
                    )
                    break

            else:
                if child_val < best_val:
                    best_val = child_val
                    best_move = mv
                    best_pvs = [pv_here]
                elif child_val == best_val:
                    best_pvs.append(pv_here)

                # beta update (minimizer tightens beta)
                if best_val < beta:
                    beta = best_val

                # alpha cutoff
                if alpha >= beta:
                    cutoff_kind = "alpha"
                    self.move_selection.on_cutoff(
                        board=ctx.board,
                        root_color=ctx.root_color,
                        move=mv,
                        cutoff=cutoff_kind,
                        depth=ctx.depth,
                    )
                    break

        # Choose PV among ties (optional randomization).
        if not best_pvs:
            best_pv: List[chess.Move] = []
        else:
            best_pv = self._rng.choice(best_pvs) if self.randomize_ties else best_pvs[0]

        # 7) Classify against the original window, in root_color's perspective.
        # Even without a local cutoff, child bounds can leave this node's value
        # outside that window; such a result is not exact.
        # NOTE: If you later use TT with selective search, consider whether selective-node
        # results should be stored differently from full-width exact results.
        stored_flag: TTFlag
        if best_val <= alpha_original:
            stored_flag = "UPPER"
        elif best_val >= beta_original:
            stored_flag = "LOWER"
        else:
            stored_flag = "EXACT"

        tt.store(
            board=ctx.board,
            root_color=ctx.root_color,
            depth=ctx.depth,
            value=best_val,
            flag=stored_flag,
            best_move=best_move,
        )

        return SearchResult(value=best_val, pv=best_pv, cutoff=cutoff_kind, best_move=best_move)
