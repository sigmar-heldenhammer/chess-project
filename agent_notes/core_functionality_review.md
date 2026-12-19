# Core functionality review on G:

Reviewed the working files under `G:\projects\chess`. No access to D: was needed.
No application code, existing game output, or league records were changed.

The ordinary human-versus-agent path and direct agent-versus-agent game loop
work. The modular search package and all twelve graphical piece assets are
present. There are nevertheless reproducible defects in search correctness,
league integration, live interaction, and game recording. Successful play of
one game does not exercise these paths.

## Verification performed

- All 28 existing unittest tests passed using Python 3.13.5 from
  `C:\Users\Judson\anaconda3\python.exe`, with bytecode writes disabled.
- All 41 Python files at the project root, in `template_agent`, and in `tests`
  parsed successfully. This check did not include notebooks or archived code.
- All twelve SVG assets parsed as XML and loaded through the real renderer.
- A scripted CLI human game and a scripted GUI human game both reached
  checkmate. GUI verification used the SDL dummy driver and injected mouse
  positions through the input adapter; it was not a manual visual usability test.
- Basic minimax versus quiescence minimax completed a full game at depth 1,
  with seven legal plies, seven update callbacks, and a matching, parseable PGN.
- All six exported preset factories selected legal moves for both colors at
  shallow depth and preserved their input boards. Quiescence was limited to -1.
- A two-game `play_match` run completed and assigned the alternating-color
  scores correctly, with file output disabled.
- Initial GUI rendering, promotion selection, and resizing worked once Conda's
  `Library\bin` directory was on the process DLL search path.
- The local HTTP handler served `viewer.html` and `board.svg` successfully.
  `write_svg` produced valid SVG and the correct FEN using in-memory outputs.
- Targeted reproductions confirmed the defects below. Existing PGN/SVG/FEN
  files were not overwritten by these checks.

## Highest-priority findings

### 1. The Git object database is incomplete

`git diff --stat` fails because an indexed object cannot be read. Read-only
`git fsck --full --no-reflogs` reports many missing blobs and an invalid index
cache-tree reference. `HEAD` points to an unborn branch, so there is no current
commit available as a baseline.

For example, `.gitignore` exists as a working file, but its indexed blob
`7c97574e0212ad182541f03f0b91f09ee2328d9b` is missing. This distinguishes missing
Git objects from missing working files. The current Git directory cannot be
relied on for restoration or comparison. Preserve the working files, including
the ignored `images` directory, in an independent backup before repository
repair. This review did not change or repair Git metadata.

### 2. Random tie selection can choose an inferior move

Locations: [core.py](G:/projects/chess/template_agent/core.py:289),
[preset defaults](G:/projects/chess/template_agent/presets.py:137).

Alpha-beta child searches can return bounds after a cutoff. The parent treats
an equal returned value as a proven tie and includes that move in `best_pvs`.
Randomization can then choose a move whose actual score is worse. Every preset
enables randomized ties.

Reproduction using the actual evaluation preset: play
`e4 e5 Nf3 Nc6 Bc4 Nf6 d3 Bc5`, construct `make_eval_minimax(depth=2)`, set
`random.seed(1)`, and select White's move. It chooses `a2a4`, reporting
`-0.0267857142857143`. Independent full-window searches score that move
`-0.29464285714285715`; `h2h3` achieves the reported best value.

Only randomize among moves proved equal by exact searches, or re-search
candidate ties before accepting them. This affects playing strength and
comparisons between agents even when all moves remain legal.

### 3. Transposition-table results can be incorrect

Locations: [lookup](G:/projects/chess/template_agent/core.py:196),
[storage](G:/projects/chess/template_agent/core.py:345).

Both lookup and storage compare `ctx.root_color` with the string `"WHITE"`.
The actual values are `chess.WHITE` and `chess.BLACK`, which are booleans.
Both colors therefore take the negation branch. Same-perspective reuse can
appear correct because the negations cancel; reuse across perspectives fails.
A material-only reproduction returned `+9` from a cached Black-perspective
search where a fresh search returned `-9`.

Separately, entries default to `EXACT` whenever the current node itself does
not cut off. That is insufficient for a result outside the original search
window. A controlled fail-low search cached `5` as `EXACT`; a subsequent
full-window lookup returned `5`, while a fresh full-window search returned `0`.

Use a defined score perspective, derive bound flags from the original window,
and test table-enabled searches against uncached searches, including color
changes. The TT and history presets enable this table; the default CLI/GUI
quiescence preset uses `NoTT`.

### 4. The league cannot instantiate its configured agents

Locations: [imports and registry](G:/projects/chess/league.py:30),
[skip behavior](G:/projects/chess/league.py:295),
[demo](G:/projects/chess/run_league_demo.py:16).

Every value in `AGENT_REGISTRY` is currently `None`. The imported standalone
modules are absent from the root; similarly named implementations are under
`archive-agents`, which is not the expected import location. All nine rows in
`agents.csv` refer to these old class names. The modular factories are not
registered. League runs therefore print warnings and skip games.

Register the modular factories and migrate stored agent names/parameters, or
deliberately restore a supported compatibility layer. Direct `play_match`
with instantiated modular agents works, so this is specifically a league
integration failure.

### 5. GUI events are not processed during engine search

Locations: [synchronous arena call](G:/projects/chess/arena.py:58),
[human-only pump](G:/projects/chess/human_gui_agent.py:203),
[app loop](G:/projects/chess/play_gui.py:260).

The human agent pumps input, but engine agents do not. A complete GUI
agent-versus-agent game performed zero calls to `pygame.event.get`. Position
draws occur, but close/resize/input events are not processed during the game.
Human-versus-agent play also pauses interaction for each engine search.

An application-owned event loop with engine work off the UI thread/process,
or cooperative search yielding, is needed for responsive live viewing.

## Other functional gaps

### 6. Time forfeits leave the displayed board and PGN inconsistent

Location: [arena.py](G:/projects/chess/arena.py:75).

The move is pushed and `on_update` runs before checking the clock. On timeout,
the loop breaks before adding that move to the PGN. A controlled first-move
timeout returned one ply and displayed that move, but exported zero PGN plies.
Rendering and callback I/O are also charged against the mover's time.

Measure the move-selection interval with a monotonic clock and resolve timeout
before publishing the move. Search also has no deadline/cancellation checks:
the iterative driver completes its requested depths regardless of time left,
so a stalled agent can block the game indefinitely.

### 7. Published extension interfaces disagree with their callers

Locations: [Agent contract](G:/projects/chess/agents.py:13),
[arena call](G:/projects/chess/arena.py:58),
[LeafPolicy contract](G:/projects/chess/template_agent/agent_templates.py:93),
[leaf call](G:/projects/chess/template_agent/core.py:188).

`arena` always passes `orig_time`, which is absent from the `agents.Agent`
signature. A custom agent implementing exactly that signature raises
`TypeError`. A second base class in `agent.py` includes the parameter, making
the contract ambiguous.

The declared `LeafPolicy.leaf_value(ctx, evaluator)` receives a third
`ordering` argument from the core. A policy implementing the declared protocol
also raises `TypeError`. Built-in implementations hide both mismatches.

### 8. Browser live updates are not connected to match play

Locations: [play_match API](G:/projects/chess/match.py:61),
[face_off](G:/projects/chess/face_off.py:28),
[SVG writer](G:/projects/chess/play_human.py:20),
[server root](G:/projects/chess/live_view.py:13).

Only `play_human.py` wires the SVG/FEN writer into `on_update`. `play_match`
exposes no update callback, so `face_off.py` does not update the browser board.
The CLI writer also does not publish the initial position, allowing the
previous game's final position to remain visible until the first move.
It writes relative to the working directory, whereas the server always reads
relative to the script directory. Launching from another directory can leave
the viewer displaying an unrelated stale file.

Expose an update hook through match orchestration, publish the initial state,
and share a defined output directory with the viewer.

### 9. Human-as-Black configuration only flips the board

Location: [player construction](G:/projects/chess/play_gui.py:526).

Setting `PlayerConfig(human_color=chess.BLACK)` with default factories still
assigns `HumanGUIAgent` to White and the engine to Black. The perspective flips,
but the player assignment does not. Build players from the configured human
color as well as using it for orientation.

### 10. GUI startup depends on an undocumented native DLL environment

Location: [SVG loading](G:/projects/chess/board_renderer.py:131).

The Anaconda interpreter can import pygame and find CairoSVG, but the initial
GUI draw fails with `OSError` when the native Cairo DLL is not discoverable.
Adding `C:\Users\Judson\anaconda3\Library\bin` to the child process's DLL
search path allowed all assets to render. No installed packages were changed.
The existing missing-image fallback does not handle this native-library error.

There is no root dependency/environment manifest or README covering setup.
Document the Python environment, native Cairo dependency, and launch method;
include the piece assets in a dependable backup/distribution process.
`images/` is ignored by Git and has no tracked files, although all twelve assets
are present in the current working directory.

### 11. Tracker cleanup and self-play output can lose diagnostics

Locations: [arena cleanup](G:/projects/chess/arena.py:105),
[tracker filename](G:/projects/chess/template_agent/trackers.py:30).

`for agent in agents` iterates dictionary keys (colors), so arena's tracker
cleanup never reaches the players. A complete game with tracker spies produced
zero flush calls. `play_match` independently flushes in a `finally` block, so
its normal tracker cleanup works despite this arena defect.

Tracker filenames contain agent name and game ID but omit color. Two players
with the same agent name in one game write the same file in mode `w`; the
second write replaces the first. Include color or a distinct player identity.

### 12. Concession and abnormal agent returns are not explicit outcomes

Locations: [GUI concession](G:/projects/chess/human_gui_agent.py:194),
[UI-only correction](G:/projects/chess/play_gui.py:574),
[illegal-move handling](G:/projects/chess/arena.py:67).

Concession returns a null move. Arena records `illegal move by White: 0000`
and exports that termination to PGN. The GUI subsequently changes only its
post-game view to `concession`; the returned payload and PGN retain the illegal
move label. A custom agent returning `None` raises `AttributeError` rather
than producing a controlled outcome. An agent exception likewise aborts the
game without a finalized PGN. Add explicit resignation/cancellation semantics
and a defined policy for invalid agent output.

### 13. Some public exports and standalone scripts are broken

- [Package exports](G:/projects/chess/template_agent/__init__.py:25) list
  `made_eval_minimax`; `from template_agent import *` raises `AttributeError`.
  Named imports used by the working entry points succeed.
- [match.py](G:/projects/chess/match.py:156) uses `RandomAgent` without importing
  or defining it, so running that script directly fails.
- [id_agent.py](G:/projects/chess/id_agent.py:9) imports missing `history_agent`.
  The modular `make_id_minimax` path works and is separate from this older file.
- [face_off.py](G:/projects/chess/face_off.py:28) starts a 40-game match at import
  time. Add a main guard before treating it as an importable utility.

## Limits and suggested next work

No D: files were read or written. Without a trusted source copy or a complete
Git object database, successful parsing and execution cannot establish that
every transferred file is byte-for-byte intact. This was a core functionality
review, not a checksum audit of notebooks, match archives, or historical data.
Default depth-3/quiescence-minus-3 performance was not benchmarked.

Preserve the G: working files first. Then address exact search/tie handling and
TT correctness before using results to compare agent strength; restore league
integration and responsive live display; and align agent contracts, clock
handling, outcomes, and diagnostic output. Add focused regression coverage for
these paths: the current 28 tests pass because they largely exercise display
data and post-game presentation, rather than complete game/search behavior.
