import copy
import random
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import textarena as ta
from textarena.envs.Sudoku.env import SudokuEnv
from textarena.envs.Sudoku.renderer import create_board_str


class CooperativeSudokuEnv(SudokuEnv):
    """Two-player cooperative Sudoku with optional communication and synchronous merge."""

    ACTION_PATTERN = re.compile(r"\[\s*(\d+)\s*(?:[,;\s]+)\s*(\d+)\s*(?:[,;\s]+)\s*(\d+)\s*\]")

    def __init__(
        self,
        clues: int = 60,
        max_turns: Optional[int] = 120,
        enable_communication: bool = True,
        max_communications: int = 2,
    ):
        super().__init__(clues=clues, max_turns=max_turns)
        self.enable_communication = enable_communication
        self.max_communications = max(0, max_communications)

    def reset(self, num_players: int = 2, seed: Optional[int] = None):
        assert num_players == 2, f"CooperativeSudokuEnv requires exactly 2 players, got {num_players}"

        if seed is not None:
            random.seed(seed)

        self.state = ta.TwoPlayerState(num_players=2, max_turns=self.max_turns, seed=seed)
        self.full_grid, self.game_board = self._generate_board()

        total_fillable_cells = sum(1 for r in range(9) for c in range(9) if self.game_board[r][c] == 0)
        starting_phase = (
            "communication"
            if self.enable_communication and self.max_communications > 0
            else "placement_collect"
        )

        game_state = {
            "puzzle_board": copy.deepcopy(self.game_board),
            "board": copy.deepcopy(self.game_board),
            "phase": starting_phase,
            "enable_communication": self.enable_communication,
            "max_communications": self.max_communications,
            "round_comm_count": 0,
            "total_communications": 0,
            "pending_submissions": {0: {}, 1: {}},  # pid -> {(row, col): value}
            "submitted_players": set(),
            "resolved_rounds": 0,
            "conflict_count": 0,
            "total_fillable_cells": total_fillable_cells,
        }

        self.state.reset(
            game_state=game_state,
            player_prompt_function=self._generate_player_prompt,
            role_mapping={0: "Player 0", 1: "Player 1"},
        )

        # Start communication/placement with player 0 for deterministic ordering.
        self.state.manually_set_current_player_id(0)
        self.state.add_observation(
            message=f"Initial shared Sudoku board:\n{self._get_grid_string_with_indices(game_state['board'])}",
            observation_type=ta.ObservationType.GAME_BOARD,
            from_id=ta.GAME_ID,
            to_id=-1,
        )
        self.state.add_observation(
            message=self._phase_message(),
            observation_type=ta.ObservationType.GAME_MESSAGE,
            from_id=ta.GAME_ID,
            to_id=-1,
        )

    def _generate_player_prompt(self, player_id: int, game_state: Dict[str, Any]) -> str:
        communication_section = (
            "Communication is ENABLED. During communication phase, send '<message> ...'.\n"
            f"At most {game_state['max_communications']} communications per round.\n"
            if game_state["enable_communication"] and game_state["max_communications"] > 0
            else "Communication is DISABLED. Game goes directly to placement collection each round.\n"
        )

        return (
            f"You are Player {player_id} in Cooperative Sudoku.\n"
            "You and your teammate share ONE board and must solve it together.\n"
            "Both players submit placement actions, then the environment resolves both submissions synchronously.\n\n"
            "Action format for placements:\n"
            "- One or more entries: '[row col num]' (1-indexed), e.g. '[1 3 7] [4 5 9]'.\n"
            "- Comma/semicolon separators are accepted.\n"
            "- Inside one submission, earlier valid placements are kept; processing stops at first invalid placement.\n\n"
            "Synchronous merge rule:\n"
            "- Same cell + same value from both players: kept.\n"
            "- Same cell + different values from both players: both discarded for that cell.\n\n"
            f"{communication_section}"
        )

    def step(self, action: str) -> Tuple[bool, ta.Info]:
        player_id = self.state.current_player_id
        game_state = self.state.game_state

        self.state.add_observation(
            message=action,
            observation_type=ta.ObservationType.PLAYER_ACTION,
            from_id=player_id,
            to_id=-1,
        )

        phase = game_state["phase"]
        if phase == "communication":
            return self._handle_communication_phase(action=action, player_id=player_id)
        if phase == "placement_collect":
            return self._handle_placement_collect(action=action, player_id=player_id)

        self.state.set_invalid_move(reason=f"Unexpected game phase '{phase}'.")
        return self._finish_step(rotate_player=False)

    def _handle_communication_phase(self, action: str, player_id: int) -> Tuple[bool, ta.Info]:
        game_state = self.state.game_state

        if not (game_state["enable_communication"] and game_state["max_communications"] > 0):
            game_state["phase"] = "placement_collect"
            return self._handle_placement_collect(action=action, player_id=player_id)

        stripped = action.strip()
        is_message = stripped.lower().startswith("<message>")

        if is_message:
            game_state["round_comm_count"] += 1
            game_state["total_communications"] += 1
            remaining = max(0, game_state["max_communications"] - game_state["round_comm_count"])

            self.state.add_observation(
                message=(
                    f"Communication recorded from Player {player_id}. "
                    f"Remaining communications this round: {remaining}."
                ),
                observation_type=ta.ObservationType.GAME_MESSAGE,
                from_id=ta.GAME_ID,
                to_id=-1,
            )

            if game_state["round_comm_count"] >= game_state["max_communications"]:
                self._start_placement_collect()
                return self._finish_step(rotate_player=False)

            self.state.manually_set_current_player_id(1 - player_id)
            return self._finish_step(rotate_player=False)

        # Allow direct transition into placement collection with a placement action.
        if self.ACTION_PATTERN.findall(action):
            self._start_placement_collect()
            self.state.manually_set_current_player_id(player_id)
            return self._handle_placement_collect(action=action, player_id=player_id)

        self.state.set_invalid_move(
            reason="Communication phase expects '<message> ...' or a placement action like '[row col num]'."
        )
        return self._finish_step(rotate_player=False)

    def _handle_placement_collect(self, action: str, player_id: int) -> Tuple[bool, ta.Info]:
        game_state = self.state.game_state
        valid, proposal, reason = self._parse_submission(action=action, player_id=player_id)

        # Keep valid prefix semantics even when this submission hits an invalid move.
        game_state["pending_submissions"][player_id] = proposal

        if not valid:
            self.state.set_invalid_move(reason=reason)
            if self.state.done:
                self._set_team_invalid_outcome(player_id=player_id, reason=reason)
            return self._finish_step(rotate_player=False)

        submitted_players: Set[int] = game_state["submitted_players"]
        submitted_players.add(player_id)

        self.state.add_observation(
            message=(
                f"Player {player_id} submitted {len(proposal)} placement(s) for this round. "
            ),
            observation_type=ta.ObservationType.GAME_MESSAGE,
            from_id=ta.GAME_ID,
            to_id=-1,
        )

        if len(submitted_players) < 2:
            self.state.manually_set_current_player_id(1 - player_id)
            return self._finish_step(rotate_player=False)

        self._resolve_round()

        if self.state.check_turn_limit() and not self.state.done:
            self.state.set_draw(reason="Turn limit reached before the team completed the Sudoku puzzle.")

        if not self.state.done:
            self._start_next_round()

        return self._finish_step(rotate_player=False)

    def _parse_submission(
        self,
        action: str,
        player_id: int,
    ) -> Tuple[bool, Dict[Tuple[int, int], int], str]:
        game_state = self.state.game_state
        matches = self.ACTION_PATTERN.findall(action)
        proposal = dict(game_state["pending_submissions"][player_id])

        if not matches:
            return False, proposal, "Invalid move format. Use one or more '[row column number]' entries."

        board_for_validation = copy.deepcopy(game_state["board"])
        for (r, c), v in proposal.items():
            board_for_validation[r][c] = v

        for row_str, col_str, num_str in matches:
            row, col, num = map(int, (row_str, col_str, num_str))
            if row < 1 or row > 9 or col < 1 or col > 9 or num < 1 or num > 9:
                return (
                    False,
                    proposal,
                    f"Invalid move. Player {player_id} attempted to place {num} at ({row}, {col}), out of bounds.",
                )

            r_idx, c_idx = row - 1, col - 1
            if board_for_validation[r_idx][c_idx] != 0:
                return (
                    False,
                    proposal,
                    f"Invalid move. Player {player_id} attempted to overwrite a filled cell ({row}, {col}).",
                )

            proposal[(r_idx, c_idx)] = num
            board_for_validation[r_idx][c_idx] = num

        return True, proposal, ""

    def _resolve_round(self) -> None:
        game_state = self.state.game_state
        p0 = game_state["pending_submissions"][0]
        p1 = game_state["pending_submissions"][1]

        union_cells = set(p0.keys()) | set(p1.keys())
        accepted: Dict[Tuple[int, int], int] = {}
        conflicts: List[Tuple[int, int, int, int]] = []
        incorrect_entries: List[Tuple[int, int, int, str]] = []

        for cell in union_cells:
            has_0 = cell in p0
            has_1 = cell in p1

            if has_0 and has_1:
                if p0[cell] != p1[cell]:
                    conflicts.append((cell[0], cell[1], p0[cell], p1[cell]))
                    continue
                candidate_value = p0[cell]
                source = "both"
            elif has_0:
                candidate_value = p0[cell]
                source = "player0"
            else:
                candidate_value = p1[cell]
                source = "player1"

            if self._is_move_correct(cell[0], cell[1], candidate_value):
                accepted[cell] = candidate_value
            else:
                incorrect_entries.append((cell[0], cell[1], candidate_value, source))

        for (r, c), v in accepted.items():
            game_state["board"][r][c] = v

        game_state["conflict_count"] += len(conflicts)
        game_state["resolved_rounds"] += 1

        msg_lines = [
            f"Round resolved. Accepted placements: {len(accepted)}.",
            f"Conflicts this round: {len(conflicts)}.",
        ]

        if conflicts:
            msg_lines.append("Conflicting entries discarded:")
            msg_lines.extend(
                f"- Cell ({r + 1}, {c + 1}): Player 0={v0}, Player 1={v1} -> discarded"
                for r, c, v0, v1 in conflicts
            )

        if incorrect_entries:
            msg_lines.append("Incorrect (non-conflicting) entries discarded:")
            msg_lines.extend(
                f"- Cell ({r + 1}, {c + 1}): value={v} from {src} -> discarded"
                for r, c, v, src in incorrect_entries
            )

        self.state.add_observation(
            message="\n".join(msg_lines),
            observation_type=ta.ObservationType.GAME_MESSAGE,
            from_id=ta.GAME_ID,
            to_id=-1,
        )

        self.state.add_observation(
            message=(
                f"Accepted placements this round: {len(accepted)}\n"
                f"Shared board:\n{self._get_grid_string_with_indices(game_state['board'])}"
            ),
            observation_type=ta.ObservationType.GAME_BOARD,
            from_id=ta.GAME_ID,
            to_id=-1,
        )

        if self._is_shared_board_complete(game_state["board"]):
            self._set_team_success_outcome(
                reason=(
                    "Team completed the shared Sudoku puzzle successfully. "
                    f"Resolved rounds: {game_state['resolved_rounds']}, total conflicts: {game_state['conflict_count']}."
                )
            )

    def _start_placement_collect(self) -> None:
        game_state = self.state.game_state
        game_state["phase"] = "placement_collect"
        game_state["pending_submissions"] = {0: {}, 1: {}}
        game_state["submitted_players"] = set()
        self.state.manually_set_current_player_id(0)
        self.state.add_observation(
            message="Phase switched to placement_collect. Player 0 submits first.",
            observation_type=ta.ObservationType.GAME_MESSAGE,
            from_id=ta.GAME_ID,
            to_id=-1,
        )

    def _start_next_round(self) -> None:
        game_state = self.state.game_state
        game_state["pending_submissions"] = {0: {}, 1: {}}
        game_state["submitted_players"] = set()
        game_state["round_comm_count"] = 0

        if game_state["enable_communication"] and game_state["max_communications"] > 0:
            game_state["phase"] = "communication"
        else:
            game_state["phase"] = "placement_collect"

        self.state.manually_set_current_player_id(0)
        self.state.add_observation(
            message=self._phase_message(),
            observation_type=ta.ObservationType.GAME_MESSAGE,
            from_id=ta.GAME_ID,
            to_id=-1,
        )

    def _phase_message(self) -> str:
        game_state = self.state.game_state
        if game_state["phase"] == "communication":
            return (
                "New round phase: communication. "
                f"Up to {game_state['max_communications']} communications before placement collection. "
                "Use '<message> ...' to communicate, or submit a placement like '[row col num]' "
                "to skip communication and start placement collection immediately."
            )
        return "New round phase: placement_collect. Players submit placements for synchronous merge."

    def _is_shared_board_complete(self, board: List[List[int]]) -> bool:
        for i in range(9):
            for j in range(9):
                if board[i][j] != self.full_grid[i][j]:
                    return False
        return True

    def _set_team_success_outcome(self, reason: str) -> None:
        self.state.rewards = {0: 1, 1: 1}
        for pid in range(2):
            self.state.game_info[pid]["reason"] = reason
        self.state.done = True
        self.state.add_observation(
            message=reason,
            observation_type=ta.ObservationType.GAME_MESSAGE,
            from_id=ta.GAME_ID,
            to_id=-1,
        )

    def _set_team_invalid_outcome(self, player_id: int, reason: str) -> None:
        message = f"Team failed due to repeated invalid move by Player {player_id}: {reason}"
        self.state.rewards = {0: -1, 1: -1}
        for pid in range(2):
            self.state.game_info[pid]["reason"] = message
        self.state.done = True
        self.state.add_observation(
            message=message,
            observation_type=ta.ObservationType.GAME_ADMIN,
            from_id=ta.GAME_ID,
            to_id=-1,
        )

    def _finish_step(self, rotate_player: bool) -> Tuple[bool, ta.Info]:
        return self.state.step(rotate_player=rotate_player)

    def get_board_str(self) -> str:
        return create_board_str(self.state.game_state["board"])
