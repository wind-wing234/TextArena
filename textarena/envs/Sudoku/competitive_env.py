import copy
import random
import re
from typing import Any, Dict, List, Optional, Tuple

import textarena as ta
from textarena.envs.Sudoku.env import SudokuEnv
from textarena.envs.Sudoku.renderer import create_board_str


class CompetitiveSudokuEnv(SudokuEnv):
    """Two-player competitive Sudoku with independent board copies.

    Players solve the same puzzle independently. First player to complete their board wins.
    """

    ACTION_PATTERN = re.compile(r"\[\s*(\d+)\s*(?:[,;\s]+)\s*(\d+)\s*(?:[,;\s]+)\s*(\d+)\s*\]")

    def __init__(
        self,
        clues: int = 60,
        max_turns: Optional[int] = 100,
        progress_broadcast_interval: int = 1,
    ):
        super().__init__(clues=clues, max_turns=max_turns)
        self.progress_broadcast_interval = max(1, progress_broadcast_interval)

    def reset(self, num_players: int = 2, seed: Optional[int] = None):
        assert num_players == 2, f"CompetitiveSudokuEnv requires exactly 2 players, got {num_players}"

        if seed is not None:
            random.seed(seed)

        self.state = ta.TwoPlayerState(num_players=2, max_turns=self.max_turns, seed=seed)
        self.full_grid, self.game_board = self._generate_board()

        player_boards = {
            0: copy.deepcopy(self.game_board),
            1: copy.deepcopy(self.game_board),
        }
        total_fillable_cells = sum(1 for r in range(9) for c in range(9) if self.game_board[r][c] == 0)

        game_state = {
            "puzzle_board": copy.deepcopy(self.game_board),
            "player_boards": player_boards,
            "total_fillable_cells": total_fillable_cells,
            "action_count": 0,
        }

        self.state.reset(
            game_state=game_state,
            player_prompt_function=self._generate_player_prompt,
            role_mapping={0: "Player 0", 1: "Player 1"},
        )

        self._broadcast_private_boards()
        for pid in (0, 1):
            self._broadcast_progress(force=True, to_player_id=pid)

    def _generate_player_prompt(self, player_id: int, game_state: Dict[str, Any]) -> str:
        _ = game_state
        return (
            f"You are Player {player_id} in Competitive Sudoku.\n"
            "You and your opponent solve the SAME puzzle independently (separate board copies).\n"
            "First player to fully complete their own board wins.\n\n"
            "Action format:\n"
            "- Submit one or more moves as '[row col num]' (1-indexed), e.g. '[1 3 7] [4 5 9]'.\n"
            "- Comma/semicolon separators are accepted.\n"
            "- If a move in your batch is invalid, processing stops at that move, and earlier valid moves remain.\n\n"
            "Rules:\n"
            "1) Do not overwrite filled cells on YOUR board.\n"
            "2) Only place numbers 1-9 within row/col 1-9.\n"
            "3) Placements must match the hidden Sudoku solution.\n"
            "4) Repeated invalid moves can cause immediate loss.\n"
        )

    def step(self, action: str) -> Tuple[bool, ta.Info]:
        player_id = self.state.current_player_id
        game_state = self.state.game_state
        game_state["action_count"] += 1

        self.state.add_observation(
            message=action,
            observation_type=ta.ObservationType.PLAYER_ACTION,
            from_id=player_id,
            to_id=player_id,
        )

        board = game_state["player_boards"][player_id]
        matches = self.ACTION_PATTERN.findall(action)

        if not matches:
            self.state.set_invalid_move(
                reason=f"Invalid move format. Player {player_id} must use '[row column number]'."
            )
        else:
            any_success = False
            for row_str, col_str, num_str in matches:
                row, col, num = map(int, (row_str, col_str, num_str))
                if row < 1 or row > 9 or col < 1 or col > 9 or num < 1 or num > 9:
                    self.state.set_invalid_move(
                        reason=(
                            f"Invalid move. Player {player_id} attempted to place {num} at ({row}, {col}), "
                            "which is out of bounds."
                        )
                    )
                    break

                row_idx, col_idx = row - 1, col - 1
                if board[row_idx][col_idx] != 0:
                    self.state.set_invalid_move(
                        reason=(
                            f"Invalid move. Player {player_id} attempted to overwrite an already-filled "
                            f"cell ({row}, {col}) on their board."
                        )
                    )
                    break

                if self._is_move_correct(row_idx, col_idx, num):
                    board[row_idx][col_idx] = num
                    any_success = True
                    if self._is_board_complete(board):
                        self.state.set_winner(
                            player_id=player_id,
                            reason=f"Player {player_id} completed the Sudoku first and wins.",
                        )
                        self.state.add_observation(
                            message=f"Player {player_id} completed their Sudoku board first and wins!",
                            observation_type=ta.ObservationType.GAME_MESSAGE,
                            from_id=ta.GAME_ID,
                            to_id=-1,
                        )
                        break
                else:
                    self.state.set_invalid_move(
                        reason=(
                            f"Invalid move. Player {player_id} attempted to place {num} at ({row}, {col}), "
                            "which violates Sudoku solution constraints."
                        )
                    )
                    break

            if any_success:
                self._add_player_board_observation(player_id=player_id)

        self._broadcast_progress(to_player_id=player_id)

        if self.state.check_turn_limit() and not self.state.done:
            self.state.set_draw(
                reason="Turn limit reached before either player completed the Sudoku puzzle."
            )

        return self.state.step()

    def _is_board_complete(self, board: List[List[int]]) -> bool:
        for i in range(9):
            for j in range(9):
                if board[i][j] != self.full_grid[i][j]:
                    return False
        return True

    def _get_correct_fill_count(self, board: List[List[int]]) -> int:
        correct = 0
        for i in range(9):
            for j in range(9):
                if self.game_board[i][j] == 0 and board[i][j] == self.full_grid[i][j]:
                    correct += 1
        return correct

    def _broadcast_progress(self, force: bool = False, to_player_id: Optional[int] = None) -> None:
        if not force:
            action_count = self.state.game_state["action_count"]
            if action_count % self.progress_broadcast_interval != 0:
                return

        board0 = self.state.game_state["player_boards"][0]
        board1 = self.state.game_state["player_boards"][1]
        total = max(1, self.state.game_state["total_fillable_cells"])
        p0 = self._get_correct_fill_count(board0)
        p1 = self._get_correct_fill_count(board1)

        if to_player_id is None:
            to_player_id = self.state.current_player_id

        self.state.add_observation(
            message=(
                "Progress update:\n"
                f"- Player 0: {p0}/{total} ({(100.0 * p0 / total):.1f}%)\n"
                f"- Player 1: {p1}/{total} ({(100.0 * p1 / total):.1f}%)"
            ),
            observation_type=ta.ObservationType.GAME_MESSAGE,
            from_id=ta.GAME_ID,
            to_id=to_player_id,
        )

    def _build_player_board_message(self, player_id: int) -> str:
        board = self._get_grid_string_with_indices(self.state.game_state["player_boards"][player_id])
        return f"Your board:\n{board}"

    def _add_player_board_observation(self, player_id: int) -> None:
        self.state.add_observation(
            message=self._build_player_board_message(player_id=player_id),
            observation_type=ta.ObservationType.GAME_BOARD,
            from_id=ta.GAME_ID,
            to_id=player_id,
        )

    def _broadcast_private_boards(self) -> None:
        for pid in (0, 1):
            self._add_player_board_observation(player_id=pid)

    def get_board_str(self) -> str:
        pid = self.state.current_player_id
        board = create_board_str(self.state.game_state["player_boards"][pid])
        return f"Current player ({pid}) board:\n{board}"
