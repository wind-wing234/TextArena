"""
Competitive Wordle Environment

A two-player competitive version of Wordle where players take turns guessing a secret word.
The first player to guess correctly wins. If neither guesses within the turn limit, it's a draw.

Features:
- Two visibility modes: feedback_visible=True (opponent sees your feedback) or False (hidden)
- Configurable first player via first_player parameter
- Shared guess history tracked in game_state
"""

import re
import random
from typing import Optional, Tuple, List, Dict, Any

import textarena as ta
from textarena.envs.Wordle.utils import (
    load_word_list,
    create_dictionary,
    evaluate_guess,
    check_word,
)


class CompetitiveWordleEnv(ta.Env):
    """
    Two-player competitive Wordle environment.

    Players take turns guessing a shared secret word. The first to guess correctly wins.
    If the total number of guesses reaches num_guesses without a winner, it's a draw.

    Args:
        word_length: Length of the secret word (default: 5)
        num_guesses: Total number of guesses allowed (default: 6)
        feedback_visible: If True, opponents can see each other's feedback.
                         If False, only the guess is visible, feedback is hidden.
        first_player: Which player goes first (0 or 1, default: 0)
        hardcore: If True, uses the full English word list instead of basic words
    """

    def __init__(
        self,
        word_length: int = 5,
        num_guesses: int = 6,
        feedback_visible: bool = True,
        first_player: int = 0,
        hardcore: bool = False
    ):
        super().__init__()
        self.word_length = word_length
        self.num_guesses = num_guesses
        self.feedback_visible = feedback_visible
        self.first_player = first_player
        self.word_list = load_word_list(word_length=word_length, hardcore=hardcore)
        self.dictionary = create_dictionary()

    def _check_word(self, word: str) -> bool:
        """Check if the word is a valid English word."""
        return check_word(word, self.dictionary, self.word_list)

    def reset(self, num_players: int = 2, seed: Optional[int] = None):
        """Reset the environment for a new game."""
        assert num_players == 2, f"CompetitiveWordleEnv requires exactly 2 players, got {num_players}"

        if seed is not None:
            random.seed(seed)

        self.state = ta.TwoPlayerState(num_players=2, seed=seed)

        game_state = {
            "secret_word": random.choice(self.word_list),
            "guess_history": [],  # List of (player_id, word, feedback)
            "word_length": self.word_length,
            "num_guesses": self.num_guesses,
            "feedback_visible": self.feedback_visible,
            "total_guesses": 0,
        }

        self.state.reset(
            game_state=game_state,
            player_prompt_function=self._generate_player_prompt,
            role_mapping={0: "Player 0", 1: "Player 1"}
        )

        # Set the first player
        self.state.manually_set_current_player_id(self.first_player)

    def _generate_player_prompt(self, player_id: int, game_state: Dict[str, Any]) -> str:
        """Generate the initial prompt for a player."""
        visibility_info = (
            "You can see your opponent's guesses and their feedback."
            if game_state['feedback_visible']
            else "You can see your opponent's guesses, but their feedback is hidden."
        )

        return (
            f"You are playing Competitive Wordle as Player {player_id}.\n"
            f"A secret {game_state['word_length']}-letter word has been chosen. "
            f"You and your opponent take turns guessing.\n"
            f"The first player to guess the word correctly wins!\n"
            f"Total guesses allowed: {game_state['num_guesses']}.\n\n"
            f"{visibility_info}\n\n"
            "For each guess, wrap your word in square brackets (e.g., '[apple]').\n"
            "Feedback for each letter:\n"
            "  - G (green): correct letter in the correct position\n"
            "  - Y (yellow): letter exists in the word but in the wrong position\n"
            "  - X (wrong): letter is not in the word\n\n"
            "Enter your guess when it's your turn.\n"
        )

    def step(self, action: str) -> Tuple[bool, ta.Info]:
        """Process a player's action (guess)."""
        player_id = self.state.current_player_id
        game_state = self.state.game_state

        # Record the player's action
        self.state.add_observation(
            message=action,
            observation_type=ta.ObservationType.PLAYER_ACTION,
            from_id=player_id,
            to_id=-1
        )

        # Parse the guess from the action
        match = re.search(r"\[(\w+)\]", action)

        if match is None:
            self.state.set_invalid_move(
                reason="Invalid format. Please wrap your guess in square brackets, e.g., '[apple]'."
            )
            return self.state.step()

        word = match.group(1).lower()

        # Validate word length
        if len(word) != game_state["word_length"]:
            self.state.set_invalid_move(
                reason=f"Your word must be exactly {game_state['word_length']} letters."
            )
            return self.state.step()

        # Check if word was already guessed by this player
        player_previous_words = [
            w for pid, w, _ in game_state["guess_history"] if pid == player_id
        ]
        if word in player_previous_words:
            self.state.set_invalid_move(
                reason=f"You have already guessed '{word}' before. Please try a different word."
            )
            return self.state.step()

        # Check if it's a valid English word
        if not self._check_word(word):
            self.state.set_invalid_move(
                reason=f"'{word}' is not a valid English word."
            )
            return self.state.step()

        # Evaluate the guess using shared utility
        feedback = evaluate_guess(word, game_state["secret_word"], self.word_length)

        # Record in history
        game_state["guess_history"].append((player_id, word, feedback))
        game_state["total_guesses"] += 1

        # Prepare feedback display
        feedback_str = " ".join(feedback)
        word_display = " ".join(word.upper())

        # Check for win condition
        if all(f == "G" for f in feedback):
            # Current player wins!
            self.state.set_winner(
                player_id=player_id,
                reason=f"Player {player_id} guessed the word '{word}' correctly and wins!"
            )
            # Notify both players
            self.state.add_observation(
                message=f"Player {player_id} guessed [{word}] correctly!\n{word_display}\n{feedback_str}\nPlayer {player_id} WINS!",
                observation_type=ta.ObservationType.GAME_MESSAGE,
                from_id=-1,
                to_id=-1
            )
            return self.state.step()

        # Calculate remaining guesses
        remaining_guesses = game_state["num_guesses"] - game_state["total_guesses"]

        # Notify current player (always sees their own feedback)
        current_player_msg = (
            f"You guessed [{word}].\n"
            f"Feedback:\n{word_display}\n{feedback_str}\n"
            f"Remaining guesses: {remaining_guesses}"
        )
        self.state.add_observation(
            message=current_player_msg,
            observation_type=ta.ObservationType.GAME_MESSAGE,
            from_id=-1,
            to_id=player_id
        )

        # Notify opponent based on visibility settings
        opponent_id = 1 - player_id
        if game_state["feedback_visible"]:
            opponent_msg = (
                f"Player {player_id} guessed [{word}].\n"
                f"Feedback:\n{word_display}\n{feedback_str}\n"
                f"Remaining guesses: {remaining_guesses}"
            )
        else:
            opponent_msg = (
                f"Player {player_id} guessed [{word}]. (Feedback hidden)\n"
                f"Remaining guesses: {remaining_guesses}"
            )

        self.state.add_observation(
            message=opponent_msg,
            observation_type=ta.ObservationType.GAME_MESSAGE,
            from_id=-1,
            to_id=opponent_id
        )

        # Check if max guesses reached
        if game_state["total_guesses"] >= game_state["num_guesses"]:
            secret = game_state["secret_word"]
            self.state.set_draw(
                reason=f"Maximum guesses reached. Neither player guessed the word. The secret word was: '{secret}'."
            )
            self.state.add_observation(
                message=f"Game Over! The secret word was: '{secret}'",
                observation_type=ta.ObservationType.GAME_MESSAGE,
                from_id=-1,
                to_id=-1
            )
            return self.state.step()

        # Continue game, switch to next player
        return self.state.step(rotate_player=True)

    def get_board_str(self) -> str:
        """Return a string representation of the game board."""
        history = self.state.game_state.get("guess_history", [])
        if not history:
            return "No guesses yet."

        output = []
        for player_id, word, feedback in history:
            word_row = " ".join(word.upper())
            feedback_row = " ".join(feedback)
            output.append(f"Player {player_id}: {word_row}\n           {feedback_row}")

        return "\n".join(output)
