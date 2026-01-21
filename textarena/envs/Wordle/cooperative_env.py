"""
Cooperative Wordle Environment

A two-player cooperative version of Wordle where players work together to guess a secret word.
Features a communication phase where players can exchange hints before guessing.

Features:
- Communication phase with message exchange using <message> prefix
- Guessing phase with [word] format
- Non-guesser initiates communication each round
- Both players win or lose together
- Configurable max communications per round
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


class CooperativeWordleEnv(ta.Env):
    """
    Two-player cooperative Wordle environment.

    Players take turns being the "guesser" and work together to guess the secret word.
    Before each guess, there's a communication phase where players can exchange hints.

    Args:
        word_length: Length of the secret word (default: 5)
        num_guesses: Total number of guesses allowed (default: 6)
        max_communications: Maximum communications per round (default: 3)
        hardcore: If True, uses the full English word list instead of basic words
    """

    def __init__(
        self,
        word_length: int = 5,
        num_guesses: int = 6,
        max_communications: int = 3,
        hardcore: bool = False
    ):
        super().__init__()
        self.word_length = word_length
        self.num_guesses = num_guesses
        self.max_communications = max_communications
        self.word_list = load_word_list(word_length=word_length, hardcore=hardcore)
        self.dictionary = create_dictionary()

    def _check_word(self, word: str) -> bool:
        """Check if the word is a valid English word."""
        return check_word(word, self.dictionary, self.word_list)

    def reset(self, num_players: int = 2, seed: Optional[int] = None):
        """Reset the environment for a new game."""
        assert num_players == 2, f"CooperativeWordleEnv requires exactly 2 players, got {num_players}"

        if seed is not None:
            random.seed(seed)

        self.state = ta.TwoPlayerState(num_players=2, seed=seed)

        game_state = {
            "secret_word": random.choice(self.word_list),
            "guess_history": [],  # List of (guesser_id, word, feedback)
            "word_length": self.word_length,
            "num_guesses": self.num_guesses,
            "max_communications": self.max_communications,
            "total_guesses": 0,
            "total_communications": 0,
            # Round-specific state
            "current_guesser": 0,  # Who guesses this round (alternates)
            "phase": "communication",  # "communication" or "guessing"
            "round_comm_count": 0,  # Communications in current round
        }

        self.state.reset(
            game_state=game_state,
            player_prompt_function=self._generate_player_prompt,
            role_mapping={0: "Player 0", 1: "Player 1"}
        )

        # Start with non-guesser (player 1) for communication phase
        self.state.manually_set_current_player_id(1)

    def _generate_player_prompt(self, player_id: int, game_state: Dict[str, Any]) -> str:
        """Generate the initial prompt for a player."""
        return (
            f"You are playing Cooperative Wordle as Player {player_id}.\n"
            f"A secret {game_state['word_length']}-letter word has been chosen. "
            f"Work together with your teammate to guess it!\n"
            f"Total guesses allowed: {game_state['num_guesses']}.\n\n"
            "Game Flow:\n"
            "1. Each round, one player is the 'guesser' (alternates each round)\n"
            "2. Before guessing, players can communicate (up to "
            f"{game_state['max_communications']} messages per round)\n"
            "3. Non-guesser starts the communication phase\n\n"
            "Actions:\n"
            "- To communicate: Send a message starting with '<message>' "
            "(e.g., '<message> Try words with vowels')\n"
            "- To guess (guesser only): Wrap your word in brackets (e.g., '[apple]')\n\n"
            "Feedback for each letter:\n"
            "  - G (green): correct letter in the correct position\n"
            "  - Y (yellow): letter exists in the word but wrong position\n"
            "  - X (wrong): letter is not in the word\n\n"
            "Both players win if the word is guessed correctly!\n"
        )

    def step(self, action: str) -> Tuple[bool, ta.Info]:
        """Process a player's action (message or guess)."""
        player_id = self.state.current_player_id
        game_state = self.state.game_state

        # Record the player's action
        self.state.add_observation(
            message=action,
            observation_type=ta.ObservationType.PLAYER_ACTION,
            from_id=player_id,
            to_id=-1
        )

        current_guesser = game_state["current_guesser"]
        is_guesser = (player_id == current_guesser)

        # Check if this is a communication action
        is_message = action.strip().lower().startswith("<message>")

        # Check if this is a guess action
        guess_match = re.search(r"\[(\w+)\]", action)
        is_guess = guess_match is not None

        # Handle communication action
        if is_message:
            return self._handle_communication(action, player_id, game_state)

        # Handle guess action
        if is_guess:
            if not is_guesser:
                # Non-guesser cannot guess
                self.state.set_invalid_move(
                    reason=f"Only Player {current_guesser} (the current guesser) can make a guess. "
                           f"Use '<message>' to communicate instead."
                )
                return self.state.step()

            word = guess_match.group(1).lower()
            return self._handle_guess(word, player_id, game_state)

        # Invalid action format
        self.state.set_invalid_move(
            reason="Invalid action format. Use '<message> ...' to communicate or '[word]' to guess."
        )
        return self.state.step()

    def _handle_communication(
        self,
        action: str,
        player_id: int,
        game_state: Dict[str, Any]
    ) -> Tuple[bool, ta.Info]:
        """Handle a communication action."""
        # Check if we've hit the communication limit
        if game_state["round_comm_count"] >= game_state["max_communications"]:
            current_guesser = game_state["current_guesser"]
            if player_id == current_guesser:
                self.state.set_invalid_move(
                    reason=f"Maximum communications ({game_state['max_communications']}) reached. "
                           f"You must guess now. Use '[word]' format."
                )
            else:
                self.state.set_invalid_move(
                    reason=f"Maximum communications ({game_state['max_communications']}) reached. "
                           f"Waiting for Player {current_guesser} to guess."
                )
            return self.state.step()

        # Extract message content
        message_content = action.strip()
        if message_content.lower().startswith("<message>"):
            message_content = message_content[9:].strip()

        # Update counts
        game_state["round_comm_count"] += 1
        game_state["total_communications"] += 1

        remaining_comms = game_state["max_communications"] - game_state["round_comm_count"]
        current_guesser = game_state["current_guesser"]

        # Broadcast the message to both players
        formatted_message = (
            f"[Player {player_id}] says: {message_content}\n"
            f"(Communications remaining this round: {remaining_comms})"
        )

        self.state.add_observation(
            message=formatted_message,
            observation_type=ta.ObservationType.GAME_MESSAGE,
            from_id=player_id,
            to_id=-1
        )

        # Determine next player
        # After communication, the other player responds (or guesser can guess)
        other_player = 1 - player_id

        if remaining_comms > 0:
            # Switch to other player for potential response
            self.state.manually_set_current_player_id(other_player)
        else:
            # Max communications reached, guesser must guess
            self.state.manually_set_current_player_id(current_guesser)
            self.state.add_observation(
                message=f"Maximum communications reached. Player {current_guesser}, please guess now.",
                observation_type=ta.ObservationType.GAME_MESSAGE,
                from_id=-1,
                to_id=-1
            )

        # Don't rotate player since we manually set it above
        return self.state.step(rotate_player=False)

    def _handle_guess(
        self,
        word: str,
        player_id: int,
        game_state: Dict[str, Any]
    ) -> Tuple[bool, ta.Info]:
        """Handle a guess action."""
        # Validate word length
        if len(word) != game_state["word_length"]:
            self.state.set_invalid_move(
                reason=f"Your word must be exactly {game_state['word_length']} letters."
            )
            return self.state.step()

        # Check if word was already guessed
        previous_words = [w for _, w, _ in game_state["guess_history"]]
        if word in previous_words:
            self.state.set_invalid_move(
                reason=f"'{word}' was already guessed. Please try a different word."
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

        remaining_guesses = game_state["num_guesses"] - game_state["total_guesses"]

        # Check for win condition
        if all(f == "G" for f in feedback):
            # Both players win!
            # Note: Using manual reward setting since TwoPlayerState.set_winners has a bug
            self.state.rewards = {0: 1, 1: 1}
            for pid in range(2):
                self.state.game_info[pid]["reason"] = f"Player {player_id} guessed the word '{word}' correctly! Both players win!"
            self.state.done = True
            # Notify both players
            self.state.add_observation(
                message=(
                    f"SUCCESS! Player {player_id} guessed [{word}] correctly!\n"
                    f"{word_display}\n{feedback_str}\n"
                    f"Total guesses used: {game_state['total_guesses']}\n"
                    f"Total communications: {game_state['total_communications']}\n"
                    "Both players WIN!"
                ),
                observation_type=ta.ObservationType.GAME_MESSAGE,
                from_id=-1,
                to_id=-1
            )
            return self.state.step()

        # Notify both players of the guess result
        guess_msg = (
            f"Player {player_id} guessed [{word}].\n"
            f"Feedback:\n{word_display}\n{feedback_str}\n"
            f"Remaining guesses: {remaining_guesses}"
        )
        self.state.add_observation(
            message=guess_msg,
            observation_type=ta.ObservationType.GAME_MESSAGE,
            from_id=-1,
            to_id=-1
        )

        # Check if max guesses reached
        if game_state["total_guesses"] >= game_state["num_guesses"]:
            secret = game_state["secret_word"]
            self.state.set_draw(
                reason=f"Maximum guesses reached. The secret word was: '{secret}'. Both players lose."
            )
            self.state.add_observation(
                message=(
                    f"Game Over! Maximum guesses reached.\n"
                    f"The secret word was: '{secret}'\n"
                    f"Total communications: {game_state['total_communications']}"
                ),
                observation_type=ta.ObservationType.GAME_MESSAGE,
                from_id=-1,
                to_id=-1
            )
            return self.state.step()

        # Start next round - alternate guesser
        self._start_new_round(game_state)

        # Don't rotate player since _start_new_round manually sets it
        return self.state.step(rotate_player=False)

    def _start_new_round(self, game_state: Dict[str, Any]) -> None:
        """Start a new round with alternating guesser."""
        # Alternate the guesser
        game_state["current_guesser"] = 1 - game_state["current_guesser"]
        game_state["phase"] = "communication"
        game_state["round_comm_count"] = 0

        new_guesser = game_state["current_guesser"]
        non_guesser = 1 - new_guesser

        # Notify players of the new round
        self.state.add_observation(
            message=(
                f"\n--- New Round ---\n"
                f"Player {new_guesser} is now the guesser.\n"
                f"Player {non_guesser}, you may start the communication phase."
            ),
            observation_type=ta.ObservationType.GAME_MESSAGE,
            from_id=-1,
            to_id=-1
        )

        # Set non-guesser as current player for communication
        self.state.manually_set_current_player_id(non_guesser)

    def get_board_str(self) -> str:
        """Return a string representation of the game board."""
        history = self.state.game_state.get("guess_history", [])
        if not history:
            return "No guesses yet."

        output = []
        for guesser_id, word, feedback in history:
            word_row = " ".join(word.upper())
            feedback_row = " ".join(feedback)
            output.append(f"Player {guesser_id}: {word_row}\n           {feedback_row}")

        return "\n".join(output)

    def get_game_info(self) -> Dict[str, Any]:
        """Return game statistics."""
        gs = self.state.game_state
        return {
            "total_guesses": gs.get("total_guesses", 0),
            "total_communications": gs.get("total_communications", 0),
            "current_guesser": gs.get("current_guesser", 0),
            "round_comm_count": gs.get("round_comm_count", 0),
            "phase": gs.get("phase", "communication"),
        }
