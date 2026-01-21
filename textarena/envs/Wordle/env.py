import re, random
from typing import Optional, Tuple, List, Dict, Any

import textarena as ta
from textarena.envs.Wordle.renderer import create_board_str
from textarena.envs.Wordle.utils import (
    load_word_list,
    create_dictionary,
    evaluate_guess,
    check_word,
)

class WordleEnv(ta.Env):
    def __init__(self, word_length: int = 5, num_guesses: int = 6, hardcore: Optional[bool] = False):
        """ Initializes the Wordle environment """
        super().__init__()
        self.word_length = word_length
        self.num_guesses = num_guesses
        self.word_list = load_word_list(word_length=word_length, hardcore=hardcore)
        self.dictionary = create_dictionary()

    def get_board_str(self):
        return create_board_str(game_state=self.state.game_state)
        
    def _check_word(self, word: str) -> bool:
        return check_word(word, self.dictionary, self.word_list)

    def reset(self, num_players: int = 1, seed: Optional[int] = None):
        self.state = ta.SinglePlayerState(num_players=num_players, seed=seed)
        game_state = {"secret_word": random.choice(self.word_list), "guess_history": [], "word_length": self.word_length, "num_guesses": self.num_guesses}
        self.state.reset(game_state=game_state, player_prompt_function=self._generate_player_prompt)
    
    def _generate_player_prompt(self, player_id: int, game_state: Dict[int, Any]) -> str:
        return (
            f"You are Playing Wordle.\nA secret {game_state['word_length']}-letter word has been chosen. You have {game_state['num_guesses']} attempts to guess it.\n"
            "For each guess, wrap your word in square brackets (e.g., '[apple]').\nFeedback for each letter will be given as follows:\n"
            "  - G (green): correct letter in the correct position\n"
            "  - Y (yellow): letter exists in the word but in the wrong position\n"
            "  - X (wrong): letter is not in the word\n"
            "Enter your guess to begin.\n"
        )

    def step(self, action: str) -> Tuple[bool, ta.Info]:
        player_id = self.state.current_player_id
        self.state.add_observation(message=action, observation_type=ta.ObservationType.PLAYER_ACTION, from_id=player_id, to_id=-1)
        match = re.search(r"\[(\w+)\]", action) # Extract the guess using regex

        if match is None:
            self.state.set_invalid_move(reward=self._get_percentage_completion(), reason=f"You tried submitting a word in the wrong format. Please make sure to use squared brackets.")
            return self.state.step()
        
        word = match.group(1).lower()
        if len(word) != self.state.game_state["word_length"]:
            self.state.set_invalid_move(reward=self._get_percentage_completion(), reason=f"Your word must be exactly {self.state.game_state['word_length']} letters.")
            return self.state.step()
        
        # Check if the word has been guessed before
        previous_words = [guess_word for guess_word, _ in self.state.game_state["guess_history"]]
        if word in previous_words:
            self.state.set_invalid_move(reward=self._get_percentage_completion(), reason=f"You have already guessed '{word}' before. Please try a different word.")
            return self.state.step()
        
        if not self._check_word(word):
            self.state.set_invalid_move(reward=self._get_percentage_completion(), reason=f"'{word}' is not an English word.")
            return self.state.step()

        
        feedback = self._evaluate_guess(word) # Evaluate the word
        self.state.game_state["guess_history"].append((word, feedback)) # Save the guess and feedback

        # Update board views
        self.state.game_state["rendered_board"] = self._render_board()
        self.state.game_state["player_view"] = self._render_player_view(player_id)

        # Check for win condition (all letters green)
        if all(f == "G" for f in feedback):
            self.state.set_outcome(reward=1, reason=f"Congratulations! You guessed the word correctly!")
        else:
            self.state.add_observation(message=f"You submitted [{word}].\nFeedback:\n{self._render_player_view(player_id)}\nYou have {self.state.game_state['num_guesses'] - self.state.turn - 1} guesses left.", observation_type=ta.ObservationType.GAME_MESSAGE)

        # check if max num guesses reached
        if len(self.state.game_state["guess_history"]) >= self.num_guesses and not self.state.done:
            pct_complete = self._get_percentage_completion()
            secret = self.state.game_state["secret_word"]
            reason = f"The turn limit has been reached. You didn't guess the word, but your best guess matched {round(pct_complete * 100)}% of the letters in the correct positions.\nThe secret word was: **{self.state.game_state['secret_word']}**."
            self.state.set_outcome(reward=pct_complete, reason=reason)

        return self.state.step()

    def _evaluate_guess(self, guess: str) -> List[str]:
        """Evaluates the player's guess against the secret word using shared utility."""
        return evaluate_guess(guess, self.state.game_state["secret_word"], self.word_length)
    
    def _render_board(self) -> str:
        """ Renders the board in full Wordle format. """
        history = self.state.game_state["guess_history"]
        if not history:
            return "No guesses yet."

        output = []
        for word, feedback in history:
            letters_row = "| Letter  | " + " ".join(word.upper()) + " |"
            divider_row = "|---------|" + "--" * self.state.game_state['word_length'] + "--"
            status_row = "| Status  | " + " ".join(feedback) + " |"
            output.append(f"{letters_row}\n{divider_row}\n{status_row}\n")

        return "\n".join(output)
    
    def _render_player_view(self, player_id: int) -> str:
        """ Renders a simplified player view (letters and feedback only). """
        if not self.state.game_state["guess_history"]:
            return "No guesses yet."
        
        # Get the most recent guess
        word, feedback = self.state.game_state["guess_history"][-1]
        word_row = " ".join(word.upper())
        feedback_row = " ".join(feedback)
        return f"{word_row}\n{feedback_row}"

    def _get_percentage_completion(self) -> float:
        """ 
        Compute completion based on the most recent guess for RL training.
        This encourages the model to maximize immediate performance.
        Returns a float ∈ [0.0, 1.0]
        """
        if not self.state.game_state.get("guess_history", []):
            return 0.0
        
        # Get the most recent guess feedback
        _, latest_feedback = self.state.game_state["guess_history"][-1]
        
        # Calculate the percentage of letters that are green (correct position) and yellow (correct letter, wrong position)
        greens = sum(1 for f in latest_feedback if f == "G")
        yellows = sum(1 for f in latest_feedback if f == "Y") * 0.5  # Yellow letters count as half for completion

        # Calculate the percentage completion based on the number of green and yellow letters
        return (greens + yellows) / self.state.game_state["word_length"]
    