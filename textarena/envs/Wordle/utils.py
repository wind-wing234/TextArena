"""Wordle utility functions shared across all Wordle variants.

Provides:
- load_word_list: Load and filter word list (with lowercase fix)
- evaluate_guess: Evaluate guess against secret word
- create_dictionary: Create properly configured EnglishDictionary
"""

from typing import List
from functools import lru_cache

import nltk
from nltk import pos_tag
from nltk.corpus import words

from textarena.envs.utils.word_lists import EnglishDictionary

# Ensure NLTK data is available
try:
    pos_tag(['test'])
except LookupError:
    nltk.download('averaged_perceptron_tagger_eng', quiet=True)

try:
    words.words()
except LookupError:
    nltk.download('words', quiet=True)


@lru_cache(maxsize=None)
def load_word_list(word_length: int, hardcore: bool = False) -> List[str]:
    """Load and filter word list for Wordle.

    This function ensures all words are lowercase to avoid case-sensitivity bugs.

    Args:
        word_length: Required length of words
        hardcore: If True, uses full English word list; otherwise uses basic words

    Returns:
        List of lowercase nouns with the specified word length
    """
    raw_words = words.words("en") if hardcore else words.words("en-basic")
    # IMPORTANT: Convert to lowercase to ensure word_list is subset of dictionary
    candidates = [word.lower() for word in raw_words if len(word) == word_length]
    # Filter to nouns only
    return [word for word in candidates if pos_tag([word])[0][1] in ["NN"]]


@lru_cache(maxsize=1)
def create_dictionary() -> EnglishDictionary:
    """Create a properly configured EnglishDictionary.

    Uses keep_proper_nouns=True to ensure word_list is a subset of dictionary,
    since load_word_list may include words that were originally capitalized.

    Returns:
        EnglishDictionary configured for Wordle
    """
    return EnglishDictionary(keep_proper_nouns=True, include_nltk=True)


def evaluate_guess(guess: str, secret: str, word_length: int) -> List[str]:
    """Evaluate a guess against the secret word.

    Args:
        guess: The guessed word (must be lowercase)
        secret: The secret word (must be lowercase)
        word_length: Length of the words

    Returns:
        List of feedback tokens:
        - "G" (green): correct letter in correct position
        - "Y" (yellow): letter in word but wrong position
        - "X" (wrong): letter not in word
    """
    feedback = [None] * word_length
    secret_list = list(secret)
    guess_list = list(guess)

    # First pass: mark correct positions (green)
    for i in range(word_length):
        if guess_list[i] == secret_list[i]:
            feedback[i] = "G"
            secret_list[i] = None  # Mark as used

    # Second pass: mark wrong positions (yellow) or wrong letters
    for i in range(word_length):
        if feedback[i] is None:
            if guess_list[i] in secret_list:
                feedback[i] = "Y"
                # Remove first occurrence
                idx = secret_list.index(guess_list[i])
                secret_list[idx] = None
            else:
                feedback[i] = "X"

    return feedback


def check_word(word: str, dictionary: EnglishDictionary, word_list: List[str] | None = None) -> bool:
    """Check if a word is valid for Wordle.

    A word is valid if it exists in either the dictionary OR the word_list.
    This handles cases where some words in word_list (like proper nouns converted
    to lowercase) may not be in the standard dictionary.

    Args:
        word: Word to check (should be lowercase)
        dictionary: EnglishDictionary instance
        word_list: Optional list of valid words (the target word list)

    Returns:
        True if the word is valid (in dictionary or word_list)
    """
    if dictionary.is_english_word(word):
        return True
    if word_list is not None and word in word_list:
        return True
    return False
