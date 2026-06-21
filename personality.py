"""Questionnaire system that maps answers to house-like personality traits."""

from __future__ import annotations

from dataclasses import dataclass

from sorting_hat_ai.config import PERSONALITY_FEATURES


@dataclass(frozen=True)
class AnswerOption:
    """A selectable answer and its contribution to personality traits."""

    label: str
    text: str
    scores: dict[str, float]


@dataclass(frozen=True)
class Question:
    """A personality question with four scored options."""

    prompt: str
    options: list[AnswerOption]


QUESTIONS = [
    Question(
        prompt="You find a dangerous magical artifact. What do you do?",
        options=[
            AnswerOption("A", "Destroy it immediately", {"courage": 1.0}),
            AnswerOption("B", "Study it carefully", {"curiosity": 1.0}),
            AnswerOption("C", "Use it to gain influence", {"ambition": 1.0}),
            AnswerOption("D", "Protect others from it", {"loyalty": 1.0}),
        ],
    ),
    Question(
        prompt="A friend is accused of breaking school rules. You suspect they are innocent.",
        options=[
            AnswerOption("A", "Defend them publicly", {"courage": 0.8, "loyalty": 0.4}),
            AnswerOption("B", "Investigate the evidence", {"curiosity": 0.9}),
            AnswerOption("C", "Negotiate with the prefects", {"ambition": 0.8}),
            AnswerOption("D", "Stay with your friend no matter what", {"loyalty": 1.0}),
        ],
    ),
    Question(
        prompt="Which magical elective would you choose first?",
        options=[
            AnswerOption("A", "Defense Against the Dark Arts", {"courage": 0.9}),
            AnswerOption("B", "Ancient Runes", {"curiosity": 1.0}),
            AnswerOption("C", "Magical Law and Strategy", {"ambition": 0.9}),
            AnswerOption("D", "Care of Magical Creatures", {"loyalty": 0.8}),
        ],
    ),
    Question(
        prompt="Your team is losing a tournament final. What role do you take?",
        options=[
            AnswerOption("A", "Lead a bold comeback", {"courage": 1.0}),
            AnswerOption("B", "Find the opponent's pattern", {"curiosity": 0.8}),
            AnswerOption("C", "Make the decisive tactical call", {"ambition": 0.9}),
            AnswerOption("D", "Keep everyone focused and united", {"loyalty": 0.9}),
        ],
    ),
    Question(
        prompt="What quality do you respect most in a wizard?",
        options=[
            AnswerOption("A", "Bravery under pressure", {"courage": 1.0}),
            AnswerOption("B", "A brilliant mind", {"curiosity": 1.0}),
            AnswerOption("C", "The will to shape destiny", {"ambition": 1.0}),
            AnswerOption("D", "Kindness and dependability", {"loyalty": 1.0}),
        ],
    ),
]


def score_answers(selected_labels: list[str]) -> dict[str, float]:
    """Convert selected option labels into normalized personality scores."""

    scores = {feature: 0.0 for feature in PERSONALITY_FEATURES}
    counts = {feature: 0 for feature in PERSONALITY_FEATURES}

    for question, selected in zip(QUESTIONS, selected_labels):
        option = next((item for item in question.options if item.label == selected), None)
        if option is None:
            continue
        for feature, value in option.scores.items():
            scores[feature] += value
            counts[feature] += 1

    max_possible = max(len(selected_labels), 1)
    normalized = {
        feature: min(scores[feature] / max_possible, 1.0)
        for feature in PERSONALITY_FEATURES
    }
    return normalized


def default_personality_scores() -> dict[str, float]:
    """Return neutral values when a questionnaire has not been completed."""

    return {feature: 0.5 for feature in PERSONALITY_FEATURES}
