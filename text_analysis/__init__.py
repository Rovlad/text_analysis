"""Russian text analysis toolkit built on top of Natasha."""
from .adjectives import EntityAdjectives, collect_adjectives
from .analyzer import POS_LABELS, TEXT_FORMS, Line, RussianAnalyzer, detect_form, get_analyzer
from .predication import Predication, collect_predication

__all__ = [
    "RussianAnalyzer", "get_analyzer", "POS_LABELS", "TEXT_FORMS", "Line", "detect_form",
    "EntityAdjectives", "collect_adjectives", "Predication", "collect_predication",
]
