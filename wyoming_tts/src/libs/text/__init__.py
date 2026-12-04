from pymorphy3 import MorphAnalyzer

morph = MorphAnalyzer()

from .number_normalizer import (
    normalize_number_with_text,
    normalize_number_without_text,
    replace_roman,
)

from .text_processor import cyrillize, replace_abbreviations
from .preprocessor import preprocessor


def normalize_russian(text):
    text = replace_roman(text)
    text = replace_abbreviations(text)
    text = normalize_number_with_text(text)
    text = normalize_number_without_text(text)
    text = cyrillize(text)
    text = preprocessor(text)
    return text
