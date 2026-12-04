import re
from typing import List, Set, Union, Pattern
from libs.sql_db import sql_db

db_result = sql_db.select('exc_abrs', {'abbreviation': False})
# Если результат - список списков, объединяем их в один список
exc_abrs_list: List[str] = []
for row in db_result:
    if isinstance(row, list):
        exc_abrs_list.extend(row)
    else:
        exc_abrs_list.append(row)

# Теперь преобразуем в множество для быстрого поиска
exc_abrs: Set[str] = set(exc_abrs_list)

# Словарь транслитерации латинских букв и диграфов в кириллицу
cyrillization_mapping = {
    'a': 'а', 'b': 'б', 'c': 'к', 'd': 'д', 'e': 'е',
    'f': 'ф', 'g': 'г', 'h': 'х', 'i': 'и', 'j': 'й',
    'k': 'к', 'l': 'л', 'm': 'м', 'n': 'н', 'o': 'о',
    'p': 'п', 'q': 'к', 'r': 'р', 's': 'с', 't': 'т',
    'u': 'у', 'v': 'в', 'w': 'в', 'x': 'кс', 'y': 'ы',
    'z': 'з',
    # Частые диграфы
    'sh': 'ш', 'ch': 'ч', 'th': 'з', 'ph': 'ф', 'oo': 'у', 'ee': 'и', 'kh': 'х',
    # Частые триграфы
    'sch': 'ск'
    # Все символы приводятся к нижнему регистру при транслитерации
}

# Фонетическое произношение русских букв
pronunciation_map = {
    'А': 'а', 'Б': 'бэ', 'В': 'вэ', 'Г': 'гэ', 'Д': 'дэ',
    'Е': 'е', 'Ё': 'ё', 'Ж': 'жэ', 'З': 'зэ', 'И': 'и',
    'Й': 'ий', 'К': 'ка', 'Л': 'эл', 'М': 'эм', 'Н': 'эн',
    'О': 'о', 'П': 'пэ', 'Р': 'эр', 'С': 'эс', 'Т': 'тэ',
    'У': 'у', 'Ф': 'эф', 'Х': 'ха', 'Ц': 'цэ', 'Ч': 'чэ',
    'Ш': 'ша', 'Щ': 'ща', 'Ъ': 'твёрдый знак', 'Ы': 'ы', 'Ь': 'мягкий знак',
    'Э': 'э', 'Ю': 'ю', 'Я': 'я'
}

# Типизированные регулярные выражения
ABBR_PATTERN: Pattern = re.compile(r'\b[А-Я]{2,5}[.,]?\b')
EXC_ABR_PATTERN: Pattern = re.compile(rf'\b(?:{"|".join(map(re.escape, exc_abrs))})\b')
LATIN_SEQUENCE_PATTERN: Pattern = re.compile(r'\b(?:[a-zA-Z]+\s*)+[a-zA-Z]+\b')
CYRILLIC_PATTERN: Pattern = re.compile(r'[а-яё]', re.IGNORECASE)

#Преобразует латиницу в кириллицу, оставляя кириллические слова без изменений.
def cyrillize(text: str) -> str:
    words: List[str] = text.split()
    
    def process_word(word: str) -> str:
        if CYRILLIC_PATTERN.search(word):
            return word
        
        word = word.lower()
        result: List[str] = []
        i: int = 0
        
        while i < len(word):
            if i + 1 < len(word) and word[i:i+2] in cyrillization_mapping:
                result.append(cyrillization_mapping[word[i:i+2]])
                i += 2
            else:
                result.append(cyrillization_mapping.get(word[i], word[i]))
                i += 1
        
        return ''.join(result)
    
    return ' '.join(process_word(word) for word in words)

#Добавляет запятую перед последовательностями латинских символов(для F5-TTS).
def add_comma_before_latin(text: str) -> str:
    def add_comma(match: re.Match) -> str:
        return ',' + match.group()
    
    return LATIN_SEQUENCE_PATTERN.sub(add_comma, text)

#Заменяет аббревиатуры согласно словарю pronunciation_map,
def replace_abbreviations(string: str) -> str:
    string = re.sub(r'http[s]?://\S+', '', string)
    if not ABBR_PATTERN.search(string):
        return string
    words: List[str] = string.split()
    processed: List[str] = []
    
    for word in words:
        if ABBR_PATTERN.match(word):
            # Проверяем, является ли аббревиатура исключением
            if word in exc_abrs:
                processed.append(word.lower())
            else:
                processed.append(''.join(
                    pronunciation_map.get(char, char) for char in word
                ))
        else:
            processed.append(word)
    
    return ' '.join(processed)
