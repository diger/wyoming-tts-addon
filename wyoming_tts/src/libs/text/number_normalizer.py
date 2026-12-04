import re
import json
from pathlib import Path
from .num_to_words import num_to_words
from . import morph

# Загрузка units_abbr и buildup
json_path = Path(__file__).parent / 'num_dict.json'
num_dict = json.loads(json_path.read_text(encoding='utf-8'))

units_abbr = num_dict['units_abbr']
buildup = num_dict['buildup']

# Названия месяцев в родительном падеже
month_names = {
    '01': 'января', '02': 'февраля', '03': 'марта',
    '04': 'апреля', '05': 'мая', '06': 'июня',
    '07': 'июля', '08': 'августа', '09': 'сентября',
    '10': 'октября', '11': 'ноября', '12': 'декабря'
}

TIME_PATTERN = re.compile(r'(?<![\d:.])([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?(?![\d:])')
_TIME_TEENS = ['десять', 'одиннадцать', 'двенадцать', 'тринадцать', 'четырнадцать',
               'пятнадцать', 'шестнадцать', 'семнадцать', 'восемнадцать', 'девятнадцать']
_TIME_TENS = ['', '', 'двадцать', 'тридцать', 'сорок', 'пятьдесят',
              'шестьдесят', 'семьдесят', 'восемьдесят', 'девяносто']
_TIME_ONES_MASC = num_dict['t_units']['accs']['masc']['sing']   # один, два, три… (часы)
_TIME_ONES_FEMN = num_dict['t_units']['nomn']['femn']['plur']   # одна, две, три… (минуты)


def _spoken_number(n, ones):
    """Количественное числительное прописью для чтения времени."""
    if n == 0:
        return 'ноль'
    if n < 10:
        return ones[n]
    if n < 20:
        return _TIME_TEENS[n - 10]
    tens = _TIME_TENS[n // 10]
    return tens + ' ' + ones[n % 10] if n % 10 else tens


def _spoken_time_part(n, ones, digits):
    """Компонент времени; ведущий ноль произносится («02» → «ноль две»)."""
    if len(digits) == 2 and digits[0] == '0':
        return 'ноль ' + _spoken_number(n, ones)
    return _spoken_number(n, ones)


def replace_time(match):
    h, m, s = match.group(1), match.group(2), match.group(3)
    out = (_spoken_number(int(h), _TIME_ONES_MASC) + ' '
           + _spoken_time_part(int(m), _TIME_ONES_FEMN, m))
    if s is not None:
        out += ' ' + _spoken_time_part(int(s), _TIME_ONES_FEMN, s)
    return out


def _join(*parts):
    """Склеивает части результата одиночными пробелами, игнорируя пустые части."""
    return ' '.join(p for p in parts if p)


def expand_abbr(match, cnum, data_attr, pre_attr):
    if 'Abbr' in data_attr.tag and match in units_abbr:
        bks = morph.parse(units_abbr[match])[0]
        return bks.make_agree_with_number(cnum).word
    return match


def replace_rub(match):
    num = int(match.group(1))
    if num % 10 == 1 and num % 100 != 11:
        suffix = "рубль"
    elif 2 <= num % 10 <= 4 and not (12 <= num % 100 <= 14):
        suffix = "рубля"
    else:
        suffix = "рублей"
    return f"{num} {suffix}"


def normalize_number_with_text(text):
    text = re.sub(r'(?<=\d)\s(?=\d)', '', text)
    text = text.replace('\xa0', ' ').replace('\u2009', ' ')
    text = re.sub(r'(\d+)\s*₽', replace_rub, text)
    text = re.sub(r"(?<=\d)(?=[A-Za-zА-Яа-я])|(?<=[A-Za-zА-Яа-я])(?=\d)", " ", text)
    text = TIME_PATTERN.sub(replace_time, text)
    # Регулярное выражение для поиска чисел с контекстом (единицы измерения, даты и т.п.)
    num_pattern = re.compile(r'''
            (\b\w+\b\s+)?                      # предшествующее слово (опционально)
            ((?<!\d)\d{2}\.\d{2}\.\d{4}(?!\d)|
            \d+[.,-]\d+|                       # десятичные числа или составные
            \d+\S\d+|                          # числа с символами внутри (например, 10-15)
            \d+)                               # простые числа
            ([!-/:-@[-`{-~]\w{1,2}(?!\w)|      # суффиксы/сокращения (только если не начало длинного слова)
            [!-/:-@[-`{-~]|\s|\b)              # одиночный символ-разделитель, пробел или граница
            (\w{2,}|\W|$)
        ''', re.IGNORECASE | re.VERBOSE)

    def normalize_num(match):
        result = [match.groups()]
        if result:
            for stor in result:
                stor = list(stor)
                pre_attr = morph.parse('')  # Разбор предшествующего слова
                data_attr = morph.parse(stor[3])[0]  # Разбор следующего слова
                dattr = {}
                dmy = re.match(r'(\d{2})\.(\d{2})\.(\d{4})', stor[1])
                nn = re.findall(r'(\d+)(\D+)(\d+)', stor[1])  # Например, 10-15
                num_agree = stor[1]
                if dmy:
                    num_agree = dmy.group(3)      # год
                elif nn:
                    num_agree = nn[0][2]          # второе число пары
                # Если слово после числа — сокращение, раскрываем его
                unit_abbr = stor[3] in units_abbr
                if unit_abbr:
                    bks = morph.parse(units_abbr[stor[3]])[0]
                    stor[3] = bks.make_agree_with_number(int(num_agree)).word
                if stor[0] is not None:
                    pre_attr = morph.parse(stor[0].strip())  # Разбор предшествующего слова
                    if stor[0].strip().lower() == 'к' and data_attr.tag.POS != 'NOUN':
                        dattr = {'POS': 'NOUN', 'case': 'loc2', 'gender': 'masc', 'number': 'sing'}
                    stor[0] = stor[0].strip()
                else:
                    stor[0] = ''
                # Обработка дат формата ДД.ММ.ГГГГ
                if dmy:
                    d_month = month_names[dmy.groups(0)[1]]
                    bks = morph.parse(d_month)[0]
                    d_year = num_to_words(pre_attr, int(dmy.groups(0)[2]), bks)
                    tail = stor[2].strip() if stor[2].strip() and not stor[2].strip().isalnum() else ''
                    after = stor[3].strip()
                    if after:
                        tail += (' ' + after) if after[0].isalnum() else after
                    elif stor[3]:
                        tail += stor[3]
                    return _join(stor[0], num_to_words(pre_attr, int(dmy.groups(0)[0]), bks),
                                 d_month, d_year) + tail
                if nn:
                    inter = ', '
                    dattr = {'POS': 'NOUN', 'case': 'loct', 'gender': 'femn', 'number': 'plur'}
                    # Разделитель "и" для дефисов, точек или запятых
                    if nn[0][1] == ',' or nn[0][1] == '.' or nn[0][1] == '-':
                        inter = ' и '
                        dattr = {'POS': 'NOUN', 'case': 'accs', 'gender': 'masc', 'number': 'sing'}
                    elif nn[0][1] == ':':
                        inter = ' '
                        dattr = {'POS': 'NOUN', 'case': 'accs', 'gender': 'masc', 'number': 'sing'}
                    elif unit_abbr:
                        dattr = {'POS': 'NOUN', 'case': 'accs', 'gender': 'masc', 'number': 'sing'}
                    first_num = num_to_words(pre_attr, int(nn[0][0]), data_attr, dattr)
                    lw = stor[3].strip()
                    last_word = ''
                    tail = ''
                    if lw:
                        expanded = expand_abbr(lw, int(nn[0][2]), data_attr, pre_attr)
                        if lw[0].isalnum():
                            last_word = expanded
                        else:
                            tail = expanded
                    elif stor[3]:
                        tail = stor[3]
                    data_attr = morph.parse(last_word)[0]
                    second_num = num_to_words(pre_attr, int(nn[0][2]), data_attr, dattr)
                    return _join(stor[0], first_num) + inter + _join(second_num, last_word) + tail
                # Учёт предлогов и падежей
                if stor[2] in buildup:
                    dattr = buildup[stor[2]]
                    if pre_attr[0].tag.POS == 'PREP' and buildup[stor[2]]['case'] == 'ablt':
                        dattr['case'] = 'loct'
                if unit_abbr and not dattr and pre_attr[0].tag.POS != 'PREP':
                    dattr = {'POS': 'NOUN', 'case': 'accs', 'gender': 'masc', 'number': 'sing'}
                tail = ''
                lw = stor[3].strip()
                if lw:
                    expanded = expand_abbr(lw, int(stor[1]), data_attr, pre_attr)
                    if lw[0].isalnum():
                        tail = ' ' + expanded
                    else:
                        tail = expanded
                elif stor[3]:
                    tail = stor[3]
                parts = [stor[0], num_to_words(pre_attr, int(stor[1]), data_attr, dattr)]
                suffix = stor[2].strip()
                if suffix in units_abbr and not (lw and lw[0].isalnum()):
                    parts.append(morph.parse(units_abbr[suffix])[0]
                                 .make_agree_with_number(int(stor[1])).word)
                return _join(*parts) + tail

    normalized_text = num_pattern.sub(normalize_num, text)
    return normalized_text

def normalize_number_without_text(text):
    """Преобразует отдельные числа в текст."""
    def replace_num(match):
        num = int(match.group(0))
        attrs = {'POS': 'NOUN', 'case': 'accs', 'gender': 'femn', 'number': 'sing'}
        return num_to_words(None, num, None, attrs)

    return re.sub(r'\b\d+\b', replace_num, text)

def replace_roman(text):
    if not isinstance(text, str):
        raise ValueError("Input must be a string")

    pattern = re.compile(r'\b([IVXLCDM]+)\b')

    def convert_match(match):
        roman = match.group(1)
        num = roman_to_int(roman)
        return str(num)

    return pattern.sub(convert_match, text)

def roman_to_int(s):
    rom_val = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
    int_val = 0
    for i in range(len(s)):
        if i > 0 and rom_val[s[i]] > rom_val[s[i - 1]]:
            int_val += rom_val[s[i]] - 2 * rom_val[s[i - 1]]
        else:
            int_val += rom_val[s[i]]
    return int_val
