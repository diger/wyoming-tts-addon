import re

from libs.text.dicts import cust_dict

def preprocess(string):
    string = re.sub(r'°', 'градус', string)
    string = re.sub( '№|#', 'номер ', string)
    string = re.sub( r'\+', 'плюс', string)
    string = profanity(string)
    string = len_check(string)
    string = replace_hrname(string)
    string = garbage(string)
    string = re.sub(r'(\w)\s-\s(\w)', r'\1-\2', string)
#    if config.single_vowel:
#        string = rm_pl_single_vowel(string)
    string = string.strip()
    return string

def len_check(string):
    out = []
    for word in string.split():
        out.append(word[:35])

    return ' '.join(out)

def profanity(string):
    string = re.sub( r'б\*\*\*', 'бляди', string)
    string = re.sub( r'б\*\*', 'бля', string)
    string = re.sub( r'с\*\*\*', 'с+ука', string)
    string = re.sub( r'по\*\*\*', 'п+охуй', string)
    string = re.sub( r'п\*\*\*\*', 'пизд+ец', string)
    string = re.sub( r'е\*\*\*', 'ебёт', string)
    string = re.sub( r'[Тт]\. е\.', 'то есть', string)
    string = re.sub( r'[Тт]\. д\.', 'так д+алее', string)

    return string

def garbage(string):
    string = re.sub(r'(\’|\'|«|»|”|„|\[|\*|\u201F|\u201C|\u2800|\(с\))', '', string)
    string = re.sub(r'^[\s\.\?!:;—-…]+(?=\s*\S)', '', string)
    string = re.sub(r'(?<=\w)[—–-](?=\w)', ' ', string)
    string = re.sub(r'(?<=\S)\s*[—–-][\s\n]*(?=[\s\n]*[A-ZА-Я])', '.', string)
    string = re.sub(r'(?<=\S)\s*[—–-][\s\n]*$', '. ', string)
    string = re.sub(r'\s*[—–-]\s*', ' ', string)
    string = re.sub(r'(?<=\S)\s*[—–-]\s*(?=\w+)', ', ', string)
    if config.punctuation:
        string = re.sub(r'(!\s|:\s|;\s|\?\s|…|\.{3})', '. ', string)
        string = re.sub(r'!|:|;|\?|\xa0', ',', string)
    else:
        string = re.sub(r'(:\s|;\s|…|\.{3})', '. ', string)
        string = re.sub(r':|;|\xa0', ',', string)
    string = re.sub(r'(\)|\()|\]', '. ', string)
    string = re.sub(r',+', ', ', string)
    string = re.sub(r'(,\.|\.\.|\.,)', '.', string)
    string = re.sub(r'(\d+)(%)', r'\1 \2', string)
    string = re.sub(r'(\-)(\w{4,})', r' \2', string)
    string = re.sub(r'[\s.,]*$', '.', string)

    return string

def replace_hrname(string):
    if not cust_dict:
        return string
    # Ключи — пользовательские: экранируем спецсимволы регэкспа и
    # применяем замены от самых длинных слов к коротким
    string_com = re.compile('|'.join(map(re.escape, sorted(cust_dict, key=len, reverse=True))))

    def r_name(found):
        return cust_dict[found.group(0)]

    string = string_com.sub(r_name, string)
    return string

def rm_pl_single_vowel(text):
    def process_word(match):
        word = match.group()
        if '+' in word:
            vowels = re.findall(r'[аеёиоуыэюя]', word, flags=re.IGNORECASE)
            if len(vowels) == 1:
                return word.replace('+', '')

        return word
    return re.sub(r'[\+а-яё]+\b', process_word, text, flags=re.IGNORECASE)