from preprocess import clean_text


def test_lowercase_conversion():
    result = clean_text("HELLO WORLD")
    assert result == "hello world"


def test_stopword_removal():
    result = clean_text("This is a good message")
    assert result == "good messag"


def test_url_replacement():
    result = clean_text("Visit https://example.com")
    assert result == "visit urlstr"


def test_currency_replacement():
    result = clean_text("I have $500")
    assert result == "moneysymbol 500"


def test_special_character_removal():
    result = clean_text("Hello!!!")
    assert result == "hello"

def test_long_number_replacement():
    result = clean_text("Your code is 123456")
    assert result == "code longnumb"


def test_empty_input():
    result = clean_text("")
    assert result == ""


def test_stemming():
    result = clean_text("playing")
    assert result == "play"