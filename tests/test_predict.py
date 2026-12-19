from predict import predict_message, explain_message


def test_prediction_returns_dictionary():
    result = predict_message("Congratulations! You won a free prize!")

    assert isinstance(result, dict)


def test_prediction_contains_required_keys():
    result = predict_message("Hello, how are you?")

    assert "label" in result
    assert "spam_probability" in result
    assert "threshold" in result


def test_prediction_label_is_valid():
    result = predict_message("Congratulations! You won a free prize!")

    assert result["label"] in ["spam", "ham"]


def test_spam_probability_is_valid():
    result = predict_message("Hello, how are you?")

    assert 0 <= result["spam_probability"] <= 1


def test_explanation_returns_dictionary():
    result = explain_message("Congratulations! You won a free prize!")

    assert isinstance(result, dict)


def test_explanation_contains_required_keys():
    result = explain_message("Congratulations! You won a free prize!")

    assert "cleaned_text" in result
    assert "spam_words" in result


def test_spam_words_is_list():
    result = explain_message("Congratulations! You won a free prize!")

    assert isinstance(result["spam_words"], list)