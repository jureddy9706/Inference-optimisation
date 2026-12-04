from bench.quality import extract_final_number, gsm8k_exact_match


def test_extract_final_number_handles_answer_marker():
    assert extract_final_number("...so the total is Answer: 42") == "42"
    assert extract_final_number("The result is 1,234 dollars") == "1234"
    assert extract_final_number("no digits here") is None


def test_gsm8k_exact_match_scores_fraction_correct():
    preds = ["Answer: 18", "Answer: 7", "nonsense"]
    golds = ["18", "8", "5"]
    assert gsm8k_exact_match(preds, golds) == 1 / 3
