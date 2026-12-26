from predictor import predictor, get_index_to_word

def generate_text(model, tokenizer, seed_text, n_words, max_len):
    index_to_word = get_index_to_word(tokenizer)
    text = seed_text
    for _ in range(n_words):
        next_word = predictor(model, tokenizer, text, max_len, index_to_word)
        if next_word == "":
            break
        text += ' ' + next_word
    return text
