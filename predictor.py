import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences

def get_index_to_word(tokenizer):
    return {index: word for word, index in tokenizer.word_index.items()}

def predictor(model, tokenizer, text, max_len, index_to_word=None):
    if index_to_word is None:
        index_to_word = get_index_to_word(tokenizer)
    
    text = text.lower()
    # Note: Keras tokenizer uses texts_to_sequences (plural)
    seqs = tokenizer.texts_to_sequences([text])
    if not seqs or not seqs[0]:
        return ""
    
    seq = pad_sequences(seqs, maxlen=max_len, padding='pre')
    pred = model.predict(seq, verbose=0)
    pred_index = np.argmax(pred)
    
    return index_to_word.get(pred_index, "")
