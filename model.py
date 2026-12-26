
import string
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

# 1. Load data
df = pd.read_csv("quote_dataset.csv")
quotes = df['quote']

# 2. Text preprocessing
quotes = quotes.apply(lambda x: x.lower())
translator = str.maketrans('', '', string.punctuation)
quotes = quotes.apply(lambda x: x.translate(translator))

# 3. Tokenization
vocab_size = 10000
tokenizer = Tokenizer(num_words=vocab_size)
tokenizer.fit_on_texts(quotes)
sequence = tokenizer.texts_to_sequences(quotes)

# 4. Generate sequences
X = []
y = []
for seq in sequence:
    for i in range(1, len(seq)):
        X.append(seq[:i])
        y.append(seq[i])

# 5. Padding & encoding
max_len = max(len(x) for x in X)
X_padded = pad_sequences(X, maxlen=max_len, padding='pre')
y = np.array(y)
y_one_hot = to_categorical(y, num_classes=vocab_size)

# 6. Model definition
embedding_dim = 50
rnn_units = 128

lstm_model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=embedding_dim),
    LSTM(units=rnn_units),
    Dense(units=vocab_size, activation='softmax')
])

# 7. Compilation
lstm_model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 8. Training
epochs = 200
batch_size = 128

history_lstm = lstm_model.fit(
    X_padded, y_one_hot,
    epochs=epochs,
    batch_size=batch_size,
    validation_split=0.1
)

# Save model after training
lstm_model.save('lstm_quote_generator.h5')
