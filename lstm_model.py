import urllib.request
import string
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# downloading tinyshakespeare data from github 
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
req = urllib.request.urlopen(url)
raw_text = req.read().decode('utf-8')

# Note: if you have the dataset downloaded locally, use the local path instead
# Example: with open(r"C:\Users\smitp\Downloads\shakespeare.txt", "r") as f:
#              raw_text = f.read()

# just taking 50k characters for now otherwise my pc will freeze during training
raw_text = raw_text[:50000]

# text cleaning - basic lowercase and removing punctuation
clean_text = raw_text.lower()
clean_text = clean_text.translate(str.maketrans('', '', string.punctuation))

# tokenization
tok = Tokenizer()
lines = clean_text.split('\n')
tok.fit_on_texts(lines)
vocab_sz = len(tok.word_index) + 1

print("Total unique words:", vocab_sz)

# making sequences
seqs = []
for l in lines:
    tokens = tok.texts_to_sequences([l])[0]
    # creating n-gram sequences for each line
    for i in range(1, len(tokens)):
        seqs.append(tokens[:i+1])

# padding sequences so they are equal length
max_len = max([len(x) for x in seqs])
seqs = np.array(pad_sequences(seqs, maxlen=max_len, padding='pre'))

# splitting into X and y
X = seqs[:, :-1]
y = seqs[:, -1]
y = to_categorical(y, num_classes=vocab_sz)

# defining the model architecture
model = Sequential()
model.add(Embedding(vocab_sz, 100, input_length=max_len-1))
model.add(LSTM(150, return_sequences=True))
model.add(Dropout(0.2)) # added dropout so it doesn't overfit
model.add(LSTM(100))
model.add(Dense(vocab_sz, activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
# print(model.summary()) # uncomment to see model structure

# training
print("Starting training...")
es = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)

# keeping epochs 50, batch size 64. Change if it takes too long
hist = model.fit(X, y, epochs=50, batch_size=64, verbose=1, callbacks=[es])

# function to generate new text based on seed
def gen_text(seed, count):
    res = seed
    for _ in range(count):
        t_list = tok.texts_to_sequences([res])[0]
        t_list = pad_sequences([t_list], maxlen=max_len-1, padding='pre')
        
        preds = model.predict(t_list, verbose=0)
        pred_idx = np.argmax(preds, axis=-1)[0]
        
        out_word = ""
        for word, idx in tok.word_index.items():
            if idx == pred_idx:
                out_word = word
                break
        res += " " + out_word
    return res

# testing the generation
print("\n--- Output ---")
print("Result 1:", gen_text("o romeo", 10))
print("Result 2:", gen_text("to be or not", 10))