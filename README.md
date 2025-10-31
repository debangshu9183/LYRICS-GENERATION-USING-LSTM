# 🎵 Lyrics Generation using LSTM

This project uses **Long Short-Term Memory (LSTM)** networks to **generate song lyrics** automatically based on an artist’s past songs.  
It learns the structure, rhythm, and vocabulary of lyrics (like Taylor Swift or Charlie Puth) and creates new lines that resemble their style.

---

## 🚀 Project Overview
The model is trained on text corpora of song lyrics and can generate new lyrics given an initial *seed phrase*.  
This is a classic **sequence generation** problem in Natural Language Processing (NLP).

---

## 🧠 Key Features
- Trains an **LSTM-based neural network** to predict the next word or character in a lyric sequence.
- Supports **custom datasets** (e.g., Taylor Swift, Charlie Puth).
- Generates creative lyrics using **temperature-based sampling**.
- Includes a **saved trained model (`.h5`)** for quick reuse.
- Optional **web app interface (`app.py`)** for interactive lyric generation.

---

## 📂 Dataset
The dataset consists of `.csv` files containing lyrics:
- `taylor_swift_lyrics.csv` — Taylor Swift songs  
- `CharliePuth.csv` — Charlie Puth songs  

Each file includes columns such as:
| song | lyrics |
|------|--------|
| Lover | We could leave the Christmas lights up till January... |

---

## 🏗️ Model Architecture
A simple but powerful **Recurrent Neural Network (RNN)** using **LSTM layers**:

Embedding Layer → LSTM (256 units) → Dropout(0.2) → Dense(activation='softmax')

yaml
Copy code

**Training objective:** predict the next word given the previous sequence.

**Loss:** Categorical Crossentropy  
**Optimizer:** Adam

---

## ⚙️ How It Works
1. **Data Preprocessing**
   - Clean lyrics (remove punctuation, lowercase, etc.)
   - Tokenize words
   - Create input–output sequences
   - Pad sequences to a fixed length
2. **Model Training**
   - Trains on lyric sequences for multiple epochs.
   - Saves trained weights as `taylor_swift_lyrics_model.h5`.
3. **Text Generation**
   - Starts with a *seed phrase*
   - Predicts next words iteratively to form complete lines

---

## 🧪 Example Usage
```python
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import pickle

# Load trained model
model = load_model('taylor_swift_lyrics_model.h5')

# Example seed text
seed_text = "I remember when we first met"
next_words = 20

for _ in range(next_words):
    token_list = tokenizer.texts_to_sequences([seed_text])[0]
    token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
    predicted = np.argmax(model.predict(token_list), axis=-1)[0]

    output_word = ""
    for word, index in tokenizer.word_index.items():
        if index == predicted:
            output_word = word
            break
    seed_text += " " + output_word

print(seed_text)
