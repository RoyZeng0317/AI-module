# import tensorflow as tf
# pip install openpyxl
import pandas as pd, openpyxl
from pathlib import Path
from tensorflow.keras import Sequential, layers

BASE_DIR = Path(__file__).resolve().parents[1]
io = BASE_DIR / "data" / "Stocks Info" / "6116-20090105-20261218.xlsx"
# data = pd.read_excel("../data/Stocks Info/6116-20090105-20261218.xlsx")
data = pd.read_excel(io, header=1, usecols="A, L")

model = Sequential([
    layers.Input(shpae=(30, 5)),
    layers.LSTM(64, return_sequences=True),
    layers.LSTM(32),
    layers.Dense(16, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.fit()
pred = model.predict()
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

close = data["未調整收盤價(元)"]
print(close.head())

print(data.head())