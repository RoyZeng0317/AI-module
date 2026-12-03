# pip install pydub
# conda install ffpeg
# pip install ffprobe
import os
os.chdir('/content/drive/MyDrive/Colab Notebooks/voice')

from pydub import AudioSegment
song = AudioSegment.from_mp3("test.mp3")
print(song)

    