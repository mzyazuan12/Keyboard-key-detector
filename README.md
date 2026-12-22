# Keyboard key detector

Tells which key was pressed from the sound it makes. A small experiment in acoustic side channels.

It records labelled key presses, cuts the audio into one clip per press, reduces each clip to 40 averaged MFCCs and trains a random forest on them. It is meant for a handful of distinct keys, such as space, A and Enter.

```sh
pip install -r requirements.txt
python 1_record_and_segment.py
python 2_train_model.py
python 3_predict_keys.py
```

Only record people who have agreed to it.
