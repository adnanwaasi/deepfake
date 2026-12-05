# deepfake

An experiment in classifying deepfake videos from a single frame. The notebook `waasi.ipynb` takes the first frame of each video in the Celeb-DF folder layout (`Celeb-real`, `Celeb-synthesis`, `YouTube-real`) and resizes it to 64x64. It then trains a small Keras CNN with an LSTM head to predict which of the three classes the video belongs to. The trained model is committed as `video_classifier_model.h5`.

## How it works

1. **Data loading** (`load_videos_from_directory`): each subfolder of `archive/` is one class. For every `.mp4`, `.avi`, `.mov` or `.mkv` file, OpenCV reads the first frame, resizes it to 64x64 and converts it from BGR to RGB. scikit-learn's `LabelEncoder` turns the folder names into integer labels.
2. **Model** (`train_and_evaluate_model`): a Keras `Sequential` model:
   - `Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool`
   - `Reshape((1, 14*14*64)) -> LSTM(128)` (the LSTM sees a single timestep)
   - `Dense(128, relu) -> Dense(num_classes, softmax)`
   - Adam optimizer, sparse categorical cross-entropy, 80/20 train/test split (`random_state=42`)
3. **Training**: `model.fit(..., epochs=1000)`. The notebook then plots training and validation accuracy and saves the model with `model.save('video_classifier_model.h5')`.

## Results recorded in the notebook

- Dataset: 6,529 videos (one frame each) across 3 classes, split into 5,223 training and 1,306 test samples.
- After 1,000 epochs: training accuracy about 0.9996, test accuracy about **0.836**, test loss about 6.2.
- The validation loss keeps rising while training accuracy saturates, so the model overfits. Notes in the notebook put the best stopping point at around epoch 47 to 50.

## Tech stack

Python, TensorFlow / Keras, OpenCV, NumPy, scikit-learn, Matplotlib. The first cell also imports pandas, PyTorch and seaborn, but the training code does not use them.

## Project structure

```
.
├── waasi.ipynb                 # data loading, model definition, training, plots, model saving
└── video_classifier_model.h5   # trained Keras model (~78 MB, HDF5 format)
```

## Setup

```bash
pip install tensorflow opencv-python scikit-learn numpy matplotlib jupyter
```

The dataset is not in this repo. Put it in an `archive/` folder next to the notebook:

```
archive/
├── Celeb-real/
├── Celeb-synthesis/
└── YouTube-real/
```

## Usage

Train by running the cells in order:

```bash
jupyter notebook waasi.ipynb
```

Use the saved model:

```python
import cv2, numpy as np
from keras.models import load_model

model = load_model("video_classifier_model.h5")

cap = cv2.VideoCapture("some_video.mp4")
ok, frame = cap.read()
cap.release()
x = cv2.cvtColor(cv2.resize(frame, (64, 64)), cv2.COLOR_BGR2RGB).astype("float32") / 255.0
probs = model.predict(x[np.newaxis, ...])
# class order (LabelEncoder, alphabetical): Celeb-real, Celeb-synthesis, YouTube-real
```

## Known limitations

- Only the first frame of each video is used, so the LSTM receives a sequence of length 1 and does not model anything over time.
- The model trains for 1,000 epochs with no early stopping, and it clearly overfits (see the results above).
- `train_and_evaluate_model` assigns the result of `fit` to `training_training_history` but returns `history`. Running it in a fresh kernel raises a `NameError` until you fix this.
- The model is saved in the legacy HDF5 (`.h5`) format. Keras recommends the native `.keras` format instead.
