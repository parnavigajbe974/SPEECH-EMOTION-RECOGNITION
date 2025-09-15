# SPEECH-EMOTION-RECOGNITION
-----

# Speech Emotion Recognition: A Project Guide

This repository provides a comprehensive toolkit for building and training a **Speech Emotion Recognition (SER)** system. The goal is to create a model that can listen to human speech and figure out what emotion is being expressed. This technology has all sorts of practical applications, from making a chatbot sound more empathetic to personalizing product recommendations based on a customer's mood.

-----


### Requirements

This project is built on **Python 3.6+**. You'll also need a few key libraries, which you can install easily.

  * **tensorflow**: A powerful open-source library for machine learning.
  * **librosa==0.6.3**: A must-have for audio analysis.
  * **numpy**: Essential for handling numerical data.
  * **pandas**: Great for data manipulation.
  * **soundfile==0.9.0** and **wave**: For working with audio files.
  * **scikit-learn==0.24.2**: Provides a wide range of machine learning tools.
  * **matplotlib==2.2.3**: For plotting and visualizing data.
  * **pyaudio==0.2.11**: Needed to record audio from your microphone.

You can install all these at once by running the following command:

```
pip3 install -r requirements.txt
```

You might also want to install **ffmpeg** (optional) if you need to convert audio files. The included `convert_wavs.py` script can do this for you, transforming audio into the required 16000Hz sample rate and mono channel format.

### Datasets

This project uses four different datasets to train and test the models. They've been pre-downloaded and formatted for you in the `data` folder.

  * **RAVDESS**: The **R**yson **A**udio-**V**isual **D**atabase of **E**motional **S**peech and **S**ong features 24 actors (half male, half female) speaking two different phrases with various emotions.
  * **TESS**: The **T**oronto **E**motional **S**peech **S**et, created by two actresses who spoke a set of 200 target words with different emotions.
  * **Custom**: A personal, smaller dataset located in the `data/train-custom` and `data/test-custom` folders. You can easily add your own recordings here—just make sure they're in the right format and named with the emotion at the end (e.g., `"my_audio_file_happy.wav"`).

### Emotions

The system can currently recognize nine different emotions: "neutral," "calm," "happy," "sad," "angry," "fear," "disgust," "ps" (pleasant surprise), and "boredom."

-----

## How It Works: Feature Extraction

The core of any SER system is **feature extraction**. This is the process of taking raw audio—a complex sound wave—and transforming it into a simplified set of data that a machine learning model can understand. It's like summarizing a long story into a few key bullet points.

This repository uses a few popular features from the `librosa` library:

  * **MFCC** (Mel-frequency Cepstral Coefficients): These capture the unique characteristics of a person's voice, like timbre.
  * **Chromagram**: This represents the "pitch class" of a sound, helping to identify musical notes or tonal patterns.
  * **MEL Spectrogram Frequency**: A visual representation of the audio's frequency content over time, adjusted to how humans perceive sound.
  * **Contrast**: Measures the difference in volume between the loudest and quietest parts of the audio, which can indicate emotional intensity.

-----

## Tuning Your Model: Grid Search

**Grid search** is a method for finding the best possible settings (hyperparameters) for your machine learning model. It works by testing every single combination of parameters you give it to see which one performs the best.

The results of a pre-run grid search are already saved in the `grid` folder. However, if you want to try your own settings, you can edit `parameters.py` and run the following command:

```
python grid_search.py
```

Be aware that this process can take a long time, but once it's done, the best-performing model will be saved for later use.

-----

## Examples

### Example 1: Basic Classification with 3 Emotions

Here's how to set up, train, and test a simple model to classify "sad," "neutral," and "happy" emotions.

```python
from emotion_recognition import EmotionRecognizer
from sklearn.svm import SVC
# Start with a model, like Support Vector Classifier (SVC)
my_model = SVC()
# Create an instance of EmotionRecognizer, specifying the emotions you want to use
rec = EmotionRecognizer(model=my_model, emotions=['sad', 'neutral', 'happy'], balance=True, verbose=0)
# Train the model on the data
rec.train()
# Check how well it did
print("Test score:", rec.test_score())
print("Train score:", rec.train_score())
```

**Output:**

```
Test score: 0.8148148148148148
Train score: 1.0
```

To automatically find the best model from the grid search results, you can use `determine_best_model()`:

```python
# This loads the best model found by grid search and sets it up
rec.determine_best_model()
# See which model was chosen
print(rec.model.__class__.__name__, "is the best")
# Get its test score
print("Test score:", rec.test_score())
```

**Output:**

```
MLPClassifier is the best
Test Score: 0.8958333333333334
```

You can then use the `predict()` method to classify a new audio file:

```python
# Predict the emotion of a neutral speech file
print("Prediction:", rec.predict("data/emodb/wav/15a04Nc.wav"))
# Predict the emotion of a sad speech file
print("Prediction:", rec.predict("data/validation/Actor_25/25_01_01_01_back_sad.wav"))
```

**Output:**

```
Prediction: neutral
Prediction: sad
```

### Example 2: Using Deep Learning with RNNs

If you want to use a more advanced approach, you can use Recurrent Neural Networks (RNNs) to classify five emotions: "angry," "sad," "neutral," "ps," and "happy."

```python
from deep_emotion_recognition import DeepEmotionRecognizer
# Initialize the deep learning model
deeprec = DeepEmotionRecognizer(emotions=['angry', 'sad', 'neutral', 'ps', 'happy'], n_rnn_layers=2, n_dense_layers=2, rnn_units=128, dense_units=128)
# Train the model
deeprec.train()
# Get the accuracy
print(deeprec.test_score())
# Predict an angry audio sample
prediction = deeprec.predict('data/validation/Actor_10/03-02-05-02-02-02-10_angry.wav')
print(f"Prediction: {prediction}")
```

**Output:**

```
0.7717948717948718
Prediction: angry
```

You can also get a **confusion matrix** to see exactly which emotions were correctly and incorrectly classified:

```python
print(deeprec.confusion_matrix(percentage=True, labeled=True))
```

**Output:**

```
                 predicted_angry  predicted_sad  predicted_neutral  predicted_ps  predicted_happy
true_angry             80.769226        7.692308           3.846154       5.128205         2.564103
true_sad               12.820514        73.076920           3.846154       6.410257         3.846154
true_neutral            1.282051        1.282051          79.487183       1.282051        16.666668
true_ps                10.256411        3.846154           1.282051      79.487183         5.128205
true_happy              5.128205        8.974360           7.692308       8.974360        69.230774
```

-----

## Classifiers and Regressors

This project supports a wide range of both machine learning classifiers and regressors.

### Classifiers

  * SVC
  * RandomForestClassifier
  * GradientBoostingClassifier
  * KNeighborsClassifier
  * MLPClassifier
  * BaggingClassifier
  * Recurrent Neural Networks (Keras)

### Regressors

  * SVR
  * RandomForestRegressor
  * GradientBoostingRegressor
  * KNeighborsRegressor
  * MLPRegressor
  * BaggingRegressor
  * Recurrent Neural Networks (Keras)

-----

## Test Your Own Voice

Ready to try it out? You can test the system with your own voice by running the `test.py` script.

```
python test.py
```

Just wait for the "Please talk" prompt, speak into your microphone, and the model will analyze your emotion when you stop.

For more options, including changing the emotions to recognize or the model to use, type `python test.py --help`.

-----

## Visualization

You can also visualize the results of your grid search with histograms to compare different algorithms' performance.

```python
from emotion_recognition import plot_histograms
plot_histograms(classifiers=True)
```

**Output:**
\<img src="[https://i.imgur.com/8QoO554.png](https://www.google.com/search?q=https://i.imgur.com/8QoO554.png)"\>

-----

## Citation

If you use this work, please consider citing it with the following BibTeX entry:

```bibtex
@software{speech_emotion_recognition_2019,
 author        = {Abdeladim Fadheli},
 title         = {Speech Emotion Recognition},
 version       = {1.0.0},
 year          = {2019},
 publisher     = {GitHub},
 journal       = {GitHub repository},
 url           = {https://github.com/x4nth055/emotion-recognition-using-speech}
}
```
