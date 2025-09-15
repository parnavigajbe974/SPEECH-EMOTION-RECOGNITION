```python
from data_extractor import load_data
from utils import extract_feature, AVAILABLE_EMOTIONS
from create_csv import write_emodb_csv, write_tess_ravdess_csv, write_custom_csv

from sklearn.metrics import accuracy_score, make_scorer, fbeta_score, mean_squared_error, mean_absolute_error
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV

import matplotlib.pyplot as pl
from time import time
from utils import get_best_estimators, get_audio_config
import numpy as np
import tqdm
import os
import random
import pandas as pd


class EmotionRecognizer:
    """
    A class for building and training a Speech Emotion Recognition (SER) system.
    It handles data loading, feature extraction, and model training using scikit-learn or Keras models.
    """
    def __init__(self, model=None, **kwargs):
        """
        Initializes the EmotionRecognizer.

        Parameters:
        - model (sklearn model, optional): The machine learning model to be used. If `None`, the
          `determine_best_model` method is automatically called to find the best performing model.
        - emotions (list, optional): A list of emotions to recognize. Must be from the available list:
          'neutral', 'calm', 'happy', 'sad', 'angry', 'fear', 'disgust', 'ps' (pleasant surprise), 'boredom'.
          Defaults to ["sad", "neutral", "happy"].
        - tess_ravdess (bool, optional): Whether to include the TESS and RAVDESS datasets. Defaults to `True`.
        - emodb (bool, optional): Whether to include the EMO-DB dataset. Defaults to `True`.
        - custom_db (bool, optional): Whether to include a custom dataset located in `data/train-custom`
          and `data/test-custom`. Defaults to `True`.
        - tess_ravdess_name (str, optional): The filename for the TESS/RAVDESS CSV file.
          Defaults to "tess_ravdess.csv".
        - emodb_name (str, optional): The filename for the EMO-DB CSV file. Defaults to "emodb.csv".
        - custom_db_name (str, optional): The filename for the custom CSV file. Defaults to "custom.csv".
        - features (list, optional): A list of audio features to extract, such as "mfcc", "chroma", "mel".
          Defaults to ["mfcc", "chroma", "mel"].
        - classification (bool, optional): If `True`, the problem is treated as a classification task;
          otherwise, it's a regression task. Defaults to `True`.
        - balance (bool, optional): Whether to balance the dataset (training and testing). Defaults to `True`.
        - override_csv (bool, optional): If `True`, existing CSV files will be overwritten. Defaults to `True`.
        - verbose (int, optional): Controls the verbosity of output messages. `1` shows progress, `0` is silent.
          Defaults to `1`.
        
        Note: If `tess_ravdess`, `emodb`, and `custom_db` are all set to `False`, `tess_ravdess` is
        automatically set to `True` to ensure at least one dataset is used.
        """
        self.emotions = kwargs.get("emotions", ["sad", "neutral", "happy"])
        self._verify_emotions()
        
        self.features = kwargs.get("features", ["mfcc", "chroma", "mel"])
        self.audio_config = get_audio_config(self.features)

        self.tess_ravdess = kwargs.get("tess_ravdess", True)
        self.emodb = kwargs.get("emodb", True)
        self.custom_db = kwargs.get("custom_db", True)
        if not self.tess_ravdess and not self.emodb and not self.custom_db:
            self.tess_ravdess = True
        
        self.classification = kwargs.get("classification", True)
        self.balance = kwargs.get("balance", True)
        self.override_csv = kwargs.get("override_csv", True)
        self.verbose = kwargs.get("verbose", 1)

        self.tess_ravdess_name = kwargs.get("tess_ravdess_name", "tess_ravdess.csv")
        self.emodb_name = kwargs.get("emodb_name", "emodb.csv")
        self.custom_db_name = kwargs.get("custom_db_name", "custom.csv")

        self._set_metadata_filenames()
        self.write_csv()

        self.data_loaded = False
        self.model_trained = False
        
        if not model:
            self.determine_best_model()
        else:
            self.model = model

    def _set_metadata_filenames(self):
        """Sets the file paths for the training and testing CSV metadata files."""
        train_desc_files, test_desc_files = [], []
        if self.tess_ravdess:
            train_desc_files.append(f"train_{self.tess_ravdess_name}")
            test_desc_files.append(f"test_{self.tess_ravdess_name}")
        if self.emodb:
            train_desc_files.append(f"train_{self.emodb_name}")
            test_desc_files.append(f"test_{self.emodb_name}")
        if self.custom_db:
            train_desc_files.append(f"train_{self.custom_db_name}")
            test_desc_files.append(f"test_{self.custom_db_name}")
        self.train_desc_files = train_desc_files
        self.test_desc_files = test_desc_files

    def _verify_emotions(self):
        """Ensures that the specified emotions are valid and available."""
        for emotion in self.emotions:
            if emotion not in AVAILABLE_EMOTIONS:
                raise ValueError(f"Emotion '{emotion}' not recognized. Please use a valid emotion from: {AVAILABLE_EMOTIONS}")

    def get_best_estimators(self):
        """Loads the best pre-tuned estimators from the grid search results."""
        return get_best_estimators(self.classification)

    def write_csv(self):
        """Generates the CSV metadata files for each dataset if they don't already exist."""
        for train_csv, test_csv in zip(self.train_desc_files, self.test_desc_files):
            if not self.override_csv and os.path.isfile(train_csv) and os.path.isfile(test_csv):
                continue

            if self.emodb_name in train_csv:
                write_emodb_csv(self.emotions, train_name=train_csv, test_name=test_csv, verbose=self.verbose)
                if self.verbose:
                    print(f"[+] Generated {self.emodb_name.upper()} CSV File")
            elif self.tess_ravdess_name in train_csv:
                write_tess_ravdess_csv(self.emotions, train_name=train_csv, test_name=test_csv, verbose=self.verbose)
                if self.verbose:
                    print(f"[+] Generated {self.tess_ravdess_name.upper()} CSV File")
            elif self.custom_db_name in train_csv:
                write_custom_csv(emotions=self.emotions, train_name=train_csv, test_name=test_csv, verbose=self.verbose)
                if self.verbose:
                    print(f"[+] Generated {self.custom_db_name.upper()} CSV File")

    def load_data(self):
        """Loads and extracts features from the audio files based on the specified datasets."""
        if not self.data_loaded:
            result = load_data(self.train_desc_files, self.test_desc_files, self.audio_config, self.classification,
                               emotions=self.emotions, balance=self.balance)
            self.X_train = result['X_train']
            self.X_test = result['X_test']
            self.y_train = result['y_train']
            self.y_test = result['y_test']
            self.train_audio_paths = result['train_audio_paths']
            self.test_audio_paths = result['test_audio_paths']
            self.balance = result["balance"]
            if self.verbose:
                print("[+] Data loaded")
            self.data_loaded = True

    def train(self, verbose=1):
        """Trains the model on the loaded data."""
        if not self.data_loaded:
            self.load_data()
        if not self.model_trained:
            self.model.fit(X=self.X_train, y=self.y_train)
            self.model_trained = True
            if verbose:
                print("[+] Model trained")

    def predict(self, audio_path):
        """
        Predicts the emotion of a given audio file.
        
        Parameters:
        - audio_path (str): The path to the audio file.
        
        Returns:
        - The predicted emotion.
        """
        feature = extract_feature(audio_path, **self.audio_config).reshape(1, -1)
        return self.model.predict(feature)[0]

    def predict_proba(self, audio_path):
        """
        Predicts the probability of each emotion for a given audio file.
        
        Parameters:
        - audio_path (str): The path to the audio file.
        
        Returns:
        - A dictionary with emotions as keys and their probabilities as values.
        """
        if not self.classification:
            raise NotImplementedError("Probability prediction is only available for classification problems.")
        
        feature = extract_feature(audio_path, **self.audio_config).reshape(1, -1)
        proba = self.model.predict_proba(feature)[0]
        return {emotion: prob for emotion, prob in zip(self.model.classes_, proba)}

    def grid_search(self, params, n_jobs=2, verbose=1):
        """
        Performs a GridSearchCV to find the best parameters for the current model.

        Parameters:
        - params (dict): A dictionary of parameters to test.
        - n_jobs (int, optional): The number of jobs to run in parallel. Defaults to `2`.
        - verbose (int, optional): Verbosity level for the grid search. Defaults to `1`.

        Returns:
        - A tuple containing the best estimator, best parameters, and best score.
        """
        scorer = make_scorer(accuracy_score) if self.classification else make_scorer(mean_absolute_error)
        grid = GridSearchCV(estimator=self.model, param_grid=params, scoring=scorer,
                            n_jobs=n_jobs, verbose=verbose, cv=3)
        grid_result = grid.fit(self.X_train, self.y_train)
        return grid_result.best_estimator_, grid_result.best_params_, grid_result.best_score_

    def determine_best_model(self):
        """
        Evaluates the performance of different pre-tuned models and sets the best one as the
        main model. This process can take a few minutes as it trains each model.
        """
        if not self.data_loaded:
            self.load_data()
        
        estimators = self.get_best_estimators()
        results = []

        if self.verbose:
            estimators = tqdm.tqdm(estimators, desc="Evaluating models")

        for estimator, _, _ in estimators:
            detector = EmotionRecognizer(estimator, emotions=self.emotions, tess_ravdess=self.tess_ravdess,
                                         emodb=self.emodb, custom_db=self.custom_db, classification=self.classification,
                                         features=self.features, balance=self.balance, override_csv=False, verbose=0)
            
            # Use already loaded data to avoid re-extraction
            detector.X_train = self.X_train
            detector.X_test = self.X_test
            detector.y_train = self.y_train
            detector.y_test = self.y_test
            detector.data_loaded = True
            
            detector.train(verbose=0)
            score = detector.test_score()
            results.append((detector.model, score))

        # Sort results: descending for classification (higher is better), ascending for regression (lower is better)
        results.sort(key=lambda item: item[1], reverse=self.classification)
        best_estimator, best_score = results[0]
        self.model = best_estimator
        self.model_trained = True

        if self.verbose:
            if self.classification:
                print(f"[+] Best model determined: {self.model.__class__.__name__} with {best_score * 100:.3f}% test accuracy")
            else:
                print(f"[+] Best model determined: {self.model.__class__.__name__} with {best_score:.5f} mean squared error")

    def test_score(self):
        """Calculates the score on the test data (accuracy for classification, MSE for regression)."""
        y_pred = self.model.predict(self.X_test)
        return accuracy_score(self.y_test, y_pred) if self.classification else mean_squared_error(self.y_test, y_pred)

    def train_score(self):
        """Calculates the score on the training data."""
        y_pred = self.model.predict(self.X_train)
        return accuracy_score(self.y_train, y_pred) if self.classification else mean_squared_error(self.y_train, y_pred)
    
    def train_fbeta_score(self, beta):
        """Calculates the F-beta score on the training data."""
        y_pred = self.model.predict(self.X_train)
        return fbeta_score(self.y_train, y_pred, beta, average='micro')

    def test_fbeta_score(self, beta):
        """Calculates the F-beta score on the test data."""
        y_pred = self.model.predict(self.X_test)
        return fbeta_score(self.y_test, y_pred, beta, average='micro')

    def confusion_matrix(self, percentage=True, labeled=True):
        """
        Computes and returns a confusion matrix for the test data.

        Parameters:
        - percentage (bool, optional): If `True`, shows percentages instead of raw counts. Defaults to `True`.
        - labeled (bool, optional): If `True`, labels the rows and columns with emotion names. Defaults to `True`.
        
        Returns:
        - A pandas DataFrame representing the confusion matrix.
        """
        if not self.classification:
            raise NotImplementedError("Confusion matrix is only available for classification.")
        
        y_pred = self.model.predict(self.X_test)
        matrix = confusion_matrix(self.y_test, y_pred, labels=self.emotions).astype(np.float32)
        
        if percentage:
            for i in range(len(matrix)):
                matrix[i] = matrix[i] / np.sum(matrix[i])
            matrix *= 100
        
        if labeled:
            matrix = pd.DataFrame(matrix, index=[f"true_{e}" for e in self.emotions],
                                  columns=[f"predicted_{e}" for e in self.emotions])
        return matrix

    def draw_confusion_matrix(self):
        """Displays a plot of the confusion matrix."""
        matrix = self.confusion_matrix(percentage=False, labeled=False)
        pl.imshow(matrix, cmap="binary")
        pl.show()

    def get_n_samples(self, emotion, partition):
        """
        Counts the number of samples for a specific emotion in a given partition ('test' or 'train').
        """
        if partition not in {"test", "train"}:
            raise ValueError("Partition must be 'test' or 'train'.")
        
        data = self.y_test if partition == "test" else self.y_train
        return sum(1 for y in data if y == emotion)

    def get_samples_by_class(self):
        """
        Returns a DataFrame showing the number of samples for each emotion in the training and testing sets.
        """
        if not self.data_loaded:
            self.load_data()
        
        train_counts = [self.get_n_samples(e, "train") for e in self.emotions]
        test_counts = [self.get_n_samples(e, "test") for e in self.emotions]
        total_counts = [t + s for t, s in zip(train_counts, test_counts)]
        
        total_train = sum(train_counts)
        total_test = sum(test_counts)
        grand_total = total_train + total_test
        
        data = {"train": train_counts + [total_train],
                "test": test_counts + [total_test],
                "total": total_counts + [grand_total]}
        
        index_labels = self.emotions + ["total"]
        return pd.DataFrame(data=data, index=index_labels)

    def get_random_emotion(self, emotion, partition="train"):
        """
        Returns the index of a random audio sample for a given emotion and partition.
        """
        if partition not in {"test", "train"}:
            raise TypeError("Unknown partition. Only 'train' or 'test' is accepted.")
        
        y_data = self.y_train if partition == "train" else self.y_test
        indices = [i for i, y in enumerate(y_data) if y == emotion]
        
        if not indices:
            raise ValueError(f"No samples found for emotion '{emotion}' in partition '{partition}'.")
        
        return random.choice(indices)


def plot_histograms(classifiers=True, beta=0.5, n_classes=3, verbose=1):
    """
    Visualizes the performance of different estimators with histograms.

    Parameters:
    - classifiers (bool, optional): If `True`, plots classifiers; otherwise, plots regressors.
    - beta (float, optional): Beta value for calculating the F-beta score.
    - n_classes (int, optional): The number of classes in the dataset.
    - verbose (int, optional): Controls the verbosity of the output.
    """
    estimators = get_best_estimators(classifiers)
    final_results = {}
    
    for estimator, _, cv_score in estimators:
        final_results[estimator.__class__.__name__] = []
        
        for sample_size in [0.01, 0.1, 1.0]:
            result = {}
            detector = EmotionRecognizer(estimator, verbose=0, override_csv=False)
            detector.load_data()
            
            n_train_samples = int(len(detector.X_train) * sample_size)
            n_test_samples = int(len(detector.X_test) * sample_size)
            
            detector.X_train = detector.X_train[:n_train_samples]
            detector.X_test = detector.X_test[:n_test_samples]
            detector.y_train = detector.y_train[:n_train_samples]
            detector.y_test = detector.y_test[:n_test_samples]
            
            t_train = time()
            detector.train(verbose=0)
            t_train = time() - t_train
            
            t_test = time()
            test_accuracy = detector.test_score()
            t_test = time() - t_test
            
            result['train_time'] = t_train
            result['pred_time'] = t_test
            result['acc_train'] = cv_score
            result['acc_test'] = test_accuracy
            result['f_train'] = detector.train_fbeta_score(beta)
            result['f_test'] = detector.test_fbeta_score(beta)
            
            if verbose:
                print(f"[+] {estimator.__class__.__name__} with {sample_size * 100}% ({n_train_samples}) data samples achieved {cv_score * 100:.3f}% Validation Score in {t_train:.3f}s & {test_accuracy * 100:.3f}% Test Score in {t_test:.3f}s")
            
            final_results[estimator.__class__.__name__].append(result)
    
    if verbose:
        print()
    visualize(final_results, n_classes)


def visualize(results, n_classes):
    """
    Visualizes performance metrics for various estimators.
    """
    n_estimators = len(results)
    
    accuracy = 1 / n_classes
    f1 = 1 / n_classes
    
    fig, ax = pl.subplots(2, 4, figsize=(11, 7))
    bar_width = 0.4
    colors = [(random.random(), random.random(), random.random()) for _ in range(n_estimators)]
    
    for k, learner in enumerate(results.keys()):
        for j, metric in enumerate(['train_time', 'acc_train', 'f_train', 'pred_time', 'acc_test', 'f_test']):
            for i in np.arange(3):
                x = bar_width * n_estimators
                ax[j // 3, j % 3].bar(i * x + k * bar_width, results[learner][i][metric], width=bar_width, color=colors[k])
                ax[j // 3, j % 3].set_xticks([x - 0.2, x * 2 - 0.2, x * 3 - 0.2])
                ax[j // 3, j % 3].set_xticklabels(["1%", "10%", "100%"])
                ax[j // 3, j % 3].set_xlabel("Training Set Size")
                ax[j // 3, j % 3].set_xlim((-0.2, x * 3))
    
    ax[0, 0].set_ylabel("Time (in seconds)")
    ax[0, 1].set_ylabel("Accuracy Score")
    ax[0, 2].set_ylabel("F-score")
    ax[1, 0].set_ylabel("Time (in seconds)")
    ax[1, 1].set_ylabel("Accuracy Score")
    ax[1, 2].set_ylabel("F-score")
    
    ax[0, 0].set_title("Model Training")
    ax[0, 1].set_title("Accuracy Score on Training Subset")
    ax[0, 2].set_title("F-score on Training Subset")
    ax[1, 0].set_title("Model Predicting")
    ax[1, 1].set_title("Accuracy Score on Testing Set")
    ax[1, 2].set_title("F-score on Testing Set")
    
    ax[0, 1].axhline(y=accuracy, xmin=-0.1, xmax=3.0, linewidth=1, color='k', linestyle='dashed')
    ax[1, 1].axhline(y=accuracy, xmin=-0.1, xmax=3.0, linewidth=1, color='k', linestyle='dashed')
    ax[0, 2].axhline(y=f1, xmin=-0.1, xmax=3.0, linewidth=1, color='k', linestyle='dashed')
    ax[1, 2].axhline(y=f1, xmin=-0.1, xmax=3.0, linewidth=1, color='k', linestyle='dashed')
    
    ax[0, 1].set_ylim((0, 1))
    ax[0, 2].set_ylim((0, 1))
    ax[1, 1].set_ylim((0, 1))
    ax[1, 2].set_ylim((0, 1))
    
    ax[0, 3].set_visible(False)
    ax[1, 3].axis('off')
    
    for i, learner in enumerate(results.keys()):
        pl.bar(0, 0, color=colors[i], label=learner)
    pl.legend()
    
    pl.suptitle("Performance Metrics for Three Supervised Learning Models", fontsize=16, y=1.10)
    pl.tight_layout()
    pl.show()

```
