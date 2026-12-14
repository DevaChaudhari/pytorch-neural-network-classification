# Neural Network Classification with PyTorch

Hands-on practice building, training and evaluating feed-forward neural networks for classification in PyTorch. Three real tabular datasets cover binary classification, multi-class classification with imbalanced classes, and messy data with categorical features and missing values. Every model is assessed with confusion matrices, accuracy, ROC curves and AUC.

## Architecture

![Neural Network Classification with PyTorch architecture](docs/architecture.png)

Three tabular classifiers that share one reusable training class with checkpoint and resume.

## Skills practised

- **Binary and multi-class classification**: sigmoid output with `BCELoss` vs. raw logits with `CrossEntropyLoss` and `Softmax` + `argmax` for predictions
- **Robust data splitting**: stratified train/validation/test splits with `train_test_split` so class proportions are preserved in every set
- **Preprocessing**: label encoding, one-hot encoding with `pd.get_dummies`, handling missing values, binning continuous scores into classes with `np.digitize`, and feature standardisation with `StandardScaler` (fitted on the training set only to avoid data leakage)
- **Data pipelines**: tensors, `TensorDataset` and mini-batch `DataLoader`s
- **Model design**: choosing depth, width and activations. Linear layers only for linearly separable data, Tanh non-linearities where the decision boundary is not linear
- **Checkpointing**: saving model weights, optimizer state and loss history with `torch.save`, then reloading and resuming training instead of starting from scratch
- **Model evaluation**: confusion matrices (raw and normalized), accuracy, ROC curves, AUC, and the choice of probability threshold
- **Diagnosing training**: reading loss curves to spot overfitting, and recognising when class imbalance stops a model from learning a minority class

## Results

| Problem | Dataset | Model | Metric | Train | Validation | Test |
|---|---|---|---|---|---|---|
| Breast cancer diagnosis (B / M) | Wisconsin Diagnostic Breast Cancer, 569 rows, 30 features | 30 → 8 → 1, linear + sigmoid | AUC | **1.00** | **0.99** | **1.00** |
| Wine quality (4 classes) | Red Wine Quality, 1,599 rows, 11 features | 11 → 16 → 8 → 4, Tanh | Accuracy | **68.1%** | **63.4%** | – |
| Titanic survival | Titanic passengers, 1,310 rows | inputs → 16 → 8 → 1, Tanh + sigmoid | AUC | **0.83** | **0.82** | – |

All models train for 100 epochs, are checkpointed, then resume from the checkpoint for another 100 epochs (SGD, learning rate 0.01, batch size 16).

**Observations**

- **Breast cancer**: the classes are linearly separable, so a network with no hidden non-linearity reaches near-perfect AUC on all three sets. Validation loss bottoms out around epoch 60 and then creeps up while training loss keeps falling, a mild sign of overfitting. Early stopping would select a slightly better model.
- **Wine quality**: the 4 classes are very imbalanced (10 *bad* wines vs. 734 *good*). The model never predicts the *bad* class, and most errors are between the neighbouring *good* and *very good* bands. Grouping scores into fewer classes helps, but class weighting or resampling would be the next step.
- **Titanic**: survival is not linearly separable, so Tanh hidden layers are needed. Validation loss is noisy because the validation set is small. Both sets clear an AUC of 0.8.

## Repository contents

| File | Description |
|---|---|
| [neural_network_classification.ipynb](neural_network_classification.ipynb) | All three classification problems, with outputs, loss curves, confusion matrices and ROC curves |
| [model_builder.py](model_builder.py) | `ModelBuilder` training class: train/validation loop, loss tracking, prediction, plotting, and checkpoint save/load |
| [datasets/](datasets/) | All datasets used (CSV) |
| `bc_checkpoint.pth`, `wine_checkpoint.pth`, `titanic_checkpoint.pth` | Saved training checkpoints (after the first 100 epochs) |

### Datasets

- `datasets/breast_cancer.csv`: [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), UCI Machine Learning Repository
- `datasets/winequality-red.csv`: [Red Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality), UCI Machine Learning Repository (Cortez et al., 2009)
- `datasets/titanic.csv`: Titanic passenger list (class, sex, age, family aboard, ticket, fare, survival)

## Running locally

```bash
pip install -r requirements.txt
jupyter notebook neural_network_classification.ipynb
```

Runs on CPU in about a minute. A CUDA GPU is used automatically if available.
