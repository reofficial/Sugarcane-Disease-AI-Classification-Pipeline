## Project Demo Suite

This project contains three notebooks showcasing different stages of an image classification pipeline for sugarcane diseases:

1. **Image Classification Demo** (`random_forest.ipynb`)
2. **PyTorch Ensemble Demo** (`ensemble_cnn.ipynb`)
3. **FastAPI Inference Server** (`ai_server.py`)

---

### 1. Random Forest

A Jupyter notebook demonstrating:

* **Feature Extraction**: color quantization, 3D histogram, and color moments.
* **Data Loading**: reading images from class-labeled directories.
* **Class Imbalance Handling**: SMOTE oversampling in an `imbalanced-learn` pipeline.
* **Model Training & Tuning**: `RandomForestClassifier` with `GridSearchCV`.
* **Evaluation**: accuracy, classification report, and confusion matrix.
* **Saving & Loading**: persisting the trained model with `joblib`.

**Dependencies**

```
numpy
pillow
matplotlib
scikit-learn
imbalanced-learn
joblib
```

**Usage**

1. Install dependencies:

   ```bash
   pip install numpy pillow matplotlib scikit-learn imbalanced-learn joblib
   ```
2. Place your training images under `train/` in subfolders by class.
3. (Optional) Prepare a `test/` folder for predictions.
4. Open in Jupyter or VSCode and run all cells in order.

---

### 2. CNN Ensemble Demo

A notebook showing how to train and ensemble multiple pretrained CNN architectures:

* **Configuration**: hyperparameters, checkpoint directory, and model list.
* **Data Preparation**: training/validation split, augmentations, and weighted loss for class imbalance.
* **Model Building**: adapting ResNet, DenseNet, EfficientNet, etc., to our class count.
* **Training Loop**: scheduler, early stopping, and checkpoint saving.
* **Evaluation**: per-model accuracy bar plots and confusion matrices.
* **Ensembling**: majority-vote across models; confusion matrix for ensemble.
* **Extended Models**: adding new architectures and repeating training/evaluation.

**Dependencies**

```
torch
torchvision
numpy
matplotlib
scikit-learn
pillow
```

**Usage**

1. Install dependencies:

   ```bash
   pip install torch torchvision numpy matplotlib scikit-learn pillow
   ```
2. Organize images under `train/` with subdirectories for each class.
3. Run in Jupyter or as a script to train new models or load existing checkpoints.

---

### 3. FastAPI Inference Server (`ai_server.py`)

A FastAPI application that serves both Random Forest and CNN ensemble predictions:

* **Startup**: loads `.pth` checkpoint files from `cnn_models/` and `random_forest.joblib`.
* **Endpoints**:

  * `POST /predict_rf`: single-model Random Forest inference
  * `POST /predict_ensemble`: parallel CNN ensemble prediction
  * `POST /predict_combined`: returns both RF and CNN ensemble outputs
  * `GET  /health`: server status and loaded models
* **Thread-Safe & Mixed Precision**: uses `ThreadPoolExecutor` and `torch.amp`.
* **Cleanup**: frees GPU memory on shutdown.

**Dependencies**

```
fastapi
uvicorn
torch
torchvision
pillow
joblib
numpy
```

**Usage**

1. Install dependencies:

   ```bash
   pip install fastapi uvicorn torch torchvision pillow joblib numpy
   ```
2. Open predict_image.ipynb and follow the instructions there.
6. (Optional, probably not gonna work) Test via the companion web frontend at [https://asukal.vercel.app](https://asukal.vercel.app). Only works while our backend is live.