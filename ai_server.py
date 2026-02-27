import io
import os
import torch
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from torchvision import transforms
from torchvision import models
from PIL import Image
import torch.nn as nn
from concurrent.futures import ThreadPoolExecutor
from torch.amp import autocast
import threading
import joblib  # Added for Random Forest model loading

# ── Configuration ──────────────────────────────────────────────────────────────
CHECKPOINT_DIR = "cnn_models"
INPUT_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASS_LABELS = ["Banded Chlorosis", "Brown Rust", "Brown Spot", "Healthy", "Viral", "Yellow Leaf"]
MAX_WORKERS = min(15, os.cpu_count() or 4)
RANDOM_FOREST_MODEL = "random_forest.joblib"  # Path to the saved Random Forest model
IMAGE_SIZE = (256, 256)  # For Random Forest model
N_BINS = 16  # For Random Forest model
INCLUDE_MOMENTS = True  # For Random Forest model

# Model factories
MODEL_FACTORIES = [
    ("resnet50", lambda: models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)),
    ("densenet121", lambda: models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)),
    ("efficientnet_b0", lambda: models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)),
    ("mobilenet_v3_small", lambda: models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)),
    ("regnet_x_400mf", lambda: models.regnet_x_400mf(weights=models.RegNet_X_400MF_Weights.IMAGENET1K_V2)),
    ("alexnet", lambda: models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)),
    ("vgg16", lambda: models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)),
    ("squeezenet1_0", lambda: models.squeezenet1_0(weights=models.SqueezeNet1_0_Weights.IMAGENET1K_V1)),
    ("googlenet", lambda: models.googlenet(weights=models.GoogLeNet_Weights.IMAGENET1K_V1)),
    ("shufflenet_v2_x1_0", lambda: models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1)),
    ("mobilenet_v3_large", lambda: models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)),
    ("resnext50_32x4d", lambda: models.resnext50_32x4d(weights=models.ResNeXt50_32X4D_Weights.IMAGENET1K_V1)),
    ("wide_resnet50_2", lambda: models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)),
    ("mnasnet1_0", lambda: models.mnasnet1_0(weights=models.MNASNet1_0_Weights.IMAGENET1K_V1)),
    ("regnet_y_400mf", lambda: models.regnet_y_400mf(weights=models.RegNet_Y_400MF_Weights.IMAGENET1K_V1)),
]

# ── Device ────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ── Helper Functions ──────────────────────────────────────────────────────────
def build_model(name, factory_fn, num_classes=len(CLASS_LABELS)):
    model = factory_fn()
    for param in model.parameters():
        param.requires_grad = False
    if hasattr(model, 'fc'):
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes).to(device)
    elif hasattr(model, 'classifier'):
        cls = model.classifier
        if isinstance(cls, nn.Linear):
            num_ftrs = cls.in_features
            model.classifier = nn.Linear(num_ftrs, num_classes).to(device)
        elif isinstance(cls, nn.Sequential) and name.startswith('squeezenet'):
            num_ftrs = cls[1].in_channels
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.5),
                nn.Conv2d(num_ftrs, num_classes, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1))
            ).to(device)
        else:
            for i in reversed(range(len(cls))):
                if isinstance(cls[i], nn.Linear):
                    num_ftrs = cls[i].in_features
                    cls[i] = nn.Linear(num_ftrs, num_classes).to(device)
                    break
            model.classifier = cls
    else:
        raise ValueError(f"{name} has no classifier")
    modules = list(model.named_children())
    if modules:
        last_module_name, last_module = modules[-2]
        for param in last_module.parameters():
            param.requires_grad = True
        print(f"{name}: Unfroze module '{last_module_name}'")
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{name}: {trainable_params} trainable parameters")
    return model.to(device)

def majority_vote(predictions_list):
    arr = np.stack(predictions_list, axis=1)
    return np.apply_along_axis(lambda x: np.bincount(x).argmax(), 1, arr)

# ── Random Forest Feature Extraction Functions ──────────────────────────────────
def quantize_image(img, n_bins=N_BINS):
    """
    Resize and quantize image to a uniform color grid.
    
    Args:
        img: PIL Image in RGB mode.
        n_bins: Number of bins per channel.
        
    Returns:
        Quantized numpy array of shape (H, W, 3) with integer bin indices.
    """
    img_resized = img.resize(IMAGE_SIZE)
    arr = np.array(img_resized) / 255.0
    arr_q = (arr * (n_bins - 1)).astype(int)
    return arr_q

def compute_color_hist(arr_q, n_bins=N_BINS):
    """
    Compute a normalized 3D color histogram from quantized image.
    
    Args:
        arr_q: Quantized image array of shape (H, W, 3).
        n_bins: Number of bins per channel.
        
    Returns:
        Flattened normalized histogram of length n_bins**3.
    """
    flat = arr_q.reshape(-1, 3)
    idx = flat[:, 0] * (n_bins**2) + flat[:, 1] * n_bins + flat[:, 2]
    hist = np.bincount(idx, minlength=n_bins**3)
    return hist / hist.sum()

def compute_color_moments(arr):
    """
    Compute first three moments (mean, std, skew) for each RGB channel.
    
    Args:
        arr: Normalized image array of shape (H, W, 3) with values [0,1].
        
    Returns:
        Vector of length 9 (3 moments × 3 channels).
    """
    means = arr.mean(axis=(0,1))
    stds = arr.std(axis=(0,1))
    skews = ((arr - means)**3).mean(axis=(0,1)) / (stds**3 + 1e-8)
    return np.concatenate([means, stds, skews])

def extract_features(img):
    """
    Extract color-based features from a PIL image.
    
    Args:
        img: PIL Image in RGB mode
        
    Returns:
        Feature vector combining histogram and optional moments.
    """
    arr_norm = np.array(img.resize(IMAGE_SIZE)) / 255.0
    arr_q = (arr_norm * (N_BINS - 1)).astype(int)
    
    hist = compute_color_hist(arr_q, n_bins=N_BINS)
    features = hist
    
    if INCLUDE_MOMENTS:
        moments = compute_color_moments(arr_norm)
        features = np.concatenate([hist, moments])
        
    return features

# ── Load Models at Startup ────────────────────────────────────────────────────
models_dict = {}
for name, factory_fn in MODEL_FACTORIES:
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{name}.pth")
    if os.path.exists(checkpoint_path):
        model = build_model(name, factory_fn)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.eval()
        models_dict[name] = model
        print(f"Loaded {name} into memory")
    else:
        print(f"Warning: Checkpoint for {name} not found, skipping")

# Load Random Forest model
rf_model = None
if os.path.exists(RANDOM_FOREST_MODEL):
    try:
        rf_model = joblib.load(RANDOM_FOREST_MODEL)
        print(f"Random Forest model loaded successfully from {RANDOM_FOREST_MODEL}")
    except Exception as e:
        print(f"Error loading Random Forest model: {e}")
else:
    print(f"Warning: Random Forest model file {RANDOM_FOREST_MODEL} not found")

# ── Transforms ────────────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(INPUT_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# ── FastAPI App ──────────────────────────────────────────────────────────────
app = FastAPI(title="Plant Disease Classifier")

# ── CORS Middleware ───────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Thread-Safe Inference Function ────────────────────────────────────────────
def infer_model(name, model, tensor, lock):
    with lock:
        with torch.no_grad():
            with autocast('cuda' if device.type == 'cuda' else 'cpu'):
                logits = model(tensor)
                pred_idx = int(logits.argmax(dim=1).item())
    return pred_idx

# ── Random Forest Prediction Endpoint ──────────────────────────────────────────
@app.post("/predict_rf")
async def predict_random_forest(file: UploadFile = File(...)):
    if rf_model is None:
        return JSONResponse(
            content={
                "ok": False,
                "classification": None,
                "msg": "Random Forest model not loaded"
            }
        )
    
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        return JSONResponse(
            content={
                "ok": False,
                "classification": None,
                "msg": "Could not read image file"
            }
        )
    
    try:
        # Extract features using the same process as in training
        features = extract_features(img)
        
        # Reshape for prediction (samples, features)
        features = features.reshape(1, -1)
        
        # Make prediction
        prediction = rf_model.predict(features)[0]
        
        return JSONResponse(
            content={
                "ok": True,
                "classification": prediction,
                "msg": "Random Forest prediction"
            }
        )
    except Exception as e:
        return JSONResponse(
            content={
                "ok": False,
                "classification": None,
                "msg": f"Random Forest inference failed: {str(e)}"
            }
        )

# ── Ensemble Endpoint with Parallel Inference ────────────────────────────────
@app.post("/predict_ensemble")
async def predict_ensemble(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        return JSONResponse(
            content={
                "ok": False,
                "classification": None,
                "msg": "Could not read image file"
            }
        )

    try:
        tensor = transform(img).unsqueeze(0).to(device)
        if not models_dict:
            return JSONResponse(
                content={
                    "ok": False,
                    "classification": None,
                    "msg": "No models loaded for ensemble prediction"
                }
            )
        
        # Parallel inference
        predictions = []
        lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(infer_model, name, model, tensor, lock)
                for name, model in models_dict.items()
            ]
            predictions = [future.result() for future in futures]
        
        # Majority voting
        # ensemble_pred = majority_vote([predictions])[0]
        ensemble_pred = np.bincount(predictions).argmax()
        label = CLASS_LABELS[ensemble_pred]
        
        return JSONResponse(
            content={
                "ok": True,
                "classification": label,
                "msg": f"Ensemble prediction using {len(predictions)} models"
            }
        )
    except Exception as e:
        return JSONResponse(
            content={
                "ok": False,
                "classification": None,
                "msg": f"Ensemble inference failed: {str(e)}"
            }
        )
@app.post("/predict_combined")
async def predict_combined(file: UploadFile = File(...)):
    # Read and validate image
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        return JSONResponse(
            content={
                "ok": False,
                "classification_rf": None,
                "classification_ensemble": None,
                "msg": "Could not read image file"
            }
        )

    # -------- Random Forest Inference --------
    rf_label = None
    rf_msg = ""
    if rf_model is None:
        rf_msg = "Random Forest model not loaded"
    else:
        try:
            features = extract_features(img).reshape(1, -1)
            rf_pred = rf_model.predict(features)[0]
            rf_label = rf_pred
            rf_msg = "Random Forest prediction"
        except Exception as e:
            rf_msg = f"Random Forest inference failed: {str(e)}"

    # -------- Deep Ensemble Inference --------
    ensemble_label = None
    ensemble_msg = ""
    try:
        tensor = transform(img).unsqueeze(0).to(device)
        if not models_dict:
            ensemble_msg = "No models loaded for ensemble prediction"
        else:
            lock = threading.Lock()
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                futures = [
                    executor.submit(infer_model, name, model, tensor, lock)
                    for name, model in models_dict.items()
                ]
                preds = [f.result() for f in futures]
            idx = majority_vote([preds])[0]
            ensemble_label = CLASS_LABELS[idx]
            ensemble_msg = f"Ensemble prediction using {len(preds)} models"
    except Exception as e:
        ensemble_msg = f"Ensemble inference failed: {str(e)}"

    # Return combined results
    return JSONResponse(
        content={
            "ok": True,
            "results": [
                {
                    "model": "Random Forest",
                    "classification": rf_label,
                    "msg": rf_msg
                },
                {
                    "model": "CNN Ensemble",
                    "classification": ensemble_label,
                    "msg": ensemble_msg
                }
            ]
        }
    )

# ── Health Check ──────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(device),
        "loaded_models": len(models_dict),
        "model_names": list(models_dict.keys()),
        "random_forest_loaded": rf_model is not None
    }

# ── Cleanup on Shutdown ──────────────────────────────────────────────────────
@app.on_event("shutdown")
def cleanup():
    global models_dict, rf_model
    for model in models_dict.values():
        del model
    models_dict = {}
    rf_model = None
    torch.cuda.empty_cache()
    print("Cleaned up models and GPU memory")