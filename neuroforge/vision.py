"""Optional PyTorch CNN backend for small grayscale image classification.

Install with: pip install -e '.[vision]'
The module imports without PyTorch; image training reports a clear install hint.
"""

from __future__ import annotations

import math
import random


def _torch():
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as error:
        raise RuntimeError("Image recognition needs PyTorch. Install it with: pip install -e '.[vision]'") from error
    return torch, nn, DataLoader, TensorDataset


def validate_image_dataset(images, labels, image_size=28):
    """Validate flattened grayscale images and integer labels."""
    if not isinstance(images, list) or not isinstance(labels, list):
        raise ValueError("Images and labels must be lists")
    if not 15 <= len(images) <= 2000 or len(images) != len(labels):
        raise ValueError("Provide 15 to 2000 matching labeled images")
    if not isinstance(image_size, int) or not 8 <= image_size <= 64:
        raise ValueError("Image size must be between 8 and 64 pixels")
    pixels, checked_labels = [], []
    for image, label in zip(images, labels):
        if not isinstance(image, list) or len(image) != image_size * image_size:
            raise ValueError(f"Each image must contain {image_size * image_size} grayscale pixels")
        values = [float(value) for value in image]
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
            raise ValueError("Image pixels must be finite values between 0 and 1")
        if not isinstance(label, str) or not label.strip() or len(label) > 40:
            raise ValueError("Every image needs a class name of 1 to 40 characters")
        pixels.append(values)
        checked_labels.append(label.strip())
    classes = sorted(set(checked_labels))
    if not 2 <= len(classes) <= 10:
        raise ValueError("Image classification supports 2 to 10 classes")
    counts = {name: checked_labels.count(name) for name in classes}
    if min(counts.values()) < 3:
        raise ValueError("Provide at least three images for every class")
    return pixels, checked_labels, classes


def _architecture(torch, nn, class_count):
    class ResidualBlock(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
            )
            self.activation = nn.ReLU(inplace=True)

        def forward(self, value):
            return self.activation(value + self.layers(value))

    class NeuroForgeCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1, bias=False),
                nn.BatchNorm2d(16), nn.ReLU(inplace=True),
                ResidualBlock(16), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                ResidualBlock(32), nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.classifier = nn.Linear(32, class_count)

        def forward(self, value):
            return self.classifier(self.features(value).flatten(1))
    return NeuroForgeCNN


def _device(torch):
    if torch.cuda.is_available():
        return torch.device("cuda"), "CUDA"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), "Apple Metal (MPS)"
    return torch.device("cpu"), "CPU"


def _split(labels, seed=17):
    rng = random.Random(seed)
    groups = {}
    for index, label in enumerate(labels):
        groups.setdefault(label, []).append(index)
    train, validation, test = [], [], []
    for indices in groups.values():
        rng.shuffle(indices)
        n_test = max(1, round(len(indices) * 0.15))
        n_val = max(1, round(len(indices) * 0.15))
        test.extend(indices[:n_test])
        validation.extend(indices[n_test:n_test + n_val])
        train.extend(indices[n_test + n_val:])
    rng.shuffle(train); rng.shuffle(validation); rng.shuffle(test)
    return train, validation, test


def _scores(model, loader, torch, device):
    model.eval()
    correct, total, matrix = 0, 0, None
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            predicted = model(batch_x).argmax(dim=1)
            if matrix is None:
                classes = model.classifier.out_features
                matrix = [[0 for _ in range(classes)] for _ in range(classes)]
            for truth, guess in zip(batch_y.cpu().tolist(), predicted.cpu().tolist()):
                matrix[truth][guess] += 1
                correct += int(truth == guess)
                total += 1
    return {"accuracy": correct / total if total else None,
            "confusion_matrix": matrix, "sample_count": total}


def train_cnn(images, labels, image_size=28, epochs=12, batch_size=16, learning_rate=0.001, seed=17):
    """Train a residual CNN; automatically use CUDA, Apple MPS, or CPU."""
    pixels, names, classes = validate_image_dataset(images, labels, image_size)
    if not isinstance(epochs, int) or not 1 <= epochs <= 50:
        raise ValueError("Epochs must be between 1 and 50")
    if not isinstance(batch_size, int) or not 1 <= batch_size <= 128:
        raise ValueError("Batch size must be between 1 and 128")
    if not math.isfinite(float(learning_rate)) or not 0.00001 <= learning_rate <= 0.1:
        raise ValueError("Learning rate must be between 0.00001 and 0.1")
    torch, nn, DataLoader, TensorDataset = _torch()
    torch.manual_seed(seed)
    device, device_name = _device(torch)
    label_to_id = {name: index for index, name in enumerate(classes)}
    targets = [label_to_id[name] for name in names]
    train_idx, val_idx, test_idx = _split(names, seed)
    x_tensor = torch.tensor(pixels, dtype=torch.float32).reshape(-1, 1, image_size, image_size)
    y_tensor = torch.tensor(targets, dtype=torch.long)

    def loader(indices, shuffle=False):
        return DataLoader(TensorDataset(x_tensor[indices], y_tensor[indices]),
                          batch_size=batch_size, shuffle=shuffle)
    train_loader = loader(train_idx, True)
    model_type = _architecture(torch, nn, len(classes))
    model = model_type().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    criterion = nn.CrossEntropyLoss()
    history = []
    for _ in range(epochs):
        model.train()
        total_loss, count = 0.0, 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_y)
            count += len(batch_y)
        history.append(total_loss / max(1, count))
    model.eval()
    state = {key: value.detach().cpu().tolist() for key, value in model.state_dict().items()}
    return {
        "model": {"format": "neuroforge-cnn", "version": 1, "image_size": image_size,
                  "classes": classes, "state_dict": state},
        "history": history, "device": device_name,
        "architecture": "Residual CNN: Conv-BN-ReLU → residual blocks → global average pooling",
        "evaluation": {"train": _scores(model, loader(train_idx), torch, device),
                       "validation": _scores(model, loader(val_idx), torch, device),
                       "test": _scores(model, loader(test_idx), torch, device)},
        "split_sizes": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
    }



def validate_vision_model(data):
    """Check a serialized CNN model is safe to store as JSON."""
    if not isinstance(data, dict) or data.get("format") != "neuroforge-cnn" or data.get("version") != 1:
        raise ValueError("Not a supported NeuroForge CNN model")
    size, classes, state = data.get("image_size"), data.get("classes"), data.get("state_dict")
    if not isinstance(size, int) or not 8 <= size <= 64:
        raise ValueError("Invalid CNN image size")
    if not isinstance(classes, list) or not 2 <= len(classes) <= 10 or any(not isinstance(v, str) or not v for v in classes):
        raise ValueError("Invalid CNN class labels")
    if not isinstance(state, dict) or len(state) < 10:
        raise ValueError("CNN state dictionary is missing")
    def check(value):
        if isinstance(value, list):
            return all(check(item) for item in value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return math.isfinite(float(value))
        return isinstance(value, int) and value >= 0
    if not all(isinstance(key, str) and check(value) for key, value in state.items()):
        raise ValueError("CNN weights must contain finite numeric arrays")
    return data

def predict_cnn(model_data, pixels):
    """Predict one flattened grayscale image with a serialized CNN."""
    if not isinstance(model_data, dict) or model_data.get("format") != "neuroforge-cnn" or model_data.get("version") != 1:
        raise ValueError("Unsupported NeuroForge CNN model")
    size = model_data.get("image_size")
    classes = model_data.get("classes")
    if not isinstance(size, int) or not 8 <= size <= 64 or not isinstance(classes, list) or not 2 <= len(classes) <= 10:
        raise ValueError("Invalid CNN architecture metadata")
    if not isinstance(pixels, list) or len(pixels) != size * size:
        raise ValueError(f"Image must contain {size * size} grayscale pixels")
    checked = [float(value) for value in pixels]
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in checked):
        raise ValueError("Image pixels must be finite values between 0 and 1")
    torch, nn, _, _ = _torch()
    model_type = _architecture(torch, nn, len(classes))
    model = model_type()
    try:
        state = {key: torch.tensor(value, dtype=torch.float32)
                 for key, value in model_data["state_dict"].items()}
        model.load_state_dict(state, strict=True)
    except (KeyError, RuntimeError, TypeError) as error:
        raise ValueError("CNN weights do not match the supported architecture") from error
    device, device_name = _device(torch)
    model.to(device).eval()
    with torch.no_grad():
        tensor = torch.tensor(checked, dtype=torch.float32).reshape(1, 1, size, size).to(device)
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
    winner = max(range(len(probabilities)), key=probabilities.__getitem__)
    return {"predicted_class": classes[winner], "probabilities": dict(zip(classes, probabilities)),
            "device": device_name}
