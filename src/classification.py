from __future__ import annotations

"""Trích đặc trưng thủ công và huấn luyện classifier truyền thống.

Đồ án không dùng deep learning làm detector chính. Vì vậy mỗi candidate patch
được biến thành vector HOG + LBP + HSV rồi đưa vào SVM/KNN để phân biệt
`pothole` và `not-pothole`.
"""

from pathlib import Path
from typing import Literal
from collections import Counter

import cv2
import joblib
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.utils import ensure_dir


def extract_features(patch: np.ndarray, patch_size: tuple[int, int] = (64, 64)) -> np.ndarray:
    """Biến một crop ảnh candidate thành vector đặc trưng số học.

    - HOG: mô tả hướng gradient/biên, phù hợp với viền ổ gà.
    - LBP: mô tả texture cục bộ, giúp phân biệt vùng hư hỏng với nền đường.
    - HSV histogram: mô tả phân bố màu/độ sáng của patch.
    """
    # Patch candidate có kích thước khác nhau, nên phải resize về cùng kích thước
    # trước khi trích đặc trưng. Nếu không, vector HOG/LBP/HSV sẽ không cùng chiều.
    resized = cv2.resize(patch, patch_size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # HOG thường tạo vector dài nhất; đây là đặc trưng chính về hình dạng/biên.
    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )

    # LBP uniform gom các mẫu texture phổ biến thành histogram nhỏ, ít nhiễu hơn raw pixel.
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10), density=True)

    # HSV giữ thông tin độ sáng/màu; ổ gà thường có kênh V/S khác vùng đường bình thường.
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    color_features = []
    for channel in cv2.split(hsv):
        hist = cv2.calcHist([channel], [0], None, [16], [0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-8)
        color_features.extend(hist)

    # Ghép feature theo thứ tự cố định. Khi predict, model phải nhận đúng cùng
    # thứ tự feature như lúc train, nên toàn pipeline dùng duy nhất hàm này.
    return np.concatenate([hog_features, lbp_hist, np.asarray(color_features, dtype=np.float32)])


def patches_to_features(patches: list[np.ndarray], patch_size: tuple[int, int] = (64, 64)) -> np.ndarray:
    """Chuyển danh sách patch thành ma trận feature để train/predict hàng loạt."""
    return np.vstack([extract_features(patch, patch_size) for patch in patches])


def train_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    model_type: Literal["svm", "knn"] = "svm",
    svm_c: float = 1.0,
    knn_k: int = 5,
    random_state: int = 42,
) -> Pipeline:
    """Huấn luyện SVM/KNN trên feature thủ công.

    `StandardScaler` rất quan trọng vì HOG, LBP và HSV histogram có thang đo khác
    nhau. Nếu không scale, SVM RBF dễ bị chi phối bởi nhóm feature có giá trị lớn.
    """
    if len(set(labels.tolist())) < 2:
        raise ValueError("Classifier training needs both positive and negative samples")
    if model_type == "svm":
        # class_weight="balanced" giảm lệch lớp vì số negative thường nhiều hơn positive.
        # Kernel RBF được chọn vì quan hệ giữa HOG/LBP/HSV và nhãn không tuyến tính rõ.
        classifier = SVC(C=svm_c, kernel="rbf", probability=True, class_weight="balanced", random_state=random_state)
    elif model_type == "knn":
        classifier = KNeighborsClassifier(n_neighbors=knn_k)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
    return Pipeline([("scaler", StandardScaler()), ("classifier", classifier)]).fit(features, labels)


def predict(model: Pipeline, patch_or_features: np.ndarray, patch_size: tuple[int, int] = (64, 64)) -> int:
    """Dự đoán một patch hoặc một vector feature đã trích sẵn."""
    if patch_or_features.ndim == 1:
        features = patch_or_features.reshape(1, -1)
    else:
        features = extract_features(patch_or_features, patch_size).reshape(1, -1)
    return int(model.predict(features)[0])


def evaluate_classifier(model: Pipeline, x_val: np.ndarray, y_val: np.ndarray) -> dict[str, float]:
    """Đánh giá classifier ở mức patch.

    Lưu ý: metric này khác detection metric. Classifier có thể tốt trên patch,
    nhưng detector vẫn thấp nếu candidate generation không tạo box gần ground truth.
    """
    y_pred = model.predict(x_val)
    return {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "precision": float(precision_score(y_val, y_pred, zero_division=0)),
        "recall": float(recall_score(y_val, y_pred, zero_division=0)),
        "f1": float(f1_score(y_val, y_pred, zero_division=0)),
    }


def train_validate_classifier(
    patches: list[np.ndarray],
    labels: list[int],
    model_type: Literal["svm", "knn"] = "svm",
    patch_size: tuple[int, int] = (64, 64),
    svm_c: float = 1.0,
    knn_k: int = 5,
    random_state: int = 42,
    test_size: float = 0.2,
) -> tuple[Pipeline, dict[str, float]]:
    """Train classifier và tách validation nội bộ nếu dữ liệu đủ cả hai lớp."""
    features = patches_to_features(patches, patch_size)
    y = np.asarray(labels, dtype=np.int32)
    class_counts = Counter(y.tolist())
    if min(class_counts.values()) < 2:
        # Fallback chỉ dùng cho smoke test rất nhỏ; dataset thật luôn nên có cả hai lớp.
        x_train, x_val, y_train, y_val = features, features, y, y
        fallback = True
    else:
        x_train, x_val, y_train, y_val = train_test_split(
            features,
            y,
            test_size=test_size,
            stratify=y,
            random_state=random_state,
        )
        fallback = False
    model = train_classifier(x_train, y_train, model_type, svm_c, knn_k, random_state)
    metrics = evaluate_classifier(model, x_val, y_val)
    metrics["validation_on_training_data"] = float(fallback)
    return model, metrics


def save_model(model: Pipeline, path: str | Path) -> None:
    """Lưu pipeline scaler + classifier bằng joblib."""
    output = Path(path)
    ensure_dir(output.parent)
    joblib.dump(model, output)


def load_model(path: str | Path) -> Pipeline:
    """Nạp lại model đã train để predict/evaluate."""
    return joblib.load(path)
