"""
SIGNBRIDGE — Word-Level Static Landmark Classifier Trainer & Evaluator
Inspects ISL_CSLRT_Corpus/Frames_Word_Level/ (independent still images, NOT temporal videos).
Trains a PyTorch MLP on wrist-centered, palm-scale-normalized 126D MediaPipe hand landmarks
for classes with sufficient valid hand detections (>= 10 samples), evaluates on an unseen
stratified test split, and saves complete weights + architecture + label map + manifest.
"""

import json
import os
import sys
from collections import Counter
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import BASE_DIR, DEVICE, MODELS_DIR, RANDOM_SEED, normalize_sequence_features

WORD_FRAMES_DIR = os.path.join(BASE_DIR, "ISL_CSLRT_Corpus", "Frames_Word_Level")
WORD_CATALOG_MAPPING_PATH = os.path.join(MODELS_DIR, "word_label_mapping.json")
STATIC_WORD_MODEL_PATH = os.path.join(MODELS_DIR, "word_static_landmark_model.pth")
STATIC_WORD_LABEL_MAP_PATH = os.path.join(MODELS_DIR, "word_static_label_mapping.json")
WORD_MODEL_MANIFEST_PATH = os.path.join(MODELS_DIR, "word_model_manifest.json")
WORD_REFERENCE_PROTOTYPES_PATH = os.path.join(MODELS_DIR, "word_reference_prototypes.json")

MIN_SAMPLES_PER_CLASS = 10
CONFIDENCE_THRESHOLD = 0.45
PROB_MARGIN_THRESHOLD = 0.08
MODEL_VERSION = "1.0.0-static-126d"


class StaticWordLandmarkMLP(nn.Module):
    """Compact PyTorch MLP for static 126D normalized MediaPipe hand landmarks."""

    def __init__(self, input_dim=126, hidden_dims=(192, 96), num_classes=19, dropout=0.25):
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.LayerNorm(h1),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(h2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def extract_static_word_landmarks(frames_dir=WORD_FRAMES_DIR, min_samples=MIN_SAMPLES_PER_CLASS):
    if not os.path.isdir(frames_dir):
        raise FileNotFoundError(f"Word frames directory not found: {frames_dir}")

    with open(WORD_CATALOG_MAPPING_PATH, "r", encoding="utf-8") as f:
        catalog_map = json.load(f)
    catalog_classes = sorted(catalog_map.keys())

    mp_hands = mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.3,
    )

    raw_samples = []
    skipped_unreadable = 0
    skipped_no_hands = 0
    skipped_mislabeled = 0

    for cls_name in catalog_classes:
        cls_dir = os.path.join(frames_dir, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        files = sorted(
            f for f in os.listdir(cls_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.startswith(".")
        )
        for fname in files:
            # Skip known cross-label file noise inside HELP/ (NOT (1..6).jpg)
            if cls_name == "HELP" and fname.upper().startswith("NOT"):
                skipped_mislabeled += 1
                continue
            fpath = os.path.join(cls_dir, fname)
            img = cv2.imread(fpath)
            if img is None:
                skipped_unreadable += 1
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = mp_hands.process(rgb)
            if not res.multi_hand_landmarks:
                skipped_no_hands += 1
                continue

            lh = np.zeros(63, dtype=np.float32)
            rh = np.zeros(63, dtype=np.float32)
            for hl, hd in zip(res.multi_hand_landmarks, res.multi_handedness or []):
                coords = np.array([v for lm in hl.landmark for v in (lm.x, lm.y, lm.z)], dtype=np.float32)
                lbl = hd.classification[0].label if hd.classification else "Right"
                if lbl == "Left":
                    lh = coords
                else:
                    rh = coords
            raw_126 = np.concatenate([lh, rh])
            norm_126 = normalize_sequence_features(raw_126[np.newaxis, :])[0]
            if np.isfinite(norm_126).all() and float(np.max(np.abs(norm_126))) > 0.001:
                raw_samples.append((norm_126, cls_name, fname))
            else:
                skipped_no_hands += 1

    mp_hands.close()

    counts = Counter(s[1] for s in raw_samples)
    eligible_classes = sorted([c for c, n in counts.items() if n >= min_samples])
    excluded_classes = sorted([c for c in catalog_classes if c not in eligible_classes])

    label_to_idx = {c: i for i, c in enumerate(eligible_classes)}
    idx_to_label = {str(i): c for i, c in enumerate(eligible_classes)}

    X = np.array([s[0] for s in raw_samples if s[1] in label_to_idx], dtype=np.float32)
    y = np.array([label_to_idx[s[1]] for s in raw_samples if s[1] in label_to_idx], dtype=np.int64)

    summary = {
        "total_catalog_classes": len(catalog_classes),
        "eligible_classes_count": len(eligible_classes),
        "excluded_low_sample_classes_count": len(excluded_classes),
        "total_valid_samples_all_classes": len(raw_samples),
        "eligible_samples": int(len(X)),
        "skipped_no_hands": skipped_no_hands,
        "skipped_unreadable": skipped_unreadable,
        "skipped_mislabeled": skipped_mislabeled,
        "class_sample_counts": {c: int(counts[c]) for c in eligible_classes},
        "all_class_sample_counts": {c: int(counts[c]) for c in catalog_classes},
    }

    # Save verified normalized reference vectors for all catalog classes for ungraded visual pose guidance
    ref_map = {}
    for norm_vec, cls_name, _ in raw_samples:
        ref_map.setdefault(cls_name, []).append(norm_vec)
    prototypes_payload = {
        "schema_version": "1.0",
        "normalization": "Wrist-centered & palm-scale normalized 126D landmarks (ISL_CSLRT_Corpus/Frames_Word_Level)",
        "classes": {
            cls_name: {
                "sample_count": len(vecs),
                "vectors": [np.round(v, 5).tolist() for v in vecs[:12]],
            }
            for cls_name, vecs in sorted(ref_map.items())
        },
    }
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(WORD_REFERENCE_PROTOTYPES_PATH, "w", encoding="utf-8") as f:
        json.dump(prototypes_payload, f)

    return X, y, label_to_idx, idx_to_label, eligible_classes, excluded_classes, summary


def train_and_evaluate():
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    os.makedirs(MODELS_DIR, exist_ok=True)

    X, y, label_to_idx, idx_to_label, eligible_classes, excluded_classes, data_summary = extract_static_word_landmarks()
    num_classes = len(eligible_classes)
    if num_classes < 2 or len(X) < 30:
        raise RuntimeError("Insufficient valid word samples to train static word model.")

    # Stratified 70% train / 15% val / 15% test split (still images; no signer IDs available in filenames)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=RANDOM_SEED)
    tr_idx, tmp_idx = next(sss1.split(X, y))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=RANDOM_SEED)
    val_rel, te_rel = next(sss2.split(X[tmp_idx], y[tmp_idx]))
    val_idx, te_idx = tmp_idx[val_rel], tmp_idx[te_rel]

    X_train, y_train = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[te_idx], y[te_idx]

    # Class weights to prevent dominant classes (YOU=105, I_ME_MINE_MY=94) from suppressing minority classes
    cls_counts = Counter(y_train.tolist())
    weights = torch.tensor(
        [len(y_train) / (num_classes * max(1, cls_counts[i])) for i in range(num_classes)],
        dtype=torch.float32,
    ).to(DEVICE)

    # Light Gaussian landmark jitter during training split ONLY
    ds_train = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    dl_train = DataLoader(ds_train, batch_size=32, shuffle=True)

    arch_cfg = {"input_dim": 126, "hidden_dims": [192, 96], "num_classes": num_classes, "dropout": 0.25}
    model = StaticWordLandmarkMLP(
        input_dim=arch_cfg["input_dim"],
        hidden_dims=tuple(arch_cfg["hidden_dims"]),
        num_classes=num_classes,
        dropout=arch_cfg["dropout"],
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=120)

    best_val_score = -1.0
    best_state = None
    best_val_acc = 0.0
    best_val_f1 = 0.0

    for epoch in range(1, 121):
        model.train()
        for xb, yb in dl_train:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            # Subtle landmark jitter on non-zero hand coordinates (training only)
            mask = (xb.abs() > 1e-6).float()
            xb_aug = xb + torch.randn_like(xb) * 0.012 * mask
            optimizer.zero_grad()
            logits = model(xb_aug)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            v_logits = model(torch.tensor(X_val, dtype=torch.float32).to(DEVICE))
            v_preds = torch.argmax(v_logits, dim=1).cpu().numpy()
        v_acc = float(accuracy_score(y_val, v_preds))
        v_f1 = float(f1_score(y_val, v_preds, average="macro", zero_division=0))
        combined_score = 0.5 * v_acc + 0.5 * v_f1
        if combined_score >= best_val_score:
            best_val_score = combined_score
            best_val_acc = v_acc
            best_val_f1 = v_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        tr_logits = model(torch.tensor(X_train, dtype=torch.float32).to(DEVICE))
        tr_preds = torch.argmax(tr_logits, dim=1).cpu().numpy()
        te_logits = model(torch.tensor(X_test, dtype=torch.float32).to(DEVICE))
        te_probs = torch.softmax(te_logits, dim=1).cpu().numpy()
        te_preds = np.argmax(te_probs, axis=1)

    train_acc = float(accuracy_score(y_train, tr_preds))
    test_acc = float(accuracy_score(y_test, te_preds))
    test_macro_f1 = float(f1_score(y_test, te_preds, average="macro", zero_division=0))
    top3_indices = np.argsort(te_probs, axis=1)[:, -min(3, num_classes):]
    test_top3_acc = float(np.mean([y_test[i] in top3_indices[i] for i in range(len(y_test))]))

    report_dict = classification_report(
        y_test,
        te_preds,
        labels=list(range(num_classes)),
        target_names=eligible_classes,
        output_dict=True,
        zero_division=0,
    )

    per_class_metrics = {
        cls_name: {
            "precision": round(float(report_dict[cls_name]["precision"]), 4),
            "recall": round(float(report_dict[cls_name]["recall"]), 4),
            "f1_score": round(float(report_dict[cls_name]["f1-score"]), 4),
            "test_support": int(report_dict[cls_name]["support"]),
            "total_samples": data_summary["class_sample_counts"][cls_name],
        }
        for cls_name in eligible_classes
    }

    preproc_cfg = {
        "feature_dim": 126,
        "hand_ordering": "Left (0:63), Right (63:126)",
        "normalization": "Wrist-centered (subtract landmark 0) & palm-scale normalized (wrist-to-MCP9)",
        "temporal_pooling": "Static frame-wise landmark pooling across captured sequence (median logits over valid frames)",
        "dataset_type": "independent_still_images",
    }

    metrics = {
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "train_accuracy": round(train_acc, 4),
        "val_accuracy": round(best_val_acc, 4),
        "val_macro_f1": round(best_val_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_top3_accuracy": round(test_top3_acc, 4),
        "test_macro_f1": round(test_macro_f1, 4),
        "split_strategy": "Stratified 70/15/15 split on independent still images (no signer IDs present in dataset)",
        "per_class_metrics": per_class_metrics,
    }

    # Save complete checkpoint (weights + architecture + label map + preprocessing + metrics)
    checkpoint_bundle = {
        "model_state_dict": best_state,
        "architecture_config": arch_cfg,
        "idx_to_label": idx_to_label,
        "label_to_idx": label_to_idx,
        "preprocessing_config": preproc_cfg,
        "validation_metrics": metrics,
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    torch.save(checkpoint_bundle, STATIC_WORD_MODEL_PATH)

    with open(STATIC_WORD_LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(idx_to_label, f, indent=2)

    grading_enabled = test_acc >= 0.50 and num_classes >= 2
    manifest = {
        "model_name": "StaticWordLandmarkMLP",
        "model_version": MODEL_VERSION,
        "model_path": "models/word_static_landmark_model.pth",
        "label_mapping_path": "models/word_static_label_mapping.json",
        "catalog_mapping_path": "models/word_label_mapping.json",
        "input_dim": 126,
        "sequence_length": 30,
        "preprocessing_method": preproc_cfg["normalization"],
        "architecture_config": arch_cfg,
        "supported_vocabulary": eligible_classes,
        "unsupported_vocabulary": excluded_classes,
        "supported_count": len(eligible_classes),
        "total_catalog_count": data_summary["total_catalog_classes"],
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "prob_margin_threshold": PROB_MARGIN_THRESHOLD,
        "grading_enabled": grading_enabled,
        "is_temporal_model": False,
        "dataset_summary": data_summary,
        "validation_metrics": metrics,
        "limitations": [
            f"Trained on static still frames from ISL_CSLRT_Corpus/Frames_Word_Level for {len(eligible_classes)}/{data_summary['total_catalog_classes']} classes that have >= {MIN_SAMPLES_PER_CLASS} valid MediaPipe hand samples.",
            f"The remaining {len(excluded_classes)} vocabulary words have < {MIN_SAMPLES_PER_CLASS} valid samples (and no temporal word videos exist), so automated webcam grading is disabled for those signs.",
            "Static landmark classification cannot verify dynamic motion trajectories or facial/non-manual ISL expressions.",
            "Dataset filenames lack explicit signer IDs; split is stratified across available still images rather than signer-disjoint.",
        ],
    }
    with open(WORD_MODEL_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(json.dumps({
        "supported_classes": len(eligible_classes),
        "train_acc": metrics["train_accuracy"],
        "val_acc": metrics["val_accuracy"],
        "test_acc": metrics["test_accuracy"],
        "test_top3_acc": metrics["test_top3_accuracy"],
        "test_macro_f1": metrics["test_macro_f1"],
        "grading_enabled": grading_enabled,
    }, indent=2))
    return manifest


if __name__ == "__main__":
    train_and_evaluate()
