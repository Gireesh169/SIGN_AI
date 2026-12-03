"""
SIGNBRIDGE — Word-Level ISL Recognition Service (Separate from Sentence Engine)
Loads a validated word-level checkpoint and manifest (static 126D hand-landmark MLP
trained on ISL_CSLRT_Corpus/Frames_Word_Level/), validates architecture & label map,
and provides honest Lesson Practice grading and Explore My Signs top-3 suggestions.
"""

import json
import logging
import os
import sys
import time
from collections import Counter
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DEVICE, MODELS_DIR, normalize_sequence_features
from train_word_static_model import (
    CONFIDENCE_THRESHOLD,
    PROB_MARGIN_THRESHOLD,
    STATIC_WORD_MODEL_PATH,
    WORD_MODEL_MANIFEST_PATH,
    WORD_REFERENCE_PROTOTYPES_PATH,
    StaticWordLandmarkMLP,
)

logger = logging.getLogger("sign_ai.word_level_inference")


class WordLevelInferenceService:
    """
    Isolated word-level recognition service with strict checkpoint, schema,
    threshold, and vocabulary validation. Never substitutes the sentence model.
    """

    def __init__(
        self,
        model_path: str = STATIC_WORD_MODEL_PATH,
        manifest_path: str = WORD_MODEL_MANIFEST_PATH,
    ):
        self.device = DEVICE
        self.model_path = model_path
        self.manifest_path = manifest_path
        self.model: Optional[StaticWordLandmarkMLP] = None
        self.idx_to_label: Dict[int, str] = {}
        self.supported_vocabulary: List[str] = []
        self.supported_set: set = set()
        self.manifest: Dict = {}
        self.model_available: bool = False
        self.grading_enabled: bool = False
        self.load_error: Optional[str] = None
        self.input_dim: int = 126
        self.sequence_length: int = 30
        self.confidence_threshold: float = CONFIDENCE_THRESHOLD
        self.prob_margin_threshold: float = PROB_MARGIN_THRESHOLD
        self.temporal_agreement_threshold: float = 0.40
        self.model_version: str = "unavailable"
        self.reference_prototypes: Dict[str, Dict] = {}
        self.load()

    def load(self):
        self.model = None
        self.model_available = False
        self.grading_enabled = False
        self.load_error = None

        if not os.path.isfile(self.manifest_path):
            self.load_error = f"Word model manifest not found: {self.manifest_path}"
            logger.warning(self.load_error)
            return

        if not os.path.isfile(self.model_path):
            self.load_error = f"Word model checkpoint not found: {self.model_path}"
            logger.warning(self.load_error)
            return

        try:
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            ckpt = torch.load(self.model_path, map_location=self.device)

            if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
                raise ValueError("Checkpoint missing complete classifier state ('model_state_dict').")
            if "architecture_config" not in ckpt or "idx_to_label" not in ckpt:
                raise ValueError("Checkpoint missing architecture_config or idx_to_label.")

            arch = ckpt["architecture_config"]
            raw_map = ckpt["idx_to_label"]
            idx_to_label = {int(k): str(v) for k, v in raw_map.items()}

            input_dim = int(arch.get("input_dim", 126))
            hidden_dims = tuple(int(x) for x in arch.get("hidden_dims", [192, 96]))
            num_classes = int(arch.get("num_classes", 0))
            dropout = float(arch.get("dropout", 0.25))

            if input_dim != 126:
                raise ValueError(f"Unsupported word model input_dim={input_dim}; expected 126.")
            if num_classes < 2 or num_classes != len(idx_to_label):
                raise ValueError(
                    f"Model num_classes ({num_classes}) does not match label mapping length ({len(idx_to_label)})."
                )

            model = StaticWordLandmarkMLP(
                input_dim=input_dim,
                hidden_dims=hidden_dims,
                num_classes=num_classes,
                dropout=dropout,
            ).to(self.device)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            model.eval()

            self.model = model
            self.idx_to_label = idx_to_label
            self.supported_vocabulary = sorted(idx_to_label.values())
            self.supported_set = set(self.supported_vocabulary)
            self.manifest = manifest
            self.input_dim = input_dim
            self.sequence_length = int(manifest.get("sequence_length", 30))
            self.confidence_threshold = float(manifest.get("confidence_threshold", CONFIDENCE_THRESHOLD))
            self.prob_margin_threshold = float(manifest.get("prob_margin_threshold", PROB_MARGIN_THRESHOLD))
            self.grading_enabled = bool(manifest.get("grading_enabled", False))
            self.model_version = str(ckpt.get("model_version") or manifest.get("model_version") or "1.0")
            self.model_available = True
            self._load_reference_prototypes()
            logger.info(
                "WordLevelInferenceService ready (%s, %d validated static classes, grading_enabled=%s)",
                self.model_version,
                len(self.supported_vocabulary),
                self.grading_enabled,
            )
        except Exception as exc:
            self.model = None
            self.model_available = False
            self.grading_enabled = False
            self.load_error = f"Failed to load word-level model: {exc}"
            logger.error(self.load_error)

    def _load_reference_prototypes(self):
        self.reference_prototypes = {}
        if not os.path.isfile(WORD_REFERENCE_PROTOTYPES_PATH):
            return
        try:
            with open(WORD_REFERENCE_PROTOTYPES_PATH, "r", encoding="utf-8") as f:
                payload = json.load(f)
            for cls_name, info in payload.get("classes", {}).items():
                vecs = np.array(info.get("vectors", []), dtype=np.float32)
                if vecs.ndim == 2 and vecs.shape[1] == 126 and len(vecs) > 0:
                    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
                    self.reference_prototypes[cls_name] = {
                        "sample_count": int(info.get("sample_count", len(vecs))),
                        "vectors": vecs / norms,
                    }
        except Exception as exc:
            logger.warning("Failed to load word reference prototypes: %s", exc)

    def _compute_pose_similarity(self, arr: np.ndarray, target_label: str) -> Optional[Dict]:
        ref_info = self.reference_prototypes.get(target_label)
        if not ref_info:
            return None
        frame_norms = np.max(np.abs(arr), axis=1)
        active = arr[frame_norms > 0.001]
        if len(active) == 0:
            return None
        norm_frames = normalize_sequence_features(active)  # (N_active, 126)
        mean_vec = np.mean(norm_frames, axis=0)
        q_direct = mean_vec / (np.linalg.norm(mean_vec) + 1e-8)
        # Also evaluate Left/Right hand slot swap for mirrored front-camera orientations
        q_swap = np.concatenate([mean_vec[63:], mean_vec[:63]])
        q_swap = q_swap / (np.linalg.norm(q_swap) + 1e-8)

        ref_vecs = ref_info["vectors"]
        sim_direct = float(np.max(ref_vecs @ q_direct))
        sim_swap = float(np.max(ref_vecs @ q_swap))
        best_sim = max(0.0, min(1.0, max(sim_direct, sim_swap)))
        return {
            "pose_similarity": round(best_sim * 100.0, 1),
            "reference_sample_count": ref_info["sample_count"],
        }

    def get_status(self) -> Dict:
        return {
            "model_available": self.model_available,
            "grading_enabled": self.grading_enabled,
            "model_version": self.model_version,
            "model_name": self.manifest.get("model_name", "StaticWordLandmarkMLP"),
            "input_dim": self.input_dim,
            "sequence_length": self.sequence_length,
            "is_temporal_model": bool(self.manifest.get("is_temporal_model", False)),
            "supported_vocabulary": self.supported_vocabulary,
            "supported_count": len(self.supported_vocabulary),
            "total_catalog_count": int(self.manifest.get("total_catalog_count", 114)),
            "confidence_threshold": self.confidence_threshold,
            "prob_margin_threshold": self.prob_margin_threshold,
            "validation_metrics": self.manifest.get("validation_metrics", {}),
            "limitations": self.manifest.get("limitations", []),
            "load_error": self.load_error,
        }

    def is_word_supported(self, canonical_label: str) -> bool:
        return bool(self.model_available and self.grading_enabled and canonical_label in self.supported_set)

    @staticmethod
    def validate_sequence_array(sequence) -> np.ndarray:
        if sequence is None or not isinstance(sequence, (list, np.ndarray)):
            raise ValueError("Sequence must be a 2D array of shape (30, 126).")
        arr = np.array(sequence, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 126 or arr.shape[0] < 1 or arr.shape[0] > 60:
            raise ValueError(f"Expected sequence shape (30, 126), got {arr.shape}.")
        if not np.isfinite(arr).all():
            raise ValueError("Sequence contains non-finite landmark coordinates.")
        if float(np.max(np.abs(arr))) <= 0.001:
            raise ValueError("Sequence contains no visible hand landmarks.")
        return arr

    def _run_model_on_sequence(self, arr: np.ndarray) -> Dict:
        t0 = time.perf_counter()
        # Select frames with visible hands (skip zeroed frames)
        frame_norms = np.max(np.abs(arr), axis=1)
        active = arr[frame_norms > 0.001]
        if len(active) == 0:
            raise ValueError("No frames with visible hand landmarks.")

        norm_frames = normalize_sequence_features(active)  # (N_active, 126)
        tensor_in = torch.tensor(norm_frames, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor_in)
            probs = torch.softmax(logits, dim=1).cpu().numpy()  # (N_active, C)

        mean_probs = np.mean(probs, axis=0)
        frame_top1 = np.argmax(probs, axis=1)
        vote_counts = Counter(frame_top1.tolist())
        top_voted_idx, top_votes = vote_counts.most_common(1)[0]
        temporal_agreement = float(top_votes / max(1, len(active)))

        k = min(3, len(self.idx_to_label))
        top_indices = np.argsort(mean_probs)[::-1][:k]
        top_predictions = [
            {
                "word": self.idx_to_label[int(idx)],
                "confidence": round(float(mean_probs[int(idx)]) * 100.0, 2),
            }
            for idx in top_indices
        ]

        top1_word = top_predictions[0]["word"]
        top1_conf = float(mean_probs[int(top_indices[0])])
        top2_conf = float(mean_probs[int(top_indices[1])]) if len(top_indices) > 1 else 0.0
        prob_margin = top1_conf - top2_conf

        is_uncertain = (
            top1_conf < self.confidence_threshold
            or prob_margin < self.prob_margin_threshold
            or temporal_agreement < self.temporal_agreement_threshold
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "predicted_word": None if is_uncertain else top1_word,
            "raw_top1_word": top1_word,
            "confidence": round(top1_conf * 100.0, 2),
            "prob_margin": round(prob_margin * 100.0, 2),
            "temporal_agreement": round(temporal_agreement * 100.0, 2),
            "uncertain": is_uncertain,
            "top_predictions": top_predictions,
            "active_frames": int(len(active)),
            "inference_time_ms": round(elapsed_ms, 2),
        }

    def predict_lesson_attempt(self, sequence, target_label: Optional[str] = None) -> Dict:
        """
        Evaluates a captured landmark sequence for a target ISL lesson.
        Returns honest outcome ('correct', 'different_sign', 'uncertain', or 'grading_unavailable').
        """
        arr = self.validate_sequence_array(sequence)

        if not self.model_available:
            return {
                "status": "unavailable",
                "model_available": False,
                "grading_available": False,
                "outcome": "grading_unavailable",
                "target_label": target_label,
                "predicted_word": None,
                "confidence": 0.0,
                "uncertain": True,
                "top_predictions": [],
                "message": "Word-level grading requires a trained and validated word-level checkpoint.",
                "limitations": self.manifest.get("limitations", []),
            }

        target_clean = str(target_label or "").strip()
        if target_clean and not self.is_word_supported(target_clean):
            raw_res = self._run_model_on_sequence(arr) if self.model_available else {"top_predictions": [], "inference_time_ms": 0.0}
            pose_info = self._compute_pose_similarity(arr, target_clean)
            if pose_info is not None:
                sim_pct = pose_info["pose_similarity"]
                ref_cnt = pose_info["reference_sample_count"]
                msg = (
                    f"Live Hand Tracking Active — Pose alignment with '{target_clean}' corpus reference: "
                    f"{sim_pct:.1f}% (Visual Pose Preview only; pass/fail mastery grading stays disabled because "
                    f"the dataset has {ref_cnt} valid samples, below the >=10 verified minimum)."
                )
                guidance = [
                    f"Your hand landmarks are tracked live (Reference similarity: {sim_pct:.1f}%).",
                    "Compare your finger posture with the Corpus Reference photos on the left.",
                    "Formal pass/fail mastery grading remains disabled for low-sample words (<10 images).",
                ]
            else:
                msg = (
                    f"Automated webcam grading is disabled for '{target_clean}' because the local dataset "
                    "lacks sufficient validated training samples (>=10 static samples or sequential videos) for this sign."
                )
                guidance = [
                    "Follow the Corpus Reference photos and lesson notes cleanly without pass/fail grading."
                ]
            return {
                "status": "success",
                "model_available": True,
                "grading_available": False,
                "pose_preview_available": pose_info is not None,
                "pose_similarity": pose_info["pose_similarity"] if pose_info else None,
                "reference_sample_count": pose_info["reference_sample_count"] if pose_info else 0,
                "outcome": "grading_unavailable",
                "target_label": target_clean,
                "predicted_word": None,
                "confidence": pose_info["pose_similarity"] if pose_info else 0.0,
                "uncertain": True,
                "top_predictions": raw_res.get("top_predictions", []),
                "message": msg,
                "guidance": guidance,
                "limitations": self.manifest.get("limitations", []),
            }

        raw_res = self._run_model_on_sequence(arr)
        is_uncertain = raw_res["uncertain"]
        pred_word = raw_res["predicted_word"]

        if not target_clean:
            return self._build_explore_payload(raw_res)

        if is_uncertain or not pred_word:
            outcome = "uncertain"
            message = "Unable to recognize the sign confidently. Please try again."
            guidance = [
                "Keep both hands clearly visible inside the camera frame.",
                "Avoid covering your fingers or overlapping hands awkwardly.",
                "Improve room lighting and face the camera squarely.",
                "Repeat the sign steadily through the full 30-frame capture.",
            ]
        elif pred_word == target_clean:
            outcome = "correct"
            message = "Great! The model recognized the expected sign."
            guidance = [
                "Note: this model evaluates static 126D hand-pose similarity, not dynamic motion fluency or facial expressions."
            ]
        else:
            outcome = "different_sign"
            message = (
                f"The model recognized {pred_word}. The lesson target is {target_clean}. "
                "Please watch the demonstration and try again."
            )
            guidance = [
                "Watch the demonstration video or read the lesson notes again before retrying.",
            ]

        return {
            "status": "success",
            "model_available": True,
            "grading_available": True,
            "outcome": outcome,
            "target_label": target_clean,
            "predicted_word": pred_word,
            "raw_top1_word": raw_res["raw_top1_word"],
            "confidence": raw_res["confidence"],
            "prob_margin": raw_res["prob_margin"],
            "temporal_agreement": raw_res["temporal_agreement"],
            "uncertain": is_uncertain,
            "top_predictions": raw_res["top_predictions"],
            "message": message,
            "guidance": guidance,
            "model_version": self.model_version,
            "inference_time_ms": raw_res["inference_time_ms"],
            "limitations": self.manifest.get("limitations", []),
        }

    def explore_sequence(self, sequence) -> Dict:
        """Runs Explore My Signs top-3 supported word prediction."""
        arr = self.validate_sequence_array(sequence)
        if not self.model_available:
            return {
                "status": "unavailable",
                "model_available": False,
                "uncertain": True,
                "top_predictions": [],
                "message": "Word discovery recognition is not available until the word-level model is trained and configured.",
                "limitations": self.manifest.get("limitations", []),
            }
        raw_res = self._run_model_on_sequence(arr)
        return self._build_explore_payload(raw_res)

    def _build_explore_payload(self, raw_res: Dict) -> Dict:
        is_uncertain = raw_res["uncertain"]
        msg = (
            "Unable to recognize the sign confidently. Please try again with steady, well-lit hands."
            if is_uncertain
            else f"Top supported candidate: {raw_res['predicted_word']} ({raw_res['confidence']}%)"
        )
        return {
            "status": "success",
            "model_available": True,
            "grading_available": self.grading_enabled,
            "outcome": "uncertain" if is_uncertain else "explored",
            "predicted_word": raw_res["predicted_word"],
            "confidence": raw_res["confidence"],
            "prob_margin": raw_res["prob_margin"],
            "temporal_agreement": raw_res["temporal_agreement"],
            "uncertain": is_uncertain,
            "top_predictions": raw_res["top_predictions"],
            "message": msg,
            "model_version": self.model_version,
            "supported_count": len(self.supported_vocabulary),
            "inference_time_ms": raw_res["inference_time_ms"],
            "limitations": self.manifest.get("limitations", []),
        }
