"""Optional MiniLM and ResNet50 claim branches with validation-only fusion.

Text and image classifiers are deliberately trained from this dataset's train
partition. The validation partition fits only the small late-fusion layer; test
labels are read only for final evaluation. Missing modalities have explicit
availability flags and are never converted to a low-risk score.
"""

from __future__ import annotations

import json
import hashlib
import os
import pickle
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline


# Avoid adding a noisy modality to risk scores based on a marginal signal in a
# small synthetic training split. This is a training-only eligibility check;
# the held-out test partition is never used for model selection.
MIN_MODALITY_OOF_AUC = 0.60


def _binary_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    pred = (scores >= threshold).astype(int)
    auc = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None
    return {
        "claims": int(len(labels)),
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "auc": auc,
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
    }


def _threshold_from_oof(labels: np.ndarray, scores: np.ndarray) -> float:
    """Choose an operating threshold from training-only out-of-fold scores."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    if not len(thresholds):
        return 0.5
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                   out=np.zeros_like(denominator), where=denominator > 0)
    return float(thresholds[int(np.argmax(f1))])


def _extract_text_features(folder: str, claims: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, str] | None:
    path = os.path.join(folder, "reports.csv")
    if not os.path.exists(path):
        return None
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("reports.csv was uploaded, but sentence-transformers is missing. Install backend/requirements.txt.") from exc
    reports = pd.read_csv(path, dtype={"claim_id": str})
    joined = claims[["claim_id"]].copy()
    joined["claim_id"] = joined.claim_id.astype(str)
    reports["claim_id"] = reports.claim_id.astype(str)
    joined = joined.merge(reports[["claim_id", "report_text"]], on="claim_id", how="left", validate="one_to_one")
    available = joined.report_text.notna().to_numpy()
    if not available.any():
        return None
    print(f"NLP: encoding {int(available.sum())} linked claim reports with all-MiniLM-L6-v2...")
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    text = joined.loc[available, "report_text"].astype(str).tolist()
    vectors = encoder.encode(text, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
    del encoder

    # Sentence embeddings preserve meaning; explicitly parsed claim facts make
    # exact percentages and currency amounts usable by the small classifier.
    # Parsing is performed on the uploaded text only, never from the label.
    report_facts = []
    for report in text:
        amount_match = re.search(r"(?:INR|₹|rupees?)\s*([\d,]+(?:\.\d+)?)", report, flags=re.IGNORECASE)
        damage_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", report, flags=re.IGNORECASE)
        acres_match = re.search(r"(\d+(?:\.\d+)?)\s*acres?", report, flags=re.IGNORECASE)
        amount = float(amount_match.group(1).replace(",", "")) if amount_match else np.nan
        damage = float(damage_match.group(1)) if damage_match else np.nan
        acres = float(acres_match.group(1)) if acres_match else np.nan
        report_facts.append([damage, np.log1p(amount) if np.isfinite(amount) else np.nan,
                             np.log1p(acres) if np.isfinite(acres) else np.nan])
    combined = np.column_stack([np.asarray(vectors, dtype=np.float32), np.asarray(report_facts, dtype=np.float32)])
    return available, combined, "all-MiniLM-L6-v2 embeddings + report-extracted damage, indemnity, and acreage"


def _extract_image_features(folder: str, claims: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, str] | None:
    manifest_path = os.path.join(folder, "image_manifest.csv")
    if not os.path.exists(manifest_path):
        return None
    try:
        import torch
        from PIL import Image
        from torchvision.models import ResNet50_Weights, resnet50
    except ImportError as exc:
        raise RuntimeError("Claim images were uploaded, but torchvision/Pillow is missing. Install backend/requirements.txt.") from exc

    manifest = pd.read_csv(manifest_path, dtype={"claim_id": str})
    manifest["claim_id"] = manifest.claim_id.astype(str)
    claim_ids = claims.claim_id.astype(str)
    lookup = dict(zip(manifest.claim_id, manifest.image_path))
    available = claim_ids.isin(lookup).to_numpy()
    if not available.any():
        return None
    indices = np.flatnonzero(available)
    cache_key = hashlib.sha256(b"resnet50-imagenet-v2-crop-visual-v3")
    for index in indices:
        claim_id = str(claim_ids.iloc[index])
        image_path = os.path.join(folder, lookup[claim_id])
        cache_key.update(claim_id.encode("utf-8"))
        with open(image_path, "rb") as image_file:
            for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
                cache_key.update(chunk)
    cache_dir = os.path.join(os.path.dirname(folder), ".cv_feature_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{cache_key.hexdigest()}.npz")
    if os.path.exists(cache_path):
        cached = np.load(cache_path)
        print(f"CV: reusing cached ResNet50 features for {len(indices)} claim images.")
        return available, np.column_stack([
            cached["resnet"], cached["visual"],
            claims.loc[available, "claimed_damage_pct"].to_numpy(dtype=np.float32),
            np.log1p(claims.loc[available, "claimed_payout_amount"].to_numpy(dtype=np.float32)),
        ]), "ResNet50 ImageNet V2 embeddings + crop color/condition + claim damage/payout context"

    weights = ResNet50_Weights.IMAGENET1K_V2
    transform = weights.transforms()
    network = resnet50(weights=weights)
    extractor = torch.nn.Sequential(*list(network.children())[:-1]).eval()
    vectors: list[np.ndarray] = []
    visual_summaries: list[list[float]] = []
    print(f"CV: extracting ResNet50 ImageNet V2 features for {len(indices)} claim images...")
    with torch.inference_mode():
        for start in range(0, len(indices), 16):
            batch = []
            for index in indices[start:start + 16]:
                image_path = os.path.join(folder, lookup[claim_ids.iloc[index]])
                with Image.open(image_path) as image:
                    rgb = image.convert("RGB")
                    batch.append(transform(rgb))
                    pixels = np.asarray(rgb, dtype=np.float32)[int(rgb.height * 0.38):]
                    red, green, blue = [pixels[:, :, channel] for channel in range(3)]
                    green_fraction = np.mean((green > red * 1.05) & (green > blue * 1.02) & (green > 45))
                    brown_fraction = np.mean((red > green * 1.08) & (green > blue * 1.06) & (red > 55))
                    yellow_fraction = np.mean((red > blue * 1.22) & (green > blue * 1.18) & (red > 65))
                    mean_rgb = pixels.mean(axis=(0, 1)) / 255.0
                    visual_summaries.append([
                        green_fraction, brown_fraction, yellow_fraction,
                        *mean_rgb.tolist(), float(pixels.std() / 255.0),
                    ])
            vectors.extend(extractor(torch.stack(batch)).flatten(1).cpu().numpy())
            completed = min(start + len(batch), len(indices))
            if completed == len(indices) or completed % 160 == 0:
                print(f"CV: extracted features for {completed}/{len(indices)} images.", flush=True)
    del network, extractor
    image_vectors = np.asarray(vectors, dtype=np.float32)
    visual_vectors = np.asarray(visual_summaries, dtype=np.float32)
    np.savez(cache_path, resnet=image_vectors, visual=visual_vectors)

    # CV risk is assessed in context: compare visual crop condition with the
    # claim's reported damage and requested amount. Also retain image-only
    # metrics as an ablation so image contribution is not hidden by metadata.
    context = claims.loc[available, ["claimed_damage_pct", "claimed_payout_amount"]].to_numpy(dtype=np.float32)
    context[:, 1] = np.log1p(context[:, 1])
    contextual_vectors = np.column_stack([image_vectors, visual_vectors, context])
    return available, contextual_vectors, "ResNet50 ImageNet V2 embeddings + crop color/condition + claim damage/payout context"


def run_multimodal_analysis(folder: str, claims: pd.DataFrame, split_labels: np.ndarray,
                            gnn_scores: np.ndarray) -> tuple[np.ndarray, dict[str, Any], pd.DataFrame]:
    """Train optional branches, validation-fit late fusion, and emit per-claim scores."""
    labels = claims.is_fraud.to_numpy(dtype=int)
    splits = np.asarray(split_labels)
    branch_scores: dict[str, np.ndarray] = {}
    branch_available: dict[str, np.ndarray] = {}
    branch_oof_auc: dict[str, float] = {}
    metrics: dict[str, Any] = {
        "scope": "synthetic labels; shared GraphSAGE 60/20/20 split",
        "branches": {},
        "fusion": {"status": "not_run", "reason": "No optional report or image inputs were supplied."},
    }

    branches = [
        ("nlp", _extract_text_features(folder, claims)),
        ("cv", _extract_image_features(folder, claims)),
    ]
    for name, extracted in branches:
        if extracted is None:
            metrics["branches"][name] = {"status": "unavailable", "reason": "No linked input provided."}
            continue
        available, vectors, source = extracted
        train_indices = np.flatnonzero((splits == "train") & available)
        test_indices = np.flatnonzero((splits == "test") & available)
        vector_indices = np.flatnonzero(available)
        train_labels = labels[train_indices]
        class_counts = np.bincount(train_labels, minlength=2)
        if len(train_indices) < 30 or class_counts.min() < 5:
            metrics["branches"][name] = {"status": "unavailable", "reason": "Training partition does not contain both label classes."}
            continue

        train_positions = np.flatnonzero(np.isin(vector_indices, train_indices))
        test_positions = np.flatnonzero(np.isin(vector_indices, test_indices))
        if name == "cv":
            # Keep low-dimensional image descriptors and claim context as the
            # deployed CV-assisted model. High-dimensional ResNet embeddings
            # are separately benchmarked; on procedural artwork they can
            # drown out simpler, more reliable crop-condition evidence.
            resnet_vectors = vectors[:, :2048]
            visual_vectors = vectors[:, 2048:-2]
            context_vectors = vectors[:, -2:]
            model_vectors = np.column_stack([visual_vectors, context_vectors])
        else:
            model_vectors = vectors
        train_vectors = model_vectors[train_positions]
        test_vectors = model_vectors[test_positions]
        fold_count = min(5, int(class_counts.min()))
        folds = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=42)
        def make_classifier():
            return make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=1.0, max_iter=1000, random_state=42),
            )

        oof_model = make_classifier()
        oof_scores = cross_val_predict(
            oof_model, train_vectors, train_labels, cv=folds, method="predict_proba"
        )[:, 1]
        oof_auc = float(roc_auc_score(train_labels, oof_scores))
        branch_oof_auc[name] = oof_auc
        threshold = _threshold_from_oof(train_labels, oof_scores)

        # These outputs are consumed as risk probabilities by the fusion layer.
        # Preserve the training prior instead of reweighting classes, which
        # would systematically inflate scores for rare positive labels.
        model = make_classifier()
        model.fit(train_vectors, train_labels)
        scores = np.full(len(claims), np.nan, dtype=float)
        scores[available] = model.predict_proba(model_vectors)[:, 1]
        branch_scores[name] = scores
        branch_available[name] = available
        branch_metrics = {
            "status": "trained",
            "source": (
                "Crop color/condition descriptors + claim damage/payout context"
                if name == "cv" else source
            ),
            "train_claims": int(len(train_indices)),
            "train_oof_auc": oof_auc,
            "oof_f1_threshold": threshold,
            "fusion_eligible": oof_auc >= MIN_MODALITY_OOF_AUC,
        }
        if len(test_indices):
            branch_metrics["test"] = _binary_metrics(labels[test_indices], scores[test_indices], threshold)
        else:
            branch_metrics["test"] = None

        if name == "cv":
            # Ablations evaluate hand-engineered crop-image descriptors and
            # ResNet embeddings alone on the same untouched test split.
            image_only_train = visual_vectors[train_positions]
            image_only_test = visual_vectors[test_positions]
            image_oof = cross_val_predict(
                make_classifier(), image_only_train, train_labels, cv=folds, method="predict_proba"
            )[:, 1]
            image_threshold = _threshold_from_oof(train_labels, image_oof)
            image_only_model = make_classifier().fit(image_only_train, train_labels)
            image_test_scores = image_only_model.predict_proba(image_only_test)[:, 1]
            branch_metrics["image_only"] = {
                "train_oof_auc": float(roc_auc_score(train_labels, image_oof)),
                "test": _binary_metrics(labels[test_indices], image_test_scores, image_threshold),
            }
            resnet_train = resnet_vectors[train_positions]
            resnet_test = resnet_vectors[test_positions]
            resnet_oof = cross_val_predict(
                make_classifier(), resnet_train, train_labels, cv=folds, method="predict_proba"
            )[:, 1]
            resnet_threshold = _threshold_from_oof(train_labels, resnet_oof)
            resnet_model = make_classifier().fit(resnet_train, train_labels)
            resnet_test_scores = resnet_model.predict_proba(resnet_test)[:, 1]
            branch_metrics["resnet50_only"] = {
                "train_oof_auc": float(roc_auc_score(train_labels, resnet_oof)),
                "test": _binary_metrics(labels[test_indices], resnet_test_scores, resnet_threshold),
            }
            model_dir = os.path.join(folder, "models")
            os.makedirs(model_dir, exist_ok=True)
            with open(os.path.join(model_dir, "cv_image_only_classifier.pkl"), "wb") as handle:
                pickle.dump(image_only_model, handle)
            with open(os.path.join(model_dir, "cv_resnet50_classifier.pkl"), "wb") as handle:
                pickle.dump(resnet_model, handle)
        metrics["branches"][name] = branch_metrics
        model_dir = os.path.join(folder, "models")
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, f"{name}_classifier.pkl"), "wb") as handle:
            pickle.dump(model, handle)
        print(f"{name.upper()}: trained classifier on {len(train_indices)} training claims; image/text coverage {int(available.sum())}.")

    score_rows = pd.DataFrame({"claim_id": claims.claim_id.astype(str)})
    for name in ("nlp", "cv"):
        score_rows[f"{name}_risk_score"] = np.round(branch_scores[name] * 100, 1) if name in branch_scores else np.nan

    # Validation probabilities are predictions from models trained only on the
    # training split. Fit a small fusion layer on validation labels;
    # report the untouched test result separately.
    available_branches = [
        name for name in ("nlp", "cv")
        if name in branch_scores and branch_oof_auc.get(name, 0.0) >= MIN_MODALITY_OOF_AUC
    ]
    if available_branches:
        feature_parts = [np.asarray(gnn_scores, dtype=float).reshape(-1, 1)]
        for name in available_branches:
            feature_parts.extend([
                np.nan_to_num(branch_scores[name], nan=0.0).reshape(-1, 1),
                branch_available[name].astype(float).reshape(-1, 1),
            ])
        fusion_x = np.column_stack(feature_parts)
        val_indices = np.flatnonzero(splits == "validation")
        test_indices = np.flatnonzero(splits == "test")
        validation_class_counts = np.bincount(labels[val_indices], minlength=2)
        if len(np.unique(labels[val_indices])) == 2 and validation_class_counts.min() >= 2:
            validation_folds = StratifiedKFold(
                n_splits=min(5, int(validation_class_counts.min())),
                shuffle=True, random_state=43,
            )
            validation_oof = cross_val_predict(
                make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
                fusion_x[val_indices], labels[val_indices],
                cv=validation_folds, method="predict_proba",
            )[:, 1]
            validation_fusion_auc = float(roc_auc_score(labels[val_indices], validation_oof))
            validation_gnn_auc = float(roc_auc_score(labels[val_indices], gnn_scores[val_indices]))

            # Select fusion using cross-validated validation predictions, not
            # the final test split. Keep the baseline if the gain is marginal.
            scaler = StandardScaler()
            val_x = scaler.fit_transform(fusion_x[val_indices])
            fusion = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
            fusion.fit(val_x, labels[val_indices])
            candidate = fusion.predict_proba(scaler.transform(fusion_x))[:, 1]
            fusion_selected = validation_fusion_auc >= validation_gnn_auc + 0.005
            fused = candidate if fusion_selected else np.asarray(gnn_scores, dtype=float)
            metrics["fusion"] = {
                "status": "trained_on_validation_predictions" if fusion_selected else "not_selected",
                "inputs": ["GraphSAGE", *available_branches],
                "selected": fusion_selected,
                "final_score_source": "multimodal_fusion" if fusion_selected else "GraphSAGE",
                "validation_oof": {
                    "candidate_auc": validation_fusion_auc,
                    "graphsage_auc": validation_gnn_auc,
                    "minimum_required_lift": 0.005,
                },
                "test": _binary_metrics(labels[test_indices], candidate[test_indices]),
            }
            if fusion_selected:
                os.makedirs(os.path.join(folder, "models"), exist_ok=True)
                with open(os.path.join(folder, "models", "multimodal_fusion.pkl"), "wb") as handle:
                    pickle.dump({"scaler": scaler, "classifier": fusion, "inputs": available_branches}, handle)
                print("Fusion: validation out-of-fold AUC improved over GraphSAGE; evaluating on the untouched test split.")
            else:
                metrics["fusion"]["reason"] = (
                    "Validation out-of-fold improvement was under 0.005 AUC; final risk scores use GraphSAGE."
                )
                print("Fusion: validation out-of-fold check kept GraphSAGE scores as the final output.")
        else:
            fused = np.asarray(gnn_scores, dtype=float)
            metrics["fusion"] = {
                "status": "not_run",
                "reason": "Validation partition is too small or lacks both classes; using GraphSAGE scores.",
            }
    else:
        fused = np.asarray(gnn_scores, dtype=float)
        if branch_scores:
            metrics["fusion"] = {
                "status": "not_run",
                "reason": (
                    "No modality branch passed the training-only cross-validation signal gate "
                    f"(AUC >= {MIN_MODALITY_OOF_AUC:.2f}); final scores use GraphSAGE."
                ),
            }

    score_rows["multimodal_risk_score"] = np.round(fused * 100, 1)
    with open(os.path.join(folder, "multimodal_metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return fused, metrics, score_rows
