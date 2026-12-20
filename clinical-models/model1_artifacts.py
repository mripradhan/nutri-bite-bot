"""
Portable Model 1 artifacts: one format written by train_model1.py and read by
train_model2.py and app.py, so training and deployment cannot drift apart.

Layout (artifacts/models/):
    manifest.json                       provenance, config, metrics
    preprocessing.json                  feature order, imputer medians, scaler params,
                                        per-target isotonic (monotonic) maps and
                                        training class priors (for calibration)
    tabnet/<target>/model_params.json   TabNet architecture
    tabnet/<target>/network.pt          TabNet weights
    xgboost/<target>/model.json         XGBoost booster (only when manifest "backend" is "xgboost"), or
    xgboost/<target>/model_ge1.json,    the ordinal formulation: P(y>=1) and P(y>=2) boosters, with the
                     model_ge2.json     calibration logit shifts in preprocessing.json "ordinal_shift"

manifest.json may carry "backend": "tabnet" (the default when absent) or "xgboost" (revision 4,
model-agnostic risk estimator). load_predictor() returns the matching predictor; both expose the
same predict / predict_proba_matrix interface, so the portion engine does not depend on the backend.

No joblib/sklearn objects are stored, so loading does not depend on the
sklearn version. Every file is required: a missing artifact is an error.
"""
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

TARGETS = ["sodium_sensitivity", "potassium_sensitivity", "protein_restriction", "carb_sensitivity"]
LABELS = ["low", "moderate", "high"]
ARTIFACT_SCHEMA_VERSION = 3


def _tabnet_dir(model_dir: Path, target: str) -> Path:
    return Path(model_dir) / "tabnet" / target


def save_tabnet(model, model_dir: Path, target: str) -> None:
    out = _tabnet_dir(model_dir, target)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zpath = model.save_model(str(Path(tmp) / target))
        with zipfile.ZipFile(zpath) as zf:
            for name in ("model_params.json", "network.pt"):
                (out / name).write_bytes(zf.read(name))


def load_tabnet(model_dir: Path, target: str):
    from pytorch_tabnet.tab_model import TabNetClassifier

    src = _tabnet_dir(model_dir, target)
    parts = [src / "model_params.json", src / "network.pt"]
    for p in parts:
        if not p.exists():
            raise FileNotFoundError(f"Missing Model 1 artifact: {p}")
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / f"{target}.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            for p in parts:
                zf.write(p, p.name)
        model = TabNetClassifier(device_name="cpu")
        model.load_model(str(zpath))
    return model


def full_proba(model, X: np.ndarray) -> np.ndarray:
    """TabNet only emits columns for classes seen in training; place them in the 3-class layout."""
    proba = model.predict_proba(X)
    full = np.zeros((len(X), len(LABELS)))
    for col, cls in model.preds_mapper.items():
        full[:, int(cls)] = proba[:, int(col)]
    return full


def prior_correct(proba: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Models trained with class-balanced sampling learn under a uniform class prior;
    multiplying by the true training prior and renormalising recovers calibrated risks."""
    p = proba * prior
    return p / p.sum(axis=-1, keepdims=True)


def apply_monotonic(X: np.ndarray, feature_names: List[str], maps: Dict[str, Dict[str, List[float]]]) -> np.ndarray:
    """Equivalent to sklearn IsotonicRegression(out_of_bounds='clip').transform per feature."""
    X = X.copy()
    for f, m in maps.items():
        i = feature_names.index(f)
        X[:, i] = np.interp(X[:, i], m["x"], m["y"])
    return X


def artifact_backend(model_dir: Path) -> str:
    """'tabnet' or 'xgboost' as recorded in model_dir/manifest.json (absent = 'tabnet', revisions 1-3)."""
    manifest_path = Path(model_dir) / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing Model 1 artifact: {manifest_path}")
    return json.loads(manifest_path.read_text()).get("backend", "tabnet")


def load_predictor(model_dir: Path) -> "Model1Predictor":
    """Predictor for whichever backend model_dir holds."""
    backend = artifact_backend(model_dir)
    if backend == "tabnet":
        return Model1Predictor(model_dir)
    if backend == "xgboost":
        return XGBoostPredictor(model_dir)
    raise ValueError(f"Unknown Model 1 backend {backend!r} in {model_dir}/manifest.json")


class Model1Predictor:
    """Loads a complete Model 1 artifact set and produces per-target risk outputs."""

    backend = "tabnet"

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        manifest_path = self.model_dir / "manifest.json"
        prep_path = self.model_dir / "preprocessing.json"
        for p in (manifest_path, prep_path):
            if not p.exists():
                raise FileNotFoundError(f"Missing Model 1 artifact: {p}")
        self.manifest = json.loads(manifest_path.read_text())
        if self.manifest.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
            raise ValueError(f"Unsupported artifact schema {self.manifest.get('schema_version')}")
        prep = json.loads(prep_path.read_text())
        self.feature_names: List[str] = prep["feature_names"]
        self.medians = np.asarray(prep["imputer_median"], dtype=float)
        self.mean = np.asarray(prep["scaler_mean"], dtype=float)
        self.scale = np.asarray(prep["scaler_scale"], dtype=float)
        self.monotonic: Dict[str, Dict] = prep["monotonic"]
        self.class_prior = {t: np.asarray(v, dtype=float) for t, v in prep["class_prior"].items()}
        missing = [t for t in TARGETS if t not in self.monotonic or t not in self.class_prior]
        if missing:
            raise ValueError(f"preprocessing.json is incomplete for: {missing}")
        found = self.manifest.get("backend", "tabnet")
        if found != self.backend:
            raise ValueError(f"{self.model_dir} holds a {found!r} model; use model1_artifacts.load_predictor()")
        self.models = {t: self._load_model(t) for t in TARGETS}

    # -- backend-specific parts (overridden by XGBoostPredictor) --------------------------------
    def _load_model(self, target: str):
        return load_tabnet(self.model_dir, target)

    def _decision(self, X: np.ndarray, target: str) -> np.ndarray:
        """Class scores in the 3-class layout for model-input rows X (float32)."""
        return full_proba(self.models[target], X)

    def _calibrate(self, decision: np.ndarray, X: np.ndarray, target: str) -> np.ndarray:
        """Calibrated outcome probabilities from the decision scores (same shape as decision)."""
        return prior_correct(decision, self.class_prior[target])

    def _attribution(self, X: np.ndarray, target: str, pred: int) -> np.ndarray:
        """Non-negative per-feature attribution for the single row X (TabNet: attention mask)."""
        explain, _ = self.models[target].explain(X)
        return explain[0]

    def predict_proba_matrix(self, X_raw: np.ndarray, target: str, calibrated: bool = False) -> np.ndarray:
        """Batch class probabilities for raw feature rows (columns in self.feature_names order, NaN = missing).
        calibrated=False: the balanced-training scores used for the risk tier (label);
        calibrated=True: prior-corrected outcome probabilities."""
        X = np.where(np.isnan(X_raw), self.medians, X_raw)
        X = apply_monotonic((X - self.mean) / self.scale, self.feature_names, self.monotonic[target])
        X = X.astype(np.float32)
        proba = self._decision(X, target)
        return self._calibrate(proba, X, target) if calibrated else proba

    def _scaled(self, patient: Dict[str, Any]) -> np.ndarray:
        x = np.array([np.nan if patient.get(f) is None else float(patient[f]) for f in self.feature_names])
        x = np.where(np.isnan(x), self.medians, x)
        return ((x - self.mean) / self.scale)[None, :]

    def predict(self, patient: Dict[str, Any]) -> Dict[str, dict]:
        """
        label           risk tier from the class-balanced model (argmax of decision_proba);
                        balanced training is what lets moderate/high patients be detected
        decision_proba  the balanced-training class scores behind the label
        proba           calibrated probabilities of each observed outcome level
        severity_score  calibrated expected outcome level in [0, 2]; input to portion sizing
        confidence      decision_proba of the assigned tier
        """
        base = self._scaled(patient)
        out = {}
        for target in self.models:
            X = apply_monotonic(base, self.feature_names, self.monotonic[target]).astype(np.float32)
            decision = self._decision(X, target)[0]
            decision = decision / decision.sum()
            calibrated = self._calibrate(decision, X, target)
            pred = int(np.argmax(decision))
            attr = self._attribution(X, target, pred)
            attr = attr / attr.sum() if attr.sum() > 0 else np.zeros_like(attr)
            ranked = sorted(zip(self.feature_names, attr), key=lambda kv: kv[1], reverse=True)[:5]
            out[target] = {
                "label": LABELS[pred],
                "severity_score": round(float(np.dot(calibrated, [0.0, 1.0, 2.0])), 4),
                "confidence": round(float(decision[pred]), 4),
                "proba": {lbl: round(float(p), 4) for lbl, p in zip(LABELS, calibrated)},
                "decision_proba": {lbl: round(float(p), 4) for lbl, p in zip(LABELS, decision)},
                "feature_attribution": {f: round(float(w), 4) for f, w in ranked},
            }
        return out


# ── XGBoost backend (revision 4) ─────────────────────────────────────────────────────────────
def _xgboost_dir(model_dir: Path, target: str) -> Path:
    return Path(model_dir) / "xgboost" / target


def save_xgboost(model, model_dir: Path, target: str) -> None:
    out = _xgboost_dir(model_dir, target)
    out.mkdir(parents=True, exist_ok=True)
    booster = model.get_booster()
    # XGBClassifier.predict_proba uses only the trees up to the early-stopping best iteration; a raw
    # Booster uses every tree. Keep exactly the trees the fitted model predicts with.
    best = getattr(model, "best_iteration", None)
    if best is not None:
        booster = booster[: best + 1]
    booster.save_model(str(out / "model.json"))


def save_xgboost_ordinal(models, model_dir: Path, target: str) -> None:
    out = _xgboost_dir(model_dir, target)
    out.mkdir(parents=True, exist_ok=True)
    for k, model in zip((1, 2), models):
        booster = model.get_booster()
        best = getattr(model, "best_iteration", None)
        if best is not None:
            booster = booster[: best + 1]
        booster.save_model(str(out / f"model_ge{k}.json"))


def _load_booster(path: Path):
    # On Windows, torch's DLLs fail to initialise (WinError 1114) if xgboost was loaded first in the
    # process, which breaks any later torch import (TabNet, cohort loading). Load torch first when present.
    try:
        import torch  # noqa: F401
    except ImportError:
        pass
    import xgboost as xgb  # imported lazily: only needed when the xgboost backend is deployed

    if not path.exists():
        raise FileNotFoundError(f"Missing Model 1 artifact: {path}")
    booster = xgb.Booster()
    booster.load_model(str(path))
    booster.set_param({"nthread": 1, "device": "cpu"})
    return booster


def load_xgboost(model_dir: Path, target: str):
    """A booster (3-class softmax) or a (P(y>=1), P(y>=2)) pair of boosters (ordinal)."""
    d = _xgboost_dir(model_dir, target)
    if (d / "model_ge1.json").exists():
        return (_load_booster(d / "model_ge1.json"), _load_booster(d / "model_ge2.json"))
    return _load_booster(d / "model.json")


def _cumulative_to_classes(p_ge1, p_ge2):
    """Same as baselines_gbm.cumulative_to_classes (kept here so deployment needs no training code)."""
    p1 = np.asarray(p_ge1, dtype=float)
    p2 = np.minimum(np.asarray(p_ge2, dtype=float), p1)
    return np.column_stack([1.0 - p1, p1 - p2, p2])


class XGBoostPredictor(Model1Predictor):
    """Same artifact layout and outputs as the TabNet predictor; per-patient attribution is
    TreeSHAP |contribution| to the predicted class (XGBoost's built-in pred_contribs)."""

    backend = "xgboost"

    def _load_model(self, target: str):
        return load_xgboost(self.model_dir, target)

    def __init__(self, model_dir: Path):
        super().__init__(model_dir)
        prep = json.loads((self.model_dir / "preprocessing.json").read_text())
        self.ordinal_shift = {t: tuple(v) for t, v in prep.get("ordinal_shift", {}).items()}
        for t, m in self.models.items():
            if isinstance(m, tuple) and t not in self.ordinal_shift:
                raise ValueError(f"preprocessing.json has no ordinal_shift for {t}")

    def _ordinal(self, target: str) -> bool:
        return isinstance(self.models[target], tuple)

    def _cumulative(self, X: np.ndarray, target: str, calibrated: bool):
        import xgboost as xgb

        dm = xgb.DMatrix(X)
        out = []
        for booster, shift in zip(self.models[target], self.ordinal_shift[target]):
            z = np.asarray(booster.predict(dm, output_margin=True), dtype=float) + (shift if calibrated else 0.0)
            out.append(1.0 / (1.0 + np.exp(-z)))
        return out

    def _decision(self, X: np.ndarray, target: str) -> np.ndarray:
        import xgboost as xgb

        if self._ordinal(target):
            return _cumulative_to_classes(*self._cumulative(X, target, calibrated=False))
        proba = self.models[target].predict(xgb.DMatrix(X))
        return np.asarray(proba, dtype=float).reshape(len(X), len(LABELS))

    def _calibrate(self, decision: np.ndarray, X: np.ndarray, target: str) -> np.ndarray:
        if not self._ordinal(target):
            return super()._calibrate(decision, X, target)
        cal = _cumulative_to_classes(*self._cumulative(X, target, calibrated=True))
        return cal[0] if np.ndim(decision) == 1 else cal

    def _attribution(self, X: np.ndarray, target: str, pred: int) -> np.ndarray:
        import xgboost as xgb

        dm = xgb.DMatrix(X)
        n_feat = len(self.feature_names)
        if self._ordinal(target):
            # class 0 <- P(y>=1) model, class 2 <- P(y>=2) model, class 1 <- both
            c1, c2 = (np.abs(np.asarray(b.predict(dm, pred_contribs=True)).reshape(len(X), n_feat + 1))
                      for b in self.models[target])
            return {0: c1, 1: c1 + c2, 2: c2}[pred][0, :-1]
        contribs = self.models[target].predict(dm, pred_contribs=True)
        contribs = np.asarray(contribs).reshape(len(X), len(LABELS), n_feat + 1)
        return np.abs(contribs[0, pred, :-1])  # drop the bias column
