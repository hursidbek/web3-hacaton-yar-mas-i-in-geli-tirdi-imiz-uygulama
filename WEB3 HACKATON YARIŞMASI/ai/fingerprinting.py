from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import librosa
import numpy as np
import tensorflow as tf


class FingerprintStore:
    def __init__(self, store_path: str | Path) -> None:
        self.store_path = Path(store_path)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.store_path.exists():
            self.store_path.write_text("{}", encoding="utf-8")

    def _read_all(self) -> Dict[str, List[float]]:
        raw = self.store_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            return {}
        return data

    def _write_all(self, data: Dict[str, List[float]]) -> None:
        self.store_path.write_text(json.dumps(data, ensure_ascii=True), encoding="utf-8")

    def upsert(self, track_id: str, fingerprint: np.ndarray) -> None:
        data = self._read_all()
        data[track_id] = fingerprint.astype(float).tolist()
        self._write_all(data)

    def all(self) -> Dict[str, np.ndarray]:
        data = self._read_all()
        return {k: np.array(v, dtype=np.float32) for k, v in data.items()}


class AudioFingerprinter:
    def __init__(self) -> None:
        self.sample_rate = 22_050
        self.n_mels = 128
        self.n_fft = 2048
        self.hop_length = 512
        self.target_frames = 128

        self.encoder = self._build_encoder()

    @staticmethod
    def _build_encoder() -> tf.keras.Model:
        try:
            return tf.keras.applications.MobileNetV2(
                include_top=False,
                weights="imagenet",
                input_shape=(224, 224, 3),
                pooling="avg",
            )
        except Exception:
            # Fall back to random initialization when pretrained weights
            # are unavailable so the service can still boot in offline setups.
            return tf.keras.applications.MobileNetV2(
                include_top=False,
                weights=None,
                input_shape=(224, 224, 3),
                pooling="avg",
            )

    def _mel_spectrogram(self, file_path: str | Path) -> np.ndarray:
        y, sr = librosa.load(str(file_path), sr=self.sample_rate, mono=True)
        mel = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            power=2.0,
        )
        db = librosa.power_to_db(mel, ref=np.max)
        db = (db - db.min()) / (db.max() - db.min() + 1e-8)

        if db.shape[1] < self.target_frames:
            pad = self.target_frames - db.shape[1]
            db = np.pad(db, ((0, 0), (0, pad)), mode="constant")
        else:
            db = db[:, : self.target_frames]

        return db.astype(np.float32)

    def _prepare_cnn_input(self, mel_db: np.ndarray) -> np.ndarray:
        image = (mel_db * 255.0).astype(np.uint8)
        image = np.stack([image, image, image], axis=-1)
        image = tf.image.resize(image, [224, 224]).numpy().astype(np.float32)
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
        return np.expand_dims(image, axis=0)

    def extract_fingerprint(self, file_path: str | Path) -> np.ndarray:
        mel_db = self._mel_spectrogram(file_path)
        cnn_input = self._prepare_cnn_input(mel_db)
        embedding = self.encoder.predict(cnn_input, verbose=0)[0]
        norm = np.linalg.norm(embedding) + 1e-10
        return (embedding / norm).astype(np.float32)

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-10
        return float(np.dot(a, b) / denom)

    def find_matches(
        self,
        query_fingerprint: np.ndarray,
        known: Dict[str, np.ndarray],
        threshold: float = 0.90,
    ) -> Dict[str, Any]:
        if not known:
            return {
                "is_infringement": False,
                "best_match_track_id": None,
                "best_similarity": 0.0,
                "matches": [],
            }

        scores = []
        for track_id, fp in known.items():
            sim = self.cosine_similarity(query_fingerprint, fp)
            scores.append({"track_id": track_id, "similarity": round(sim, 4)})

        scores.sort(key=lambda x: x["similarity"], reverse=True)
        best = scores[0]
        is_infringement = best["similarity"] >= threshold

        return {
            "is_infringement": is_infringement,
            "best_match_track_id": best["track_id"],
            "best_similarity": best["similarity"],
            "matches": scores[:5],
        }
