"""Best-effort, bounded disk cache for normalized CLIP image features."""

import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


DEFAULT_CLIP_CACHE_BYTES = 128 * 1024**2
_PREFIX = "clip-features-v1-"
_LOGGER = logging.getLogger("lmms-eval")


class SamplingCache:
    def __init__(self, directory, max_bytes=DEFAULT_CLIP_CACHE_BYTES):
        self.directory = Path(directory).expanduser()
        self.max_bytes = max_bytes

    @staticmethod
    def key(video_path, indices, clip_settings):
        try:
            path = Path(video_path).resolve(strict=True)
            stat = path.stat()
        except (OSError, RuntimeError):
            return None
        identity = {
            "video": [str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns],
            "decoder": "decord/rgb",
            "indices": indices.tolist(),
            "clip": clip_settings,
        }
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()

    def _path(self, key):
        return self.directory / f"{_PREFIX}{key}.npz"

    def load(self, key, shape):
        try:
            with self._path(key).open("rb") as file:
                if os.fstat(file.fileno()).st_size > self.max_bytes:
                    return None
                with np.load(file, allow_pickle=False) as archive:
                    features = archive["features"]
        except FileNotFoundError:
            return None
        except (OSError, ValueError, TypeError, EOFError, KeyError, BadZipFile) as error:
            _LOGGER.debug("Could not read CLIP frame features for %s: %s", key, error)
            return None
        if features.shape != shape or features.dtype != np.float32 or not np.isfinite(features).all():
            return None
        if not np.allclose(np.linalg.norm(features, axis=-1), 1.0):
            return None
        return features

    def store(self, key, features):
        if features.nbytes >= self.max_bytes:
            return
        temporary = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.directory, suffix=".tmp", delete=False) as file:
                temporary = Path(file.name)
                np.savez(file, features=features)
            if temporary.stat().st_size <= self.max_bytes:
                os.replace(temporary, self._path(key))
                self._prune()
        except (OSError, ValueError) as error:
            _LOGGER.debug("Could not store CLIP frame features for %s: %s", key, error)
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError as error:
                    _LOGGER.debug("Could not remove temporary CLIP frame features %s: %s", temporary, error)

    def _prune(self):
        entries = []
        for path in self.directory.glob(f"{_PREFIX}*.npz"):
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            entries.append((stat.st_mtime_ns, stat.st_size, path))

        excess = sum(size for _, size, _ in entries) - self.max_bytes
        for _, size, path in sorted(entries):
            if excess <= 0:
                break
            path.unlink(missing_ok=True)
            excess -= size
