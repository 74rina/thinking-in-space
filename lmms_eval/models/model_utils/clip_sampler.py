"""Lazy OpenAI CLIP feature extraction for video frame sampling."""

from contextlib import contextmanager
from importlib import metadata

import torch
from PIL import Image


CLIP_MODEL = "ViT-B/32"
CLIP_REVISION = "a1d071733d7111c9c014f024669f959182114e33"
DEFAULT_CLIP_BATCH_SIZE = 8
_INSTALL_MESSAGE = "Spatial and question sampling require the clip_sampling extra (see docs/video_frame_sampling.md for installation)"


class ClipSampler:
    feature_dim = 512

    def __init__(self, device="cpu", batch_size=DEFAULT_CLIP_BATCH_SIZE):
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("sampling_clip_batch_size must be a positive integer")
        self.device = torch.device(device)
        self.batch_size = batch_size
        self._model = None

    @property
    def cache_settings(self):
        return {
            "model": CLIP_MODEL,
            "clip_revision": CLIP_REVISION,
            "preprocess": "openai-clip/224/bicubic/center-crop/rgb/normalize",
            "pillow_version": metadata.version("pillow"),
            "torchvision_version": metadata.version("torchvision"),
            "torch_version": str(torch.__version__),
            "device_type": self.device.type,
            "batch_size": self.batch_size,
        }

    def _load(self):
        try:
            import clip
        except ImportError as error:
            raise ImportError(_INSTALL_MESSAGE) from error
        if not hasattr(clip, "load") or not hasattr(clip, "tokenize"):
            raise ImportError(_INSTALL_MESSAGE)

        model, self._preprocess = clip.load(CLIP_MODEL, device="cpu", jit=False)
        self._model = model.eval()
        self._tokenize = clip.tokenize

    @contextmanager
    def on_device(self):
        if self._model is None:
            self._load()
        try:
            if self.device.type != "cpu":
                self._model.to(self.device)
            yield
        finally:
            if self.device.type != "cpu":
                self._model.to("cpu")

    @torch.inference_mode()
    def encode_images(self, frames):
        pixels = torch.stack([self._preprocess(Image.fromarray(frame)) for frame in frames]).to(self.device)
        features = self._model.encode_image(pixels)
        return torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()

    @torch.inference_mode()
    def encode_text(self, question):
        tokens = self._tokenize([question], truncate=True).to(self.device)
        feature = self._model.encode_text(tokens)
        return torch.nn.functional.normalize(feature.float(), dim=-1)[0].cpu().numpy()

    @staticmethod
    def cosine_similarity(image_features, text_feature):
        """Cosine similarity of already normalized features."""
        return image_features @ text_feature
