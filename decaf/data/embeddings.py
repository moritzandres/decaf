"""Image embedding extraction and caching for DINOv2-giant and CLIP-ViT-H."""

from __future__ import annotations

import gc
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

log = logging.getLogger(__name__)

EMBEDDING_SPECS: dict[str, dict[str, object]] = {
    "dinov2": {
        "model_name": "facebook/dinov2-giant",
        "imsize": 518,
        "layer_frac": 0.6667,
        "dim": 1536,
        "mode": "hidden",
    },
    "clip_hidden": {
        "model_name": "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
        "imsize": 224,
        "layer_frac": 0.6667,
        "dim": 1280,
        "mode": "hidden",
    },
    "clip_proj": {
        "model_name": "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
        "imsize": None,
        "layer_frac": None,
        "dim": 1024,
        "mode": "projection",
    },
}


@dataclass(frozen=True)
class EmbeddingStore:
    """Memory-mapped or in-memory embedding lookup keyed by image stem."""

    features: np.ndarray          # (N, D) float32
    stem_to_idx: dict[str, int]
    stems: list[str]
    target_name: str

    def lookup(self, stems: Sequence[str] | np.ndarray) -> np.ndarray:
        idx = [self.stem_to_idx[str(s)] for s in stems]
        return np.asarray(self.features[idx], dtype=np.float32)


class _TensorImageDataset(Dataset):
    def __init__(self, filepaths: Sequence[Path], imsize: int) -> None:
        self.filepaths = list(filepaths)
        self.transform = transforms.Compose([transforms.Resize(imsize), transforms.ToTensor()])

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.filepaths[idx]) as img:
            return self.transform(img.convert("RGB"))

    @staticmethod
    def collate_fn(images: list[torch.Tensor]) -> torch.Tensor | list[torch.Tensor]:
        if all(im.shape == images[0].shape for im in images):
            return torch.stack(images)
        return images


class _PilImageDataset(Dataset):
    def __init__(self, filepaths: Sequence[Path]) -> None:
        self.filepaths = list(filepaths)

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int) -> Image.Image:
        with Image.open(self.filepaths[idx]) as img:
            return img.convert("RGB")


def _fix_pixel_values(inputs: dict[str, torch.Tensor]) -> None:
    if "pixel_values" in inputs:
        nans = inputs["pixel_values"].isnan()
        if nans.any():
            inputs["pixel_values"][nans] = 0.0
            inputs["pixel_values"] = inputs["pixel_values"].float()


def compute_embeddings_for_images(
    filepaths: Sequence[str | Path],
    target_name: str,
    *,
    batch_size: int = 32,
    num_workers: int = 4,
    device: str = "cuda",
) -> np.ndarray:
    """Compute ``(N, D)`` float32 embeddings matching the frozen extraction specs."""
    if target_name not in EMBEDDING_SPECS:
        raise ValueError(f"Unknown target_name={target_name!r}; expected one of {list(EMBEDDING_SPECS)}")
    spec = EMBEDDING_SPECS[target_name]
    model_name = str(spec["model_name"])
    mode = str(spec["mode"])
    paths = [Path(p) for p in filepaths]

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    if mode == "hidden":
        from transformers import AutoImageProcessor, CLIPImageProcessor, CLIPVisionModel, Dinov2Model

        imsize = int(spec["imsize"])  # type: ignore[arg-type]
        layer_frac = float(spec["layer_frac"])  # type: ignore[arg-type]
        if target_name == "dinov2":
            model = Dinov2Model.from_pretrained(model_name).to(device).eval()
            processor = AutoImageProcessor.from_pretrained(model_name, do_rescale=False)
        else:
            model = CLIPVisionModel.from_pretrained(model_name).to(device).eval()
            processor = CLIPImageProcessor.from_pretrained(model_name, do_rescale=False)

        ds = _TensorImageDataset(paths, imsize=imsize)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            multiprocessing_context="spawn" if num_workers > 0 else None,
            collate_fn=_TensorImageDataset.collate_fn,
        )
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for batch in tqdm(loader, desc=f"Extracting {target_name}", disable=len(paths) <= batch_size):
                imgs = [i.float() for i in batch]
                inputs = processor(images=imgs, return_tensors="pt")
                _fix_pixel_values(inputs)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                out = model(**inputs, output_hidden_states=True)
                out = getattr(out, "vision_model_output", out)
                states = out.hidden_states
                if states is None:
                    raise RuntimeError(f"Model {model_name!r} returned hidden_states=None.")
                layer_idx = int(layer_frac * (len(states) - 1))
                pooled = states[layer_idx].mean(dim=1).float().cpu().numpy()
                chunks.append(pooled)
        del model
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        return np.concatenate(chunks, axis=0).astype(np.float32)

    # mode == "projection" (CLIP-ViT-H projected 1024-d embeddings for SDXL-Turbo IP-Adapter)
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    model = CLIPVisionModelWithProjection.from_pretrained(model_name).to(device).eval()
    processor = CLIPImageProcessor.from_pretrained(model_name)
    ds_pil = _PilImageDataset(paths)
    loader = DataLoader(
        ds_pil,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        multiprocessing_context="spawn" if num_workers > 0 else None,
        collate_fn=list,
    )
    chunks = []
    with torch.inference_mode():
        for images in tqdm(loader, desc=f"Extracting {target_name}", disable=len(paths) <= batch_size):
            inputs = processor(images=images, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            embeds = model(**inputs).image_embeds.float().cpu().numpy()
            chunks.append(embeds)
    del model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return np.concatenate(chunks, axis=0).astype(np.float32)


def extract_embeddings(
    stems: Sequence[str],
    filepaths: Sequence[str | Path],
    out_dir: str | Path,
    target_name: str,
    *,
    batch_size: int = 32,
    num_workers: int = 4,
    device: str = "cuda",
    overwrite: bool = False,
) -> Path:
    """Compute and cache ``features.npy`` + ``stems.json`` under ``<out_dir>/<target_name>/``."""
    target_dir = Path(out_dir) / target_name
    feat_path = target_dir / "features.npy"
    stems_path = target_dir / "stems.json"

    if feat_path.exists() and stems_path.exists() and not overwrite:
        existing = json.loads(stems_path.read_text(encoding="utf-8"))
        existing_stems = existing["stems"] if isinstance(existing, dict) else existing
        if existing_stems == list(stems):
            log.info("Using cached %s embeddings at %s", target_name, target_dir)
            return target_dir

    feats = compute_embeddings_for_images(
        filepaths, target_name, batch_size=batch_size, num_workers=num_workers, device=device
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_feat = feat_path.with_name(feat_path.name + ".tmp.npy")
    np.save(tmp_feat, feats)
    tmp_feat.replace(feat_path)

    tmp_stems = stems_path.with_name(stems_path.name + ".tmp")
    tmp_stems.write_text(json.dumps({"target": target_name, "stems": list(stems)}, indent=2) + "\n", encoding="utf-8")
    tmp_stems.replace(stems_path)
    return target_dir


def load_embeddings(emb_root: str | Path, target_name: str) -> EmbeddingStore:
    """Load cached embeddings as an :class:`EmbeddingStore`."""
    target_dir = Path(emb_root) / target_name
    if not (target_dir / "features.npy").exists():
        # Allow passing the target directory directly
        target_dir = Path(emb_root)
    payload = json.loads((target_dir / "stems.json").read_text(encoding="utf-8"))
    stems = payload["stems"] if isinstance(payload, dict) else payload
    features = np.load(target_dir / "features.npy", mmap_mode="r", allow_pickle=False)
    stem_to_idx = {str(s): i for i, s in enumerate(stems)}
    return EmbeddingStore(
        features=features,
        stem_to_idx=stem_to_idx,
        stems=list(stems),
        target_name=target_name,
    )


def compute_clip_stats(store: EmbeddingStore, train_stems: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-dimension mean and std over THINGS training images (ddof=0)."""
    unique = sorted(set(str(s) for s in train_stems))
    feats = store.lookup(unique).astype(np.float64)
    mean = feats.mean(axis=0).astype(np.float32)
    std = np.maximum(feats.std(axis=0, ddof=0), 1e-6).astype(np.float32)
    return mean, std


def save_clip_stats(path: str | Path, mean: np.ndarray, std: np.ndarray) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, mean=mean.astype(np.float32), std=std.astype(np.float32))
    return out


def apply_clip_stats(features: np.ndarray, stats_path: str | Path) -> np.ndarray:
    """Z-score ``features`` with saved training statistics."""
    with np.load(stats_path) as f:
        mean = f["mean"].astype(np.float32)
        std = f["std"].astype(np.float32)
    return ((features - mean) / std).astype(np.float32)
