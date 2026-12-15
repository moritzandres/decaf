"""Image reconstruction from EEG via SDXL-Turbo + IP-Adapter and 8 evaluation metrics."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor
from torchvision import models
from torchvision.models.feature_extraction import create_feature_extractor
from transformers import CLIPVisionModelWithProjection

from decaf.evaluation.retrieval import collect_predictions

log = logging.getLogger(__name__)

CLIP_MODEL = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
SDXL_TURBO_MODEL = "stabilityai/sdxl-turbo"
IP_ADAPTER_REPO = "h94/IP-Adapter"
IP_ADAPTER_WEIGHT = "ip-adapter_sdxl_vit-h.safetensors"

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
SWAV_URL = "https://dl.fbaipublicfiles.com/deepcluster/swav_800ep_pretrain.pth.tar"


def _average_by_image(values: np.ndarray, filepaths: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    fp_arr = np.asarray([str(f) for f in filepaths])
    images, inverse, counts = np.unique(fp_arr, return_inverse=True, return_counts=True)
    sums = np.zeros((len(images), values.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, values)
    return images, (sums / counts[:, None]).astype(np.float32)


def predict_and_standardize(  # noqa: PLR0913
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    eval_loader: torch.utils.data.DataLoader,
    stats_path: str | Path,
    out_path: str | Path,
    *,
    device: str = "cuda",
) -> Path:
    """Standardize test predictions using train-prediction stats and save ``.npz``."""
    with np.load(stats_path) as f:
        t_mean = f["mean"].astype(np.float64)
        t_std = f["std"].astype(np.float64)

    tr_preds = collect_predictions(model, train_loader, device=device)
    tr_y = tr_preds.y_pred.float().numpy()
    p_mean = tr_y.mean(axis=0).astype(np.float64)
    p_std = np.maximum(tr_y.std(axis=0).astype(np.float64), 1e-6)

    ev_preds = collect_predictions(model, eval_loader, device=device)
    y_pred = ev_preds.y_pred.float().numpy()
    y_true = ev_preds.y_true.float().numpy()

    std_trials = (((y_pred - p_mean) / p_std) * t_std + t_mean).astype(np.float32)
    images, pred_avg = _average_by_image(std_trials, ev_preds.filepath)
    _, gt_avg = _average_by_image((y_true * t_std + t_mean).astype(np.float32), ev_preds.filepath)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, filepaths=images, pred=pred_avg, gt=gt_avg)
    return out


def reconstruct_images(
    pred_npz: str | Path,
    out_dir: str | Path,
    *,
    use_gt: bool = False,
    device: str = "cuda",
) -> Path:
    """Reconstruct 512x512 images from CLIP embeddings via SDXL-Turbo + IP-Adapter."""
    from diffusers import AutoPipelineForText2Image  # noqa: PLC0415

    data = np.load(pred_npz)
    filepaths = data["filepaths"]
    embeds = data["gt"] if use_gt else data["pred"]

    pipe = AutoPipelineForText2Image.from_pretrained(
        SDXL_TURBO_MODEL, torch_dtype=torch.float16, variant="fp16"
    )
    pipe.load_ip_adapter(
        IP_ADAPTER_REPO,
        subfolder="sdxl_models",
        weight_name=IP_ADAPTER_WEIGHT,
        image_encoder_folder=None,
    )
    pipe.set_ip_adapter_scale(1.0)
    pipe.set_progress_bar_config(disable=True)
    pipe = pipe.to(device)

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    for idx, (fp, emb_vec) in enumerate(zip(filepaths, embeds, strict=True)):
        target = out_root / f"{Path(str(fp)).stem}.png"
        if target.exists():
            continue
        emb = torch.from_numpy(emb_vec).to(device, torch.float16)[None, None, :]
        gen = torch.Generator(device).manual_seed(1000 + idx)
        img = pipe(
            prompt="",
            ip_adapter_image_embeds=[emb],
            num_inference_steps=4,
            guidance_scale=0.0,
            height=512,
            width=512,
            generator=gen,
        ).images[0]
        img.save(target)
    return out_root


def _load_images(paths: Sequence[Path]) -> Tensor:
    arrays = [np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0 for p in paths]
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)


def _resize(x: Tensor, size: int) -> Tensor:
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)


def pixcorr(recon: Tensor, gt: Tensor) -> float:
    a, b = _resize(recon, 425).flatten(1), _resize(gt, 425).flatten(1)
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    r = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))
    return float(r.mean())


def ssim(recon: Tensor, gt: Tensor) -> float:
    from skimage.color import rgb2gray  # noqa: PLC0415
    from skimage.metrics import structural_similarity  # noqa: PLC0415

    scores = []
    for r, g in zip(_resize(recon, 425), _resize(gt, 425), strict=True):
        rg = rgb2gray(r.permute(1, 2, 0).clamp(0, 1).numpy())
        gg = rgb2gray(g.permute(1, 2, 0).clamp(0, 1).numpy())
        scores.append(
            structural_similarity(
                rg, gg, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1.0
            )
        )
    return float(np.mean(scores))


def two_way_identification(recon_feat: np.ndarray, gt_feat: np.ndarray) -> float:
    r = np.corrcoef(recon_feat, gt_feat)[: len(recon_feat), len(recon_feat) :]
    congruent = np.diag(r)
    return float((100.0 * (r < congruent[:, None]).sum(1) / (len(r) - 1)).mean())


def correlation_distance(recon_feat: np.ndarray, gt_feat: np.ndarray) -> float:
    a = recon_feat - recon_feat.mean(1, keepdims=True)
    b = gt_feat - gt_feat.mean(1, keepdims=True)
    return float((1.0 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))).mean())


class ReconstructionFeatureExtractor:
    """Frozen AlexNet, InceptionV3, CLIP ViT-L/14, EfficientNet-B1, and SwAV extractors."""

    def __init__(self, swav_weights: str | Path | None = None, device: str = "cuda") -> None:
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        alex = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1).eval()
        self.alex = create_feature_extractor(alex, {"features.4": "l2", "features.11": "l5"}).to(self.device)
        inc = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT).eval()
        self.inception = create_feature_extractor(inc, {"avgpool": "out"}).to(self.device)
        eff = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.DEFAULT).eval()
        self.effnet = create_feature_extractor(eff, {"avgpool": "out"}).to(self.device)

        swav = models.resnet50(weights=None)
        if swav_weights is not None and Path(swav_weights).exists():
            state = torch.load(swav_weights, map_location="cpu", weights_only=True)
        else:
            state = torch.hub.load_state_dict_from_url(SWAV_URL, map_location="cpu")
        state = {k.removeprefix("module."): v for k, v in state.items()}
        swav.load_state_dict(state, strict=False)
        swav.eval()
        self.swav = create_feature_extractor(swav, {"avgpool": "out"}).to(self.device)

        self.clip = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14").eval().to(self.device)

    @torch.inference_mode()
    def __call__(self, images: Tensor) -> dict[str, np.ndarray]:
        out: dict[str, list[np.ndarray]] = {
            k: [] for k in ("AlexNet(2)", "AlexNet(5)", "Inception", "CLIP", "EffNet-B", "SwAV")
        }
        mean = IMAGENET_MEAN.to(self.device)
        std = IMAGENET_STD.to(self.device)
        c_mean = CLIP_MEAN.to(self.device)
        c_std = CLIP_STD.to(self.device)
        for batch in images.split(25):
            x = batch.to(self.device)
            a = self.alex((_resize(x, 256) - mean) / std)
            out["AlexNet(2)"].append(a["l2"].flatten(1).cpu().numpy())
            out["AlexNet(5)"].append(a["l5"].flatten(1).cpu().numpy())
            out["Inception"].append(self.inception((_resize(x, 342) - mean) / std)["out"].flatten(1).cpu().numpy())
            out["EffNet-B"].append(self.effnet((_resize(x, 255) - mean) / std)["out"].flatten(1).cpu().numpy())
            out["SwAV"].append(self.swav((_resize(x, 224) - mean) / std)["out"].flatten(1).cpu().numpy())
            out["CLIP"].append(self.clip(pixel_values=(_resize(x, 224) - c_mean) / c_std).image_embeds.cpu().numpy())
        return {k: np.concatenate(v).astype(np.float64) for k, v in out.items()}


def evaluate_reconstructions(
    recon_dir: str | Path,
    stimulus_paths: Sequence[str | Path],
    *,
    swav_weights: str | Path | None = None,
    device: str = "cuda",
) -> dict[str, float]:
    """Compute all 8 image reconstruction metrics (Table 7)."""
    recon_root = Path(recon_dir)
    gt_imgs = _load_images([Path(p) for p in stimulus_paths])
    recon_imgs = _load_images([recon_root / f"{Path(p).stem}.png" for p in stimulus_paths])
    extractor = ReconstructionFeatureExtractor(swav_weights=swav_weights, device=device)
    gf = extractor(gt_imgs)
    rf = extractor(recon_imgs)
    return {
        "PixCorr": pixcorr(recon_imgs, gt_imgs),
        "SSIM": ssim(recon_imgs, gt_imgs),
        "Alex(2)": two_way_identification(rf["AlexNet(2)"], gf["AlexNet(2)"]),
        "Alex(5)": two_way_identification(rf["AlexNet(5)"], gf["AlexNet(5)"]),
        "Inception": two_way_identification(rf["Inception"], gf["Inception"]),
        "CLIP": two_way_identification(rf["CLIP"], gf["CLIP"]),
        "EffNet-B": correlation_distance(rf["EffNet-B"], gf["EffNet-B"]),
        "SwAV": correlation_distance(rf["SwAV"], gf["SwAV"]),
    }
