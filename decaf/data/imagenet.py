"""Concept-disjoint ImageNet-21K filtering against THINGS-EEG2 concepts (Appendix A.4)."""

from __future__ import annotations

import csv
import json
import random
import re
import warnings
from collections import deque
from pathlib import Path
from typing import Any

from decaf import REPO_ROOT

DEFAULT_CORRECTIONS = REPO_ROOT / "configs" / "augmentation" / "things_wordnet_corrections.json"
DEFAULT_WNIDS = REPO_ROOT / "configs" / "augmentation" / "imagenet_disjoint_wnids.txt"
MIN_OBJECT_DEPTH = 5
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _normalize(value: str) -> str:
    value = re.sub(r"^\d+_", "", str(value).strip().lower())
    return " ".join(re.findall(r"[^\W_]+", value.replace("_", " ")))


def load_audited_wnids(path: str | Path = DEFAULT_WNIDS) -> list[str]:
    """Load the audited 1,264 concept-disjoint WordNet WNIDs."""
    ids = [
        line.split()[0]
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if any(not re.fullmatch(r"n\d{8}", w) for w in ids):
        raise ValueError(f"Invalid WNID entry in {path}")
    return ids


def _require_wordnet() -> Any:
    try:
        from nltk.corpus import wordnet as wn

        wn.synsets("dog", pos=wn.NOUN)
        return wn
    except LookupError as exc:
        raise RuntimeError(
            "NLTK WordNet corpus not found. Install it with: python -m nltk.downloader wordnet omw-1.4"
        ) from exc


def _synset_from_wnid(wn: Any, wnid: str) -> Any:
    if not re.fullmatch(r"n\d{8}", wnid):
        raise ValueError(f"Invalid noun WNID: {wnid!r}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        synset = wn.synset_from_pos_and_offset("n", int(wnid[1:]))
    if synset is None:
        raise ValueError(f"WNID not found in WordNet: {wnid}")
    return synset


def _closure(seeds: set[Any], step_fn: Any) -> set[Any]:
    seen = set(seeds)
    queue = deque(seeds)
    while queue:
        cur = queue.popleft()
        for nxt in step_fn(cur):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return seen


def _all_hypernyms(synset: Any) -> set[Any]:
    return _closure({synset}, lambda s: s.hypernyms() + s.instance_hypernyms())


def _all_hyponyms(synset: Any) -> set[Any]:
    return _closure({synset}, lambda s: s.hyponyms() + s.instance_hyponyms())


def _domain(wn: Any, ancestors: set[Any]) -> str:
    for anchor, domain in (
        ("person.n.01", "person"),
        ("location.n.01", "location"),
        ("structure.n.01", "structure"),
        ("geological_formation.n.01", "landform"),
        ("anatomical_structure.n.01", "body_part"),
        ("artifact.n.01", "artifact"),
        ("organism.n.01", "organism"),
        ("natural_object.n.01", "natural_object"),
        ("substance.n.01", "substance"),
    ):
        if wn.synset(anchor) in ancestors:
            return domain
    return "other"


def _is_object_synset(wn: Any, synset: Any, min_depth: int = MIN_OBJECT_DEPTH) -> bool:
    """Keep artifact, natural_object, or organism synsets at WordNet depth >= 5."""
    ancestors = _all_hypernyms(synset)
    return _domain(wn, ancestors) in {"artifact", "natural_object", "organism"} and synset.min_depth() >= min_depth


def load_things_concepts(image_metadata_path: str | Path) -> list[str]:
    """Load unique normalized THINGS-EEG2 concept strings from ``image_metadata.npy``."""
    import numpy as np

    meta = np.load(image_metadata_path, allow_pickle=True).item()
    concepts: set[str] = set()
    for split in ("train", "test"):
        key = f"{split}_img_concepts_THINGS"
        vals = meta.get(key, meta.get(f"{split}_img_concepts"))
        for v in vals:
            concepts.add(_normalize(str(v)))
    return sorted(concepts)


def _load_things_from_tsv(
    wn: Any,
    things_concepts_tsv: Path,
    corrections_path: Path,
) -> tuple[set[Any], set[str]]:
    corrections = json.loads(corrections_path.read_text(encoding="utf-8"))
    blocked_anchors: set[Any] = set()
    blocked_aliases: set[str] = set()

    with things_concepts_tsv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            uid = row["uniqueID"]
            if uid in corrections:
                corr = corrections[uid]
                synsets = [wn.synset(sname) for sname in corr["synsets"]]
                mode = corr["mode"]
                alias_vals = corr.get("aliases", row["WordNet Synonyms"].split(","))
            else:
                synsets = [_synset_from_wnid(wn, row["WordNet ID"].strip())]
                mode = "exact"
                alias_vals = row["WordNet Synonyms"].split(",")

            blocked_anchors.update(synsets)
            blocked_aliases.add(_normalize(re.sub(r"\d+$", "", uid)))
            for a in alias_vals:
                norm = _normalize(a)
                if norm:
                    blocked_aliases.add(norm)
            if mode == "exact":
                for s in synsets:
                    for lemma in s.lemmas():
                        blocked_aliases.add(_normalize(lemma.name()))

    return blocked_anchors, blocked_aliases


def _map_things_to_synsets(
    wn: Any,
    things_concepts: list[str],
    corrections_path: Path,
) -> set[Any]:
    corrections = json.loads(corrections_path.read_text(encoding="utf-8"))
    blocked: set[Any] = set()
    for concept in things_concepts:
        if concept in corrections:
            for sname in corrections[concept]["synsets"]:
                blocked.add(wn.synset(sname))
            continue
        lemma = concept.rstrip("0123456789")
        matches = wn.synsets(lemma, pos=wn.NOUN) or wn.synsets(concept, pos=wn.NOUN)
        if matches:
            blocked.add(matches[0])
    return blocked


def filter_disjoint_categories(
    candidate_wnids: list[str],
    things_concepts: list[str] | None = None,
    *,
    things_concepts_tsv: str | Path | None = None,
    wnids_path: str | Path | None = DEFAULT_WNIDS,
    corrections_path: str | Path = DEFAULT_CORRECTIONS,
    min_depth: int = MIN_OBJECT_DEPTH,
) -> list[str]:
    """Return ImageNet WNIDs disjoint from THINGS concepts under WordNet 3.0.

    - If ``things_concepts_tsv`` is provided, runs the full WordNet 3.0 identity,
      hypernym/hyponym, alias-collision, and object-domain audit using the
      official THINGS WordNet IDs and documented corrections.
    - Otherwise, if ``wnids_path`` is given, filters ``candidate_wnids`` against
      the pre-audited 1,264-category WNID list.
    - Otherwise falls back to lemma-based lookup from ``things_concepts``.
    """
    if things_concepts_tsv is None and wnids_path is not None:
        allowed = set(load_audited_wnids(wnids_path))
        return sorted(set(candidate_wnids) & allowed)

    wn = _require_wordnet()
    corr = Path(corrections_path)
    blocked_aliases: set[str] = set()
    if things_concepts_tsv is not None:
        things_synsets, blocked_aliases = _load_things_from_tsv(
            wn, Path(things_concepts_tsv), corr
        )
    else:
        things_synsets = _map_things_to_synsets(wn, things_concepts or [], corr)

    excluded: set[Any] = set()
    for syn in things_synsets:
        excluded |= _all_hyponyms(syn)
        excluded |= _all_hypernyms(syn)

    kept: list[str] = []
    for wnid in sorted(set(candidate_wnids)):
        try:
            syn = _synset_from_wnid(wn, wnid)
        except ValueError:
            continue
        if syn in excluded:
            continue
        if blocked_aliases and any(_normalize(l.name()) in blocked_aliases for l in syn.lemmas()):
            continue
        if _is_object_synset(wn, syn, min_depth=min_depth):
            kept.append(wnid)
    return kept


def sample_imagenet_subset(
    imagenet_root: str | Path,
    things_image_metadata: str | Path | None = None,
    *,
    things_concepts_tsv: str | Path | None = None,
    wnids_path: str | Path | None = DEFAULT_WNIDS,
    per_category: int = 10,
    seed: int = 42,
    corrections_path: str | Path = DEFAULT_CORRECTIONS,
) -> tuple[list[str], list[Path], list[str]]:
    """Select ``per_category`` images per concept-disjoint object category.

    ``imagenet_root`` should contain ``<wnid>/`` subdirectories (either directly
    or under ``imagenet_root/images/<wnid>/``).
    Returns ``(stems, filepaths, wnids)``.
    """
    root = Path(imagenet_root).expanduser().resolve()
    images_dir = root / "images" if (root / "images").is_dir() else root
    wnid_dirs = sorted(p for p in images_dir.iterdir() if p.is_dir() and re.fullmatch(r"n\d{8}", p.name))
    if not wnid_dirs:
        raise FileNotFoundError(f"No WNID directories (nXXXXXXXX) found under {images_dir}")

    things_concepts = load_things_concepts(things_image_metadata) if things_image_metadata is not None else None
    eligible = set(
        filter_disjoint_categories(
            [p.name for p in wnid_dirs],
            things_concepts,
            things_concepts_tsv=things_concepts_tsv,
            wnids_path=wnids_path,
            corrections_path=corrections_path,
        )
    )

    rng = random.Random(seed)
    stems: list[str] = []
    paths: list[Path] = []
    wnids: list[str] = []

    for p in wnid_dirs:
        if p.name not in eligible:
            continue
        imgs = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in _IMAGE_EXTS)
        if len(imgs) < per_category:
            continue
        chosen = sorted(rng.sample(imgs, per_category))
        for img_path in chosen:
            stems.append(f"imagenet_{img_path.stem}")
            paths.append(img_path.resolve())
            wnids.append(p.name)

    return stems, paths, wnids
