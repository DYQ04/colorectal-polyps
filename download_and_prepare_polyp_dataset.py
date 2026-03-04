import os
import shutil
import zipfile
import random
import glob
from pathlib import Path

import requests
from tqdm import tqdm
import cv2
import kagglehub


# =========================
# 配置
# =========================
BASE_DIR = Path(r"E:\research\2.Project\First Author\8.CVxirou\data")
RAW_DIR = BASE_DIR / "raw"
OUT_DIR = BASE_DIR / "dataset"  # 最终结构：dataset/train|val/images|masks

SEED = 2026
KVA_VAL_RATIO = 0.10           # Kvasir-SEG 1000张 -> 900/100
CLINIC_VAL_COUNT = 62          # CVC-612 常用划分 -> 550/62

KVA_URL = "https://datasets.simula.no/kvasir-seg/Kvasir-SEG.zip"
KVA_ZIP = RAW_DIR / "Kvasir-SEG.zip"
KVA_UNZIP = RAW_DIR / "Kvasir-SEG"

CLINIC_SLUG = "balraj98/cvcclinicdb"
CLINIC_RAW = RAW_DIR / "CVC-ClinicDB"


# =========================
# 工具函数
# =========================
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def download_file(url: str, dst: Path):
    ensure_dir(dst.parent)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[Skip] Already downloaded: {dst}")
        return

    print(f"[Download] {url}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        with open(dst, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dst.name) as pbar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    print(f"[OK] Saved: {dst}")


def unzip(zip_path: Path, out_dir: Path):
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"[Skip] Already unzipped: {out_dir}")
        return
    ensure_dir(out_dir)
    print(f"[Unzip] {zip_path} -> {out_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    print("[OK] Unzipped.")


def list_images(folder: Path):
    exts = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"]
    files = []
    for e in exts:
        files.extend(folder.glob(e))
    return sorted(files)


def find_image_mask_dirs(root: Path):
    """
    尽量鲁棒地找到 images_dir 和 masks_dir
    适配：
    - Kvasir-SEG：images / masks（常见）
    - CVC-ClinicDB：Original / Ground Truth（常见）
    """
    all_dirs = [p for p in root.rglob("*") if p.is_dir()]

    def score_dir(d: Path):
        # 目录里图片数作为打分
        return len(list_images(d))

    # 候选关键字
    img_keys = ["images", "image", "imgs", "original"]
    msk_keys = ["masks", "mask", "ground truth", "groundtruth", "ground_truth", "gt", "annotation", "annotations"]

    img_candidates = []
    msk_candidates = []

    for d in all_dirs:
        name = d.name.lower()
        n = score_dir(d)
        if n == 0:
            continue
        if any(k == name for k in img_keys) or any(k in name for k in img_keys):
            img_candidates.append((n, d))
        if any(k == name for k in msk_keys) or any(k in name for k in msk_keys):
            msk_candidates.append((n, d))

    # 如果按名字找不到，就兜底：非mask关键字当image候选
    if not img_candidates:
        img_like = []
        for d in all_dirs:
            n = score_dir(d)
            if n == 0:
                continue
            name = d.name.lower()
            if not any(k in name for k in msk_keys):
                img_like.append((n, d))
        img_candidates = img_like

    if not msk_candidates:
        msk_like = []
        for d in all_dirs:
            n = score_dir(d)
            if n == 0:
                continue
            name = d.name.lower()
            if any(k in name for k in msk_keys):
                msk_like.append((n, d))
        msk_candidates = msk_like

    if not img_candidates or not msk_candidates:
        raise RuntimeError(f"Could not locate images/masks folders under: {root}")

    img_dir = sorted(img_candidates, key=lambda x: x[0], reverse=True)[0][1]
    msk_dir = sorted(msk_candidates, key=lambda x: x[0], reverse=True)[0][1]

    print(f"[Found] images_dir = {img_dir}")
    print(f"[Found] masks_dir  = {msk_dir}")
    return img_dir, msk_dir


def match_mask(img_path: Path, mask_dir: Path):
    """
    默认同名匹配；扩展名可不同
    """
    stem = img_path.stem
    cand = mask_dir / img_path.name
    if cand.exists():
        return cand
    for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
        cand = mask_dir / (stem + ext)
        if cand.exists():
            return cand
    # 兜底模糊匹配
    hits = sorted(mask_dir.glob(stem + "*"))
    for h in hits:
        if h.is_file():
            return h
    return None


def ensure_out_structure():
    for split in ["train", "val"]:
        ensure_dir(OUT_DIR / split / "images")
        ensure_dir(OUT_DIR / split / "masks")


def save_mask_png(src_mask: Path, dst_png: Path):
    m = cv2.imread(str(src_mask), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise RuntimeError(f"Failed to read mask: {src_mask}")
    cv2.imwrite(str(dst_png), m)


def split_pairs(pairs, val_ratio=None, val_count=None, seed=SEED):
    """
    pairs: [(img, mask), ...]
    指定 val_ratio 或 val_count 二选一
    """
    random.seed(seed)
    pairs = pairs[:]
    random.shuffle(pairs)

    if val_count is not None:
        v = min(val_count, len(pairs))
    else:
        v = int(round(len(pairs) * float(val_ratio)))

    val_pairs = pairs[:v]
    train_pairs = pairs[v:]
    return train_pairs, val_pairs


def write_pairs_to_out(train_pairs, val_pairs, prefix):
    """
    合并写入 OUT_DIR，并统一重命名避免冲突：
    - images: prefix_000001.<orig_ext>
    - masks : prefix_000001.png
    """
    ensure_out_structure()

    def write(split, pairs, start_idx=0):
        for i, (img_p, msk_p) in enumerate(pairs):
            idx = start_idx + i
            new_img = OUT_DIR / split / "images" / f"{prefix}_{idx:06d}{img_p.suffix.lower()}"
            new_msk = OUT_DIR / split / "masks" / f"{prefix}_{idx:06d}.png"
            shutil.copy2(img_p, new_img)
            save_mask_png(msk_p, new_msk)

    # 为了让 train/val 各自编号连续，这里 split 内从0开始编号即可
    write("train", train_pairs, start_idx=0)
    write("val", val_pairs, start_idx=0)

    print(f"[OK] {prefix}: train={len(train_pairs)}, val={len(val_pairs)}")


# =========================
# 主流程
# =========================
def main():
    ensure_dir(RAW_DIR)
    ensure_dir(OUT_DIR)

    # -------- 1) 下载 Kvasir-SEG（官方zip）
    print("\n==== (1/3) Download Kvasir-SEG ====")
    download_file(KVA_URL, KVA_ZIP)
    unzip(KVA_ZIP, KVA_UNZIP)

    kva_img_dir, kva_msk_dir = find_image_mask_dirs(KVA_UNZIP)
    kva_imgs = list_images(kva_img_dir)

    kva_pairs = []
    for img_p in kva_imgs:
        msk_p = match_mask(img_p, kva_msk_dir)
        if msk_p is None:
            raise RuntimeError(f"[Kvasir] Mask not found for: {img_p}")
        kva_pairs.append((img_p, msk_p))
    print(f"[Kvasir] pairs = {len(kva_pairs)}")

    kva_train, kva_val = split_pairs(kva_pairs, val_ratio=KVA_VAL_RATIO, seed=SEED)

    # -------- 2) 下载 CVC-ClinicDB（kagglehub）
    print("\n==== (2/3) Download CVC-ClinicDB via kagglehub ====")
    download_path = Path(kagglehub.dataset_download(CLINIC_SLUG))
    print("[kagglehub] downloaded to:", download_path)

    # 复制到你的 raw 目录，保证结构固定
    if CLINIC_RAW.exists():
        print(f"[ClinicDB] remove old raw folder: {CLINIC_RAW}")
        shutil.rmtree(CLINIC_RAW)
    shutil.copytree(download_path, CLINIC_RAW)
    print("[ClinicDB] copied to:", CLINIC_RAW)

    clinic_img_dir, clinic_msk_dir = find_image_mask_dirs(CLINIC_RAW)
    clinic_imgs = list_images(clinic_img_dir)

    clinic_pairs = []
    for img_p in clinic_imgs:
        msk_p = match_mask(img_p, clinic_msk_dir)
        if msk_p is None:
            # 有些镜像可能少量匹配不上，打印并跳过
            print(f"[ClinicDB][Skip] mask not found for: {img_p.name}")
            continue
        clinic_pairs.append((img_p, msk_p))
    print(f"[ClinicDB] pairs = {len(clinic_pairs)}")

    clinic_train, clinic_val = split_pairs(clinic_pairs, val_count=CLINIC_VAL_COUNT, seed=SEED)

    # -------- 3) 合并写入同一个 dataset/train|val
    print("\n==== (3/3) Merge into one dataset/train|val ====")

    # 先清空旧输出（避免重复叠加）
    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        print(f"[Output] remove old dataset folder: {OUT_DIR}")
        shutil.rmtree(OUT_DIR)
    ensure_dir(OUT_DIR)
    ensure_out_structure()

    # 写入 Kvasir
    write_pairs_to_out(kva_train, kva_val, prefix="kvasir")

    # 写入 ClinicDB（追加到同一个文件夹里：需要“追加编号”防覆盖）
    # 这里我们做“追加版写入”
    def append_pairs(split, pairs, prefix):
        img_out = OUT_DIR / split / "images"
        msk_out = OUT_DIR / split / "masks"
        ensure_dir(img_out)
        ensure_dir(msk_out)

        # 当前已有多少张，作为起始索引
        existing = len(list(img_out.glob("*")))
        start_idx = existing

        for i, (img_p, msk_p) in enumerate(pairs):
            idx = start_idx + i
            new_img = img_out / f"{prefix}_{idx:06d}{img_p.suffix.lower()}"
            new_msk = msk_out / f"{prefix}_{idx:06d}.png"
            shutil.copy2(img_p, new_img)
            save_mask_png(msk_p, new_msk)

    append_pairs("train", clinic_train, prefix="clinicdb")
    append_pairs("val", clinic_val, prefix="clinicdb")

    print("\n✅ DONE.")
    print("Final structure:", OUT_DIR)
    print("train/images =", len(list((OUT_DIR/'train'/'images').glob('*'))))
    print("train/masks  =", len(list((OUT_DIR/'train'/'masks').glob('*'))))
    print("val/images   =", len(list((OUT_DIR/'val'/'images').glob('*'))))
    print("val/masks    =", len(list((OUT_DIR/'val'/'masks').glob('*'))))


if __name__ == "__main__":
    main()