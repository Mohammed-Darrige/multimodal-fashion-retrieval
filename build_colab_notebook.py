"""Generate the original Colab T4 retrieval experiment.

Does NOT touch any existing homework files outside cbir-prod/.
"""

import ast
import json
from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parent
NB_PATH = ROOT / "notebooks" / "cbir_prod_colab_t4.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


def build_cells():
    cells = []

    cells.append(
        md(
            """
# Çok Modlu Görsel + Metin Moda Arama Motoru (`cbir-prod`) — Colab T4 Pipeline

Çalışma, moda kataloğunda görsel ve metin sorgularını karşılaştırır. Colab T4 üzerinde veri hazırlama, model değerlendirme, CPU ölçümleri ve galeri dışa aktarımını içerir. Güncel web arayüzü için demo sekmesi çıktıları gerekmez.

**Hız Optimizasyonları:**
- Ham veri seti ve `12K` adet `384×384` WebP dosya yalnızca Colab yerel NVMe SSD (`/content/work`) üzerinde işlenir.
- `styles.csv` sınıf ön-filtrelemesi görsel okuma (I/O) öncesinde yapılır (~3× daha hızlı).
- Görseller Drive'a tek tek değil, **tek `.tar` arşivi** (`gallery_webp_384.tar`) olarak aktarılır.
- Embedding çıkarımı `FP16` (`autocast`) + `batch_size=128` + `num_workers=4` ile çalışır ve her model tamamlandığında Drive'a checkpoint kaydedilir.

**Lisans / Kaynak Notu:** `paramaggarwal/fashion-product-images-dataset` Myntra kaynaklı görseller içerir; bu çalışma ticari olmayan akademik/portföy vitrinidir (toplu ham görsel arşivi GitHub'a yüklenmez).
"""
        )
    )

    # Cell 1
    cells.append(md("## 1. Ortam Kurulumu, GPU Kontrolü ve Google Drive Bağlantısı"))
    cells.append(
        code(
            """
import os, sys, gc, json, math, time, tarfile, shutil, warnings, subprocess
from pathlib import Path

warnings.filterwarnings("ignore")

# Paket kurulumları (sessiz ve hızlı)
PKGS = [
    "kagglehub",
    "open_clip_torch",
    "transformers",
    "timm",
    "faiss-cpu",
    "imagehash",
    "onnx",
    "onnxruntime",
    "onnxscript",
    "scikit-learn",
    "pandas",
    "pyarrow",
    "tqdm",
    "Pillow",
]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PKGS])

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Google Drive bağla
from google.colab import drive
drive.mount("/content/drive", force_remount=False)

DRIVE_OUT = Path("/content/drive/MyDrive/cbir_prod_outputs")
WORK_DIR = Path("/content/work")
WEBP_DIR = WORK_DIR / "webp"
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
WEBP_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DEVICE:", DEVICE)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} | VRAM: {props.total_memory / 1e9:.2f} GB")
else:
    print("UYARI: CUDA bulunamadı! Runtime -> Change runtime type -> T4 GPU seçilmesi önerilir.")
print("DRIVE_OUT:", DRIVE_OUT)
print("WORK_DIR :", WORK_DIR)
"""
        )
    )

    # Cell 2
    cells.append(md("## 2. Hızlı & Devam Edilebilir Veri Seti Hazırlığı (Local NVMe SSD → Single `.tar`)"))
    cells.append(
        code(
            """
import re
from concurrent.futures import ThreadPoolExecutor
import imagehash
from sklearn.model_selection import StratifiedGroupKFold
from tqdm.auto import tqdm

META_PATH = DRIVE_OUT / "splits_metadata.parquet"
TAR_PATH = DRIVE_OUT / "gallery_webp_384.tar"

PRIORITY_CLASSES = [
    "Kurtis", "Tunics", "Flats", "Sandals", "Shirts", "Tshirts",
    "Casual Shoes", "Sports Shoes", "Handbags", "Clutches", "Heels",
    "Flip Flops", "Formal Shoes", "Tops", "Dresses", "Trousers",
    "Jeans", "Watches", "Sunglasses", "Backpacks", "Wallets",
    "Belts", "Jackets", "Sarees", "Sweatshirts", "Shorts",
]
TARGET_NUM_CLASSES = 28
MAX_CANDIDATES_PER_CLASS = 650
WEBP_SIZE = 384
WEBP_QUALITY = 85

def normalize_title(s: str) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"[^a-z0-9\\s]+", " ", s)
    return re.sub(r"\\s+", " ", s).strip()

class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

def setup_kaggle_auth():
    # 1) Ortam değişkenleri zaten varsa
    if os.environ.get("KAGGLE_API_TOKEN") or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        return
    # 2) Colab Secrets
    try:
        from google.colab import userdata
        tok = userdata.get("KAGGLE_API_TOKEN")
        if tok:
            os.environ["KAGGLE_API_TOKEN"] = tok
            return
        u = userdata.get("KAGGLE_USERNAME")
        k = userdata.get("KAGGLE_KEY")
        if u and k:
            os.environ["KAGGLE_USERNAME"] = u
            os.environ["KAGGLE_KEY"] = k
            return
    except Exception:
        pass
    # 3) ~/.kaggle/kaggle.json veya Drive/kaggle.json
    home_kj = Path.home() / ".kaggle" / "kaggle.json"
    drive_kj = Path("/content/drive/MyDrive/kaggle.json")
    if not home_kj.exists() and drive_kj.exists():
        home_kj.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(drive_kj, home_kj)
        os.chmod(home_kj, 0o600)
    if home_kj.exists():
        return
    # 4) Etkileşimli fallback
    import kagglehub
    kagglehub.login()

def process_one_image(args):
    item_id, src_path, dst_path = args
    try:
        with Image.open(src_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            ph = str(imagehash.phash(im, hash_size=8))
            fitted = ImageOps.contain(im, (WEBP_SIZE, WEBP_SIZE), method=Image.Resampling.BICUBIC)
            canvas = Image.new("RGB", (WEBP_SIZE, WEBP_SIZE), (255, 255, 255))
            offset = ((WEBP_SIZE - fitted.width) // 2, (WEBP_SIZE - fitted.height) // 2)
            canvas.paste(fitted, offset)
            canvas.save(dst_path, format="WEBP", quality=WEBP_QUALITY, method=4)
        return item_id, ph, True
    except Exception:
        return item_id, "", False

if META_PATH.exists() and TAR_PATH.exists():
    print("Checkpoint bulundu! Drive'dan yerel NVMe SSD'ye hızlıca açılıyor...")
    t0 = time.time()
    df_meta = pd.read_parquet(META_PATH)
    existing_webp = len(list(WEBP_DIR.glob("*.webp")))
    if existing_webp < len(df_meta):
        with tarfile.open(TAR_PATH, "r") as tf:
            tf.extractall(WEBP_DIR)
    print(f"Hazır: {len(df_meta)} ürün | WebP dosya: {len(list(WEBP_DIR.glob('*.webp')))} | Süre: {time.time() - t0:.1f}s")
else:
    t0 = time.time()
    setup_kaggle_auth()
    import kagglehub
    dl_dir = Path(kagglehub.dataset_download("paramaggarwal/fashion-product-images-dataset"))
    print("Kaggle indirme tamamlandı:", dl_dir)

    # Doğrudan yol kontrolü (rglob 130K+ FUSE dosyasını tarayarak kilitlenmesin)
    direct_candidates = [
        dl_dir / "styles.csv",
        dl_dir / "fashion-dataset" / "styles.csv",
    ]
    styles_path = next((p for p in direct_candidates if p.exists()), None)
    if styles_path is None:
        for d in sorted(dl_dir.iterdir()):
            if d.is_dir() and (d / "styles.csv").exists():
                styles_path = d / "styles.csv"
                break
    assert styles_path is not None, f"styles.csv bulunamadı: {dl_dir}"
    img_dir = styles_path.parent / "images"
    assert img_dir.is_dir(), f"images klasörü bulunamadı: {img_dir}"
    print("Bulunan styles.csv:", styles_path)
    print("Bulunan images/   :", img_dir)

    df = pd.read_csv(styles_path, on_bad_lines="skip", low_memory=False)
    req_cols = ["id", "gender", "masterCategory", "subCategory", "articleType", "baseColour", "productDisplayName"]
    df = df.dropna(subset=req_cols).copy()
    df["id"] = df["id"].astype(str).str.strip()
    for c in req_cols[1:]:
        df[c] = df[c].astype(str).str.strip()

    # Sınıf ön-filtrelemesi (disk I/O öncesinde)
    counts = df["articleType"].value_counts()
    chosen_classes = [c for c in PRIORITY_CLASSES if c in counts.index and counts[c] >= 120]
    for c in counts.index:
        if len(chosen_classes) >= TARGET_NUM_CLASSES:
            break
        if c not in chosen_classes and counts[c] >= 150:
            chosen_classes.append(c)

    df = df[df["articleType"].isin(chosen_classes)].copy()
    # Sınıf başına aday tavanı (rastgele ama deterministik)
    sampled_parts = []
    for cls, g in df.groupby("articleType", sort=True):
        if len(g) > MAX_CANDIDATES_PER_CLASS:
            g = g.sample(n=MAX_CANDIDATES_PER_CLASS, random_state=SEED)
        sampled_parts.append(g)
    df = pd.concat(sampled_parts, ignore_index=True)

    # Tek listdir çağrısıyla mevcut görselleri belirle (16K stat çağrısından çok daha hızlı)
    available_jpgs = {fn[:-4] for fn in os.listdir(img_dir) if fn.endswith(".jpg")}
    df = df[df["id"].isin(available_jpgs)].reset_index(drop=True)
    tasks = [(row["id"], img_dir / f"{row['id']}.jpg", WEBP_DIR / f"{row['id']}.webp") for _, row in df.iterrows()]
    print(f"İşlenecek aday görsel: {len(tasks)} | Sınıf sayısı: {df['articleType'].nunique()}")

    # Paralel tek geçiş: EXIF düzeltme + pHash + 384x384 WebP
    phash_map = {}
    ok_ids = set()
    with ThreadPoolExecutor(max_workers=8) as ex:
        for item_id, ph, ok in tqdm(ex.map(process_one_image, tasks), total=len(tasks), desc="384x384 WebP + pHash"):
            if ok:
                phash_map[item_id] = ph
                ok_ids.add(item_id)

    df = df[df["id"].isin(ok_ids)].reset_index(drop=True)
    df["phash"] = df["id"].map(phash_map)
    df["norm_title"] = df["productDisplayName"].map(normalize_title)
    df["webp_path"] = df["id"].map(lambda x: str(WEBP_DIR / f"{x}.webp"))

    # Union-Find ile pHash + normalize başlık gruplaması (sıfır sızıntı)
    uf = UnionFind(len(df))
    seen_phash, seen_title = {}, {}
    for i, (ph, nt) in enumerate(zip(df["phash"], df["norm_title"])):
        if ph in seen_phash:
            uf.union(i, seen_phash[ph])
        else:
            seen_phash[ph] = i
        if len(nt) >= 8:
            if nt in seen_title:
                uf.union(i, seen_title[nt])
            else:
                seen_title[nt] = i
    df["group_id"] = [uf.find(i) for i in range(len(df))]

    # StratifiedGroupKFold: 12 fold -> 10 Gallery / 1 Val / 1 Test
    sgkf = StratifiedGroupKFold(n_splits=12, shuffle=True, random_state=SEED)
    folds = np.zeros(len(df), dtype=int)
    for f_idx, (_, val_idx) in enumerate(sgkf.split(df, df["articleType"], df["group_id"])):
        folds[val_idx] = f_idx
    df["split"] = np.where(folds == 0, "test", np.where(folds == 1, "val", "gallery"))

    # İsteğe bağlı toplam boyutu ~12.000 civarında tut (oranı koruyarak)
    if len(df) > 12500:
        g_keep = df[df["split"] == "gallery"].sample(n=10000, random_state=SEED)
        v_keep = df[df["split"] == "val"]
        t_keep = df[df["split"] == "test"]
        if len(v_keep) > 1000:
            v_keep = v_keep.sample(n=1000, random_state=SEED)
        if len(t_keep) > 1000:
            t_keep = t_keep.sample(n=1000, random_state=SEED)
        df = pd.concat([g_keep, v_keep, t_keep], ignore_index=True)

    # Sıfır sızıntı doğrulaması
    g_grp = set(df.loc[df["split"] == "gallery", "group_id"])
    v_grp = set(df.loc[df["split"] == "val", "group_id"])
    t_grp = set(df.loc[df["split"] == "test", "group_id"])
    assert len(g_grp & v_grp) == 0, "Gallery-Val grup sızıntısı!"
    assert len(g_grp & t_grp) == 0, "Gallery-Test grup sızıntısı!"
    assert len(v_grp & t_grp) == 0, "Val-Test grup sızıntısı!"

    # Tek .tar arşivi oluştur ve Drive'a tek seferde kopyala
    local_tar = WORK_DIR / "gallery_webp_384.tar"
    keep_ids = set(df["id"])
    with tarfile.open(local_tar, "w") as tf:
        for iid in tqdm(df["id"], desc="WebP .tar paketleme"):
            tf.add(WEBP_DIR / f"{iid}.webp", arcname=f"{iid}.webp")

    df_meta = df[["id", "gender", "masterCategory", "subCategory", "articleType", "baseColour", "productDisplayName", "phash", "norm_title", "group_id", "split"]].copy()
    df_meta.to_parquet(META_PATH, index=False)
    shutil.copy2(local_tar, TAR_PATH)
    print(f"Tamamlandı ({time.time() - t0:.1f}s) | Toplam: {len(df_meta)} | .tar: {TAR_PATH.stat().st_size / 1e6:.1f} MB")

print(df_meta["split"].value_counts())
print("Benzersiz sınıf sayısı:", df_meta["articleType"].nunique())
"""
        )
    )

    # Cell 3
    cells.append(md("## 3. Ön İşleme Sözleşmesi & Birim Testleri"))
    cells.append(
        code(
            """
from transformers import AutoProcessor

# 1) Bölme bütünlüğü
g_ids = set(df_meta.loc[df_meta["split"] == "gallery", "group_id"])
v_ids = set(df_meta.loc[df_meta["split"] == "val", "group_id"])
t_ids = set(df_meta.loc[df_meta["split"] == "test", "group_id"])
assert len(g_ids & v_ids) == 0 and len(g_ids & t_ids) == 0 and len(v_ids & t_ids) == 0, "Grup sızıntısı tespit edildi!"

# 2) Fine-grained kapsama kontrol yardımcısı
gal_df = df_meta[df_meta["split"] == "gallery"].reset_index(drop=True)
gal_fine_keys = set(zip(gal_df["articleType"], gal_df["baseColour"], gal_df["gender"]))

def fine_coverage(sub_df):
    keys = list(zip(sub_df["articleType"], sub_df["baseColour"], sub_df["gender"]))
    return sum(k in gal_fine_keys for k in keys) / max(len(keys), 1)

val_cov = fine_coverage(df_meta[df_meta["split"] == "val"])
test_cov = fine_coverage(df_meta[df_meta["split"] == "test"])
print(f"Fine-grained Galeri kapsama -> Val: {val_cov*100:.2f}% | Test: {test_cov*100:.2f}%")
assert val_cov > 0.70 and test_cov > 0.70, "Fine-grained kapsama beklenenden düşük!"

# 3) SigLIP-2 tokenizer sözleşmesi (padding="max_length", max_length=64 + lowercase)
SIGLIP2_ID = "google/siglip2-base-patch16-224"
siglip2_proc = AutoProcessor.from_pretrained(SIGLIP2_ID)
sample_tok = siglip2_proc(text=["Black Men Shirts".lower()], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
assert sample_tok["input_ids"].shape == (1, 64), f"Beklenmeyen token boyutu: {sample_tok['input_ids'].shape}"
print("SigLIP-2 tokenizer sözleşmesi OK:", tuple(sample_tok["input_ids"].shape))
"""
        )
    )

    # Cell 4
    cells.append(md("## 4. Hızlı T4 GPU Embedding Çıkarımı (4 Model, FP16, Resume-Safe)"))
    cells.append(
        code(
            """
from torch.utils.data import Dataset, DataLoader
import torchvision.models as tvm
import torchvision.transforms as T
import open_clip
from transformers import AutoModel

ALL_PATHS = [str(WEBP_DIR / f"{iid}.webp") for iid in df_meta["id"]]

class WebPDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            im = im.convert("RGB")
            return self.transform(im)

def extract_and_save(name, model_fn, preprocess, batch_size=128, is_hf_siglip=False):
    out_path = DRIVE_OUT / f"emb_{name}.npy"
    if out_path.exists():
        arr = np.load(out_path)
        if arr.shape[0] == len(ALL_PATHS):
            print(f"[ATLA] {name} zaten mevcut: {arr.shape}")
            return arr
    t0 = time.time()
    model = model_fn().to(DEVICE).eval()
    ds = WebPDataset(ALL_PATHS, preprocess)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=(DEVICE.type == "cuda"))
    chunks = []
    with torch.inference_mode():
        for xb in tqdm(dl, desc=f"Extract {name}"):
            xb = xb.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                if is_hf_siglip:
                    feat = model.get_image_features(pixel_values=xb)
                    if hasattr(feat, "pooler_output"):
                        feat = feat.pooler_output
                elif name == "fashionsiglip":
                    feat = model.encode_image(xb)
                else:
                    feat = model(xb)
            feat = F.normalize(feat.float(), p=2, dim=-1)
            chunks.append(feat.cpu().numpy())
    embs = np.vstack(chunks).astype(np.float32)
    norms = np.linalg.norm(embs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), f"{name} L2 norm hatası: {norms.min():.4f}-{norms.max():.4f}"
    np.save(out_path, embs)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[KAYIT] {name}: shape={embs.shape} | süre={time.time() - t0:.1f}s")
    return embs

imagenet_tf = T.Compose([
    T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 1) ResNet-18 (512-D)
def load_resnet18():
    m = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT)
    m.fc = nn.Identity()
    return m

emb_resnet = extract_and_save("resnet18", load_resnet18, imagenet_tf, batch_size=128)

# 2) DINOv2 ViT-S/14 (384-D)
def load_dinov2():
    return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")

emb_dino = extract_and_save("dinov2_vits14", load_dinov2, imagenet_tf, batch_size=128)

# 3) SigLIP-2 (768-D)
siglip2_img_tf = T.Compose([
    T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])
emb_siglip2 = extract_and_save(
    "siglip2",
    lambda: AutoModel.from_pretrained(SIGLIP2_ID),
    siglip2_img_tf,
    batch_size=96,
    is_hf_siglip=True,
)

# 4) Marqo-FashionSigLIP (768-D)
fs_tmp_model, _, fs_preprocess = open_clip.create_model_and_transforms("hf-hub:Marqo/marqo-fashionSigLIP")
del fs_tmp_model
gc.collect()
emb_fs = extract_and_save(
    "fashionsiglip",
    lambda: open_clip.create_model_and_transforms("hf-hub:Marqo/marqo-fashionSigLIP")[0],
    fs_preprocess,
    batch_size=96,
)

print("Tüm embedding dosyaları hazır:", {k: v.shape for k, v in {
    "resnet18": emb_resnet, "dinov2": emb_dino, "siglip2": emb_siglip2, "fashionsiglip": emb_fs
}.items()})
"""
        )
    )

    # Cell 5
    cells.append(md("## 5. Görsel → Görsel Değerlendirme & Val-Kapılı Hibrit (`DINOv2 + FashionSigLIP`)"))
    cells.append(
        code(
            """
gal_mask = (df_meta["split"] == "gallery").to_numpy()
val_mask = (df_meta["split"] == "val").to_numpy()
test_mask = (df_meta["split"] == "test").to_numpy()

gal_meta = df_meta[gal_mask].reset_index(drop=True)
val_meta = df_meta[val_mask].reset_index(drop=True)
test_meta = df_meta[test_mask].reset_index(drop=True)

def eval_image_retrieval(q_emb, g_emb, q_df, g_df, k=10):
    sims = q_emb @ g_emb.T
    topk = np.argsort(-sims, axis=1)[:, :k]

    g_art = g_df["articleType"].to_numpy()
    g_col = g_df["baseColour"].to_numpy()
    g_gen = g_df["gender"].to_numpy()

    g_fine_counts = {}
    for a, c, ge in zip(g_art, g_col, g_gen):
        key = (a, c, ge)
        g_fine_counts[key] = g_fine_counts.get(key, 0) + 1
    g_art_counts = g_df["articleType"].value_counts().to_dict()

    coarse_aps, fine_aps, ndcgs, r1s, r5s = [], [], [], [], []
    fine_covered = 0
    discounts = 1.0 / np.log2(np.arange(2, k + 2))

    for i in range(len(q_df)):
        qa = q_df.iloc[i]["articleType"]
        qc = q_df.iloc[i]["baseColour"]
        qg = q_df.iloc[i]["gender"]

        idx = topk[i]
        m_art = (g_art[idx] == qa)
        m_col = (g_col[idx] == qc)
        m_gen = (g_gen[idx] == qg)

        # Coarse AP@k
        total_art = min(g_art_counts.get(qa, 0), k)
        if total_art > 0:
            hits = np.cumsum(m_art)
            prec = hits / np.arange(1, k + 1)
            coarse_aps.append((prec * m_art).sum() / total_art)

        # Fine AP@k (yalnızca galeride >=1 ilgili öğe olan sorgular)
        n_fine_gal = g_fine_counts.get((qa, qc, qg), 0)
        if n_fine_gal >= 1:
            fine_covered += 1
            m_fine = m_art & m_col & m_gen
            denom = min(n_fine_gal, k)
            hits_f = np.cumsum(m_fine)
            prec_f = hits_f / np.arange(1, k + 1)
            fine_aps.append((prec_f * m_fine).sum() / denom)

        # Graded NDCG@k (0-3)
        gains = np.zeros(k, dtype=np.float32)
        gains[m_art] = 1.0
        gains[m_art & (m_col | m_gen)] = 2.0
        gains[m_art & m_col & m_gen] = 3.0
        dcg = float(np.sum((2.0 ** gains - 1.0) * discounts))

        n3 = g_fine_counts.get((qa, qc, qg), 0)
        n2_plus = int(((g_art == qa) & ((g_col == qc) | (g_gen == qg))).sum())
        n1_plus = int((g_art == qa).sum())
        ideal = np.zeros(k, dtype=np.float32)
        c3 = min(n3, k)
        c2 = min(max(n2_plus - n3, 0), k - c3)
        c1 = min(max(n1_plus - n2_plus, 0), k - c3 - c2)
        ideal[:c3] = 3.0
        ideal[c3:c3 + c2] = 2.0
        ideal[c3 + c2:c3 + c2 + c1] = 1.0
        idcg = float(np.sum((2.0 ** ideal - 1.0) * discounts))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

        r1s.append(float(m_art[0]))
        r5s.append(float(m_art[:5].any()))

    return {
        "coarse_mAP@10": float(np.mean(coarse_aps)),
        "fine_mAP@10": float(np.mean(fine_aps)) if fine_aps else 0.0,
        "fine_coverage": float(fine_covered / max(len(q_df), 1)),
        "graded_NDCG@10": float(np.mean(ndcgs)),
        "Recall@1": float(np.mean(r1s)),
        "Recall@5": float(np.mean(r5s)),
    }

MODELS = {
    "resnet18": emb_resnet,
    "dinov2_vits14": emb_dino,
    "siglip2": emb_siglip2,
    "fashionsiglip": emb_fs,
}

i2i_val, i2i_test = {}, {}
for name, E in MODELS.items():
    i2i_val[name] = eval_image_retrieval(E[val_mask], E[gal_mask], val_meta, gal_meta, k=10)
    i2i_test[name] = eval_image_retrieval(E[test_mask], E[gal_mask], test_meta, gal_meta, k=10)

# Val-kapılı geç füzyon hibrit: w * FashionSigLIP + (1-w) * DINOv2
best_w, best_val_ndcg = 1.0, -1.0
for w in np.linspace(0.0, 1.0, 11):
    q_hyb = np.hstack([np.sqrt(w) * emb_fs[val_mask], np.sqrt(1 - w) * emb_dino[val_mask]])
    g_hyb = np.hstack([np.sqrt(w) * emb_fs[gal_mask], np.sqrt(1 - w) * emb_dino[gal_mask]])
    res = eval_image_retrieval(q_hyb, g_hyb, val_meta, gal_meta, k=10)
    if res["graded_NDCG@10"] > best_val_ndcg:
        best_val_ndcg = res["graded_NDCG@10"]
        best_w = float(w)

fs_val_ndcg = i2i_val["fashionsiglip"]["graded_NDCG@10"]
hybrid_gain = best_val_ndcg - fs_val_ndcg
hybrid_decision = "KEPT" if hybrid_gain >= 0.010 else "PRUNED"

q_hyb_t = np.hstack([np.sqrt(best_w) * emb_fs[test_mask], np.sqrt(1 - best_w) * emb_dino[test_mask]])
g_hyb_t = np.hstack([np.sqrt(best_w) * emb_fs[gal_mask], np.sqrt(1 - best_w) * emb_dino[gal_mask]])
i2i_test["hybrid_dino_fs"] = eval_image_retrieval(q_hyb_t, g_hyb_t, test_meta, gal_meta, k=10)

print(f"Hibrit (DINOv2 + FashionSigLIP) Val optimal w_fs={best_w:.2f} | Val kazanç={hybrid_gain:+.4f} -> Karar: {hybrid_decision}")
print("\\n=== Görsel -> Görsel Test Sonuçları ===")
df_i2i = pd.DataFrame(i2i_test).T
print(df_i2i.round(4).to_string())
"""
        )
    )

    # Cell 6
    cells.append(md("## 6. Metin → Görsel Değerlendirme (`SigLIP-2` vs. `Marqo-FashionSigLIP`)"))
    cells.append(
        code(
            """
# Test metadata'sından tekil, doğal öznitelik sorguları üret (en az 1 galeri eşleşmesi olan)
gal_attr_sets = list(zip(gal_meta["baseColour"], gal_meta["gender"], gal_meta["articleType"]))
gal_attr_lookup = {}
for idx, key in enumerate(gal_attr_sets):
    gal_attr_lookup.setdefault(key, []).append(idx)

unique_test_keys = sorted(set(zip(test_meta["baseColour"], test_meta["gender"], test_meta["articleType"])))
t2i_keys = [k for k in unique_test_keys if len(gal_attr_lookup.get(k, [])) >= 1]
t2i_texts = [f"{col} {gen} {art}" for col, gen, art in t2i_keys]
print(f"Değerlendirilen benzersiz Metin -> Görsel sorgu sayısı: {len(t2i_texts)}")

def eval_text_retrieval(text_embs, img_embs, keys, lookup, k=10):
    sims = text_embs @ img_embs.T
    topk = np.argsort(-sims, axis=1)[:, :k]
    aps, r5s, mrrs = [], [], []
    for i, key in enumerate(keys):
        rel_set = set(lookup[key])
        hits = np.array([1 if j in rel_set else 0 for j in topk[i]], dtype=np.float32)
        denom = min(len(rel_set), k)
        if denom > 0:
            prec = np.cumsum(hits) / np.arange(1, k + 1)
            aps.append(float((prec * hits).sum() / denom))
        r5s.append(float(hits[:5].any()))
        pos = np.where(hits > 0)[0]
        mrrs.append(float(1.0 / (pos[0] + 1)) if len(pos) > 0 else 0.0)
    return {
        "mAP@10": float(np.mean(aps)),
        "Recall@5": float(np.mean(r5s)),
        "MRR@10": float(np.mean(mrrs)),
        "num_queries": len(keys),
    }

def encode_siglip2_texts(texts, model, processor, batch_size=64):
    feats = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = [t.lower() for t in texts[i:i + batch_size]]
            toks = processor(text=batch, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            toks = {k: v.to(DEVICE) for k, v in toks.items() if k in ("input_ids", "attention_mask")}
            out = model.get_text_features(**toks)
            if hasattr(out, "pooler_output"):
                out = out.pooler_output
            out = F.normalize(out.float(), p=2, dim=-1)
            feats.append(out.cpu().numpy())
    return np.vstack(feats).astype(np.float32)

def encode_fs_texts(texts, model, tokenizer, batch_size=64):
    feats = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            toks = tokenizer(texts[i:i + batch_size]).to(DEVICE)
            out = model.encode_text(toks)
            out = F.normalize(out.float(), p=2, dim=-1)
            feats.append(out.cpu().numpy())
    return np.vstack(feats).astype(np.float32)

# SigLIP-2 text eval
s2_model = AutoModel.from_pretrained(SIGLIP2_ID).to(DEVICE).eval()
s2_t_embs = encode_siglip2_texts(t2i_texts, s2_model, siglip2_proc)
t2i_siglip2 = eval_text_retrieval(s2_t_embs, emb_siglip2[gal_mask], t2i_keys, gal_attr_lookup, k=10)
del s2_model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Marqo-FashionSigLIP text eval
fs_model, _, fs_preprocess = open_clip.create_model_and_transforms("hf-hub:Marqo/marqo-fashionSigLIP")
fs_model = fs_model.to(DEVICE).eval()
fs_tok = open_clip.get_tokenizer("hf-hub:Marqo/marqo-fashionSigLIP")
fs_t_embs = encode_fs_texts(t2i_texts, fs_model, fs_tok)
t2i_fs = eval_text_retrieval(fs_t_embs, emb_fs[gal_mask], t2i_keys, gal_attr_lookup, k=10)

t2i_results = {"siglip2": t2i_siglip2, "fashionsiglip": t2i_fs}
print("\\n=== Metin -> Görsel Test Sonuçları ===")
print(pd.DataFrame(t2i_results).T.round(4).to_string())
"""
        )
    )

    # Cell 7
    cells.append(md("## 7. FAISS İndeksleme Kıyaslaması (`IndexFlatIP` FP32 / FP16 / SQ8)"))
    cells.append(
        code(
            """
import faiss

g_fs = np.ascontiguousarray(emb_fs[gal_mask].astype(np.float32))
q_fs = np.ascontiguousarray(emb_fs[test_mask].astype(np.float32))
n_gal, dim = g_fs.shape

def bench_faiss(index, queries, k=10):
    # warm-up
    index.search(queries[:10], k)
    lats = []
    for i in range(len(queries)):
        t0 = time.perf_counter()
        index.search(queries[i:i + 1], k)
        lats.append((time.perf_counter() - t0) * 1000.0)
    return float(np.percentile(lats, 50)), float(np.percentile(lats, 95))

# 1) Exact IndexFlatIP (FP32)
idx_fp32 = faiss.IndexFlatIP(dim)
idx_fp32.add(g_fs)
p50_32, p95_32 = bench_faiss(idx_fp32, q_fs)
ram_fp32 = g_fs.nbytes / 1e6

# 2) FP16 vektör saklama (RAM ölçümü + yeniden cast doğrulaması)
g_fp16 = g_fs.astype(np.float16)
ram_fp16 = g_fp16.nbytes / 1e6
idx_fp16_recon = faiss.IndexFlatIP(dim)
idx_fp16_recon.add(g_fp16.astype(np.float32))
p50_16, p95_16 = bench_faiss(idx_fp16_recon, q_fs)
_, I32 = idx_fp32.search(q_fs, 10)
_, I16 = idx_fp16_recon.search(q_fs, 10)
fp16_overlap = float(np.mean([len(set(a) & set(b)) / 10.0 for a, b in zip(I32, I16)]))

# 3) SQ8 (IndexScalarQuantizer QT_8bit)
idx_sq8 = faiss.IndexScalarQuantizer(dim, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
idx_sq8.train(g_fs)
idx_sq8.add(g_fs)
p50_q8, p95_q8 = bench_faiss(idx_sq8, q_fs)
_, Iq8 = idx_sq8.search(q_fs, 10)
sq8_overlap = float(np.mean([len(set(a) & set(b)) / 10.0 for a, b in zip(I32, Iq8)]))
ram_sq8 = (n_gal * dim) / 1e6

faiss_bench = {
    "IndexFlatIP_FP32": {"ram_mb": round(ram_fp32, 2), "p50_ms": round(p50_32, 3), "p95_ms": round(p95_32, 3), "top10_overlap": 1.0},
    "IndexFlatIP_FP16_storage": {"ram_mb": round(ram_fp16, 2), "p50_ms": round(p50_16, 3), "p95_ms": round(p95_16, 3), "top10_overlap": round(fp16_overlap, 4)},
    "IndexSQ8": {"ram_mb": round(ram_sq8, 2), "p50_ms": round(p50_q8, 3), "p95_ms": round(p95_q8, 3), "top10_overlap": round(sq8_overlap, 4)},
}
print("=== FAISS İndeks Kıyaslaması (N=10K, HNSW bilinçli olarak atlandı) ===")
print(pd.DataFrame(faiss_bench).T.to_string())

# Üretim indeksini ve galeri metadata'sını kaydet
FAISS_PATH = DRIVE_OUT / "faiss_fashionsiglip_flat.index"
faiss.write_index(idx_fp32, str(FAISS_PATH))
gal_records = gal_meta[["id", "gender", "articleType", "baseColour", "productDisplayName"]].to_dict(orient="records")
(DRIVE_OUT / "gallery_metadata.json").write_text(json.dumps(gal_records, ensure_ascii=False), encoding="utf-8")
print(f"Kaydedildi: {FAISS_PATH.name} ({FAISS_PATH.stat().st_size / 1e6:.2f} MB) | gallery_metadata.json ({len(gal_records)} kayıt)")
"""
        )
    )

    # Cell 8
    cells.append(md("## 8. İki Ayrı OOD Eşiği Kalibrasyonu (`tau_img`, `tau_txt`) & Skor Ölçekleme"))
    cells.append(
        code(
            """
import torchvision.datasets as tvd
from sklearn.metrics import roc_auc_score, roc_curve

def compute_ood_metrics(id_scores, ood_scores):
    y = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    s = np.concatenate([id_scores, ood_scores])
    auroc = float(roc_auc_score(y, s))
    fpr, tpr, thr = roc_curve(y, s)
    idx = np.searchsorted(tpr, 0.95)
    idx = min(idx, len(fpr) - 1)
    return auroc, float(fpr[idx]), float(thr[idx])

# 1) Görsel OOD distractor: CIFAR-10 test seti (500 OOD-Val + 500 OOD-Test)
cifar = tvd.CIFAR10(root=str(WORK_DIR / "cifar10"), train=False, download=True, transform=fs_preprocess)
rng = np.random.default_rng(SEED)
ood_idxs = rng.choice(len(cifar), size=1000, replace=False)
ood_imgs = torch.stack([cifar[int(i)][0] for i in ood_idxs])

ood_img_embs = []
with torch.inference_mode():
    for i in range(0, len(ood_imgs), 64):
        xb = ood_imgs[i:i + 64].to(DEVICE)
        feat = fs_model.encode_image(xb)
        feat = F.normalize(feat.float(), p=2, dim=-1)
        ood_img_embs.append(feat.cpu().numpy())
ood_img_embs = np.vstack(ood_img_embs).astype(np.float32)

id_val_max = (emb_fs[val_mask] @ g_fs.T).max(axis=1)
id_test_max = (emb_fs[test_mask] @ g_fs.T).max(axis=1)
ood_val_max = (ood_img_embs[:500] @ g_fs.T).max(axis=1)
ood_test_max = (ood_img_embs[500:] @ g_fs.T).max(axis=1)

# Kalibrasyon sadece Val + OOD-Val üzerinde
_, _, tau_img_hard = compute_ood_metrics(id_val_max, ood_val_max)
tau_img_soft = float(np.percentile(id_val_max, 5))  # Gerçek fotoğraflarda yumuşak uyarı bandı
img_auroc, img_fpr95, _ = compute_ood_metrics(id_test_max, ood_test_max)

# 2) Metin OOD distractor: 100 alakasız sorgu (50 Val + 50 Test)
OOD_TEXTS = [
    "chocolate cake recipe", "python sorting algorithm", "football world cup final",
    "quantum mechanics lecture", "weather forecast tomorrow", "toyota corolla engine",
    "fresh pepperoni pizza", "bitcoin price prediction", "dental implant surgery",
    "classical piano sonata", "renewable solar energy", "spaceX rocket launch",
    "espresso coffee machine", "wooden dining table", "gaming mechanical keyboard",
    "apartment rent contract", "airplane cockpit view", "deep sea jellyfish",
    "organic tomato salad", "smartphone battery replacement", "history of roman empire",
    "yoga breathing exercise", "french grammar workbook", "electric guitar amplifier",
    "camping tent waterproof", "plastic kitchen blender", "basketball dunk highlight",
    "medical blood test report", "mountain hiking trail map", "ceramic flower vase",
    "wireless router setup", "birthday party balloons", "solar eclipse photography",
    "fresh orange juice bottle", "car tire winter chains", "science fiction novel",
    "stainless steel frying pan", "city traffic congestion", "dog training whistle",
    "tropical beach sunset", "office laser printer", "strawberry ice cream cone",
    "football stadium lights", "construction excavator machine", "chess opening strategy",
    "cat sleeping on sofa", "garden lawn mower", "digital multimeter tool",
    "hotel room reservation", "volcano lava eruption",
    "how to bake sourdough bread", "linux kernel compilation", "olympic swimming pool",
    "linear algebra eigenvalues", "thunderstorm lightning bolt", "motorcycle brake pads",
    "sushi platter salmon", "stock market crash 2008", "orthopedic back pain",
    "violin concerto mozart", "wind turbine generator", "mars rover landing",
    "cappuccino latte art", "leather office sofa", "bluetooth headset mic",
    "mortgage interest rate", "helicopter rescue mission", "coral reef fish",
    "grilled chicken burger", "laptop screen replacement", "ancient egypt pyramids",
    "pilates core workout", "spanish verb conjugation", "drum kit cymbals",
    "sleeping bag minus ten", "microwave oven defrost", "tennis grand slam final",
    "annual tax return form", "national park waterfall", "porcelain coffee mug",
    "ethernet cable cat6", "wedding cake decoration", "lunar crater telescope",
    "mango smoothie recipe", "truck diesel filter", "detective mystery book",
    "cast iron skillet pan", "subway train schedule", "bird feeder wooden",
    "snowy alpine village", "inkjet photo paper", "vanilla cupcake frosting",
    "baseball pitcher fastball", "concrete mixer truck", "poker probability odds",
    "golden retriever puppy", "electric hedge trimmer", "soldering iron station",
    "flight boarding pass", "earthquake magnitude scale",
]
ood_t_embs = encode_fs_texts(OOD_TEXTS, fs_model, fs_tok)
id_t_all_max = (fs_t_embs @ g_fs.T).max(axis=1)
mid_t = len(id_t_all_max) // 2
id_t_val_max, id_t_test_max = id_t_all_max[:mid_t], id_t_all_max[mid_t:]
ood_t_val_max = (ood_t_embs[:50] @ g_fs.T).max(axis=1)
ood_t_test_max = (ood_t_embs[50:] @ g_fs.T).max(axis=1)

_, _, tau_txt_hard = compute_ood_metrics(id_t_val_max, ood_t_val_max)
tau_txt_soft = float(np.percentile(id_t_val_max, 5))
txt_auroc, txt_fpr95, _ = compute_ood_metrics(id_t_test_max, ood_t_test_max)

ood_cal = {
    "image": {
        "tau_hard": round(float(tau_img_hard), 4),
        "tau_soft": round(float(tau_img_soft), 4),
        "test_auroc": round(img_auroc, 4),
        "test_fpr95": round(img_fpr95, 4),
        "id_p50": round(float(np.median(id_test_max)), 4),
        "ood_p50": round(float(np.median(ood_test_max)), 4),
        "proxy_note": "CIFAR-10 non-fashion test images (500 val / 500 test)",
    },
    "text": {
        "tau_hard": round(float(tau_txt_hard), 4),
        "tau_soft": round(float(tau_txt_soft), 4),
        "test_auroc": round(txt_auroc, 4),
        "test_fpr95": round(txt_fpr95, 4),
        "id_p50": round(float(np.median(id_t_test_max)), 4),
        "ood_p50": round(float(np.median(ood_t_test_max)), 4),
    },
    "score_display": {
        "note": "Raw SigLIP cosines are never displayed as percentages; use sigmoid calibration per modality.",
        "img_center": round(float(np.median(ood_val_max) + np.median(id_val_max)) / 2.0, 4),
        "img_scale": 12.0,
        "txt_center": round(float(np.median(ood_t_val_max) + np.median(id_t_val_max)) / 2.0, 4),
        "txt_scale": 25.0,
    },
}
(DRIVE_OUT / "ood_calibration.json").write_text(json.dumps(ood_cal, indent=2), encoding="utf-8")
print(json.dumps(ood_cal, indent=2))
"""
        )
    )

    # Cell 9
    cells.append(md("## 9. CPU Hız, ONNX FP32/INT8 Kıyaslaması & Embedding Denkliği (`>0.999`)"))
    cells.append(
        code(
            """
import onnxruntime as ort

class FSImageEncoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, x):
        return F.normalize(self.m.encode_image(x), p=2, dim=-1)

fs_cpu = fs_model.to("cpu").eval()
img_enc = FSImageEncoder(fs_cpu).eval()

# Örnek 50 test görseli
bench_ids = val_meta["id"].iloc[:50].tolist()
bench_tensors = []
for iid in bench_ids:
    with Image.open(WEBP_DIR / f"{iid}.webp") as im:
        bench_tensors.append(fs_preprocess(im.convert("RGB")))
bench_batch = torch.stack(bench_tensors)

# PyTorch CPU Referans
with torch.inference_mode():
    pt_ref = img_enc(bench_batch).numpy()
pt_lats = []
with torch.inference_mode():
    for i in range(5):
        _ = img_enc(bench_batch[i:i + 1])
    for i in range(25):
        t0 = time.perf_counter()
        _ = img_enc(bench_batch[i:i + 1])
        pt_lats.append((time.perf_counter() - t0) * 1000.0)
pt_p50, pt_p95 = float(np.percentile(pt_lats, 50)), float(np.percentile(pt_lats, 95))

onnx_results = {
    "pytorch_cpu": {"p50_ms": round(pt_p50, 1), "p95_ms": round(pt_p95, 1), "min_cos_vs_pt": 1.0, "mean_cos_vs_pt": 1.0, "size_mb": None}
}

onnx_fp32_path = WORK_DIR / "fashionsiglip_vision_fp32.onnx"
onnx_int8_path = WORK_DIR / "fashionsiglip_vision_int8.onnx"

try:
    dummy = bench_batch[:1]
    torch.onnx.export(
        img_enc, dummy, str(onnx_fp32_path),
        input_names=["pixel_values"], output_names=["embedding"],
        dynamic_axes={"pixel_values": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    fp32_mb = onnx_fp32_path.stat().st_size / 1e6

    for n_thr in [1, 2, 4]:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = n_thr
        sess = ort.InferenceSession(str(onnx_fp32_path), sess_options=opts, providers=["CPUExecutionProvider"])
        out_all = sess.run(None, {"pixel_values": bench_batch.numpy()})[0]
        cos = np.sum(out_all * pt_ref, axis=1)
        for i in range(3):
            sess.run(None, {"pixel_values": bench_batch[i:i + 1].numpy()})
        lats = []
        for i in range(25):
            t0 = time.perf_counter()
            sess.run(None, {"pixel_values": bench_batch[i:i + 1].numpy()})
            lats.append((time.perf_counter() - t0) * 1000.0)
        onnx_results[f"onnx_fp32_t{n_thr}"] = {
            "p50_ms": round(float(np.percentile(lats, 50)), 1),
            "p95_ms": round(float(np.percentile(lats, 95)), 1),
            "min_cos_vs_pt": round(float(cos.min()), 6),
            "mean_cos_vs_pt": round(float(cos.mean()), 6),
            "size_mb": round(fp32_mb, 1),
        }

    # INT8 Dinamik Nicemleme (hata verirse temiz yakala)
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(str(onnx_fp32_path), str(onnx_int8_path), weight_type=QuantType.QInt8)
        int8_mb = onnx_int8_path.stat().st_size / 1e6
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 2
        sess8 = ort.InferenceSession(str(onnx_int8_path), sess_options=opts, providers=["CPUExecutionProvider"])
        out8 = sess8.run(None, {"pixel_values": bench_batch.numpy()})[0]
        cos8 = np.sum(out8 * pt_ref, axis=1)
        lats8 = []
        for i in range(25):
            t0 = time.perf_counter()
            sess8.run(None, {"pixel_values": bench_batch[i:i + 1].numpy()})
            lats8.append((time.perf_counter() - t0) * 1000.0)
        onnx_results["onnx_int8_t2"] = {
            "p50_ms": round(float(np.percentile(lats8, 50)), 1),
            "p95_ms": round(float(np.percentile(lats8, 95)), 1),
            "min_cos_vs_pt": round(float(cos8.min()), 6),
            "mean_cos_vs_pt": round(float(cos8.mean()), 6),
            "size_mb": round(int8_mb, 1),
        }
    except Exception as e:
        onnx_results["onnx_int8_error"] = str(e)

except Exception as e:
    onnx_results["onnx_export_error"] = str(e)

# Kazanan runtime (denklik > 0.999 şartı ile en düşük p95 ms)
winner = "pytorch_cpu"
best_p95 = pt_p95
for k, v in onnx_results.items():
    if isinstance(v, dict) and v.get("mean_cos_vs_pt", 0.0) > 0.999 and v["p95_ms"] < best_p95:
        best_p95 = v["p95_ms"]
        winner = k

pareto = {
    "winner_runtime": winner,
    "runtime_benchmarks": onnx_results,
    "models_pareto": [
        {"model": "ResNet-18", "params_m": 11.7, "dim": 512, "graded_NDCG@10": i2i_test["resnet18"]["graded_NDCG@10"], "fine_mAP@10": i2i_test["resnet18"]["fine_mAP@10"]},
        {"model": "DINOv2 ViT-S/14", "params_m": 22.1, "dim": 384, "graded_NDCG@10": i2i_test["dinov2_vits14"]["graded_NDCG@10"], "fine_mAP@10": i2i_test["dinov2_vits14"]["fine_mAP@10"]},
        {"model": "SigLIP-2 Base", "params_m": 86.0, "dim": 768, "graded_NDCG@10": i2i_test["siglip2"]["graded_NDCG@10"], "fine_mAP@10": i2i_test["siglip2"]["fine_mAP@10"]},
        {"model": "Marqo-FashionSigLIP", "params_m": 86.0, "dim": 768, "graded_NDCG@10": i2i_test["fashionsiglip"]["graded_NDCG@10"], "fine_mAP@10": i2i_test["fashionsiglip"]["fine_mAP@10"]},
        {"model": f"Hybrid (DINO+FS, {hybrid_decision})", "params_m": 108.1, "dim": 1152, "graded_NDCG@10": i2i_test["hybrid_dino_fs"]["graded_NDCG@10"], "fine_mAP@10": i2i_test["hybrid_dino_fs"]["fine_mAP@10"]},
    ],
}
(DRIVE_OUT / "pareto_benchmark.json").write_text(json.dumps(pareto, indent=2), encoding="utf-8")
if onnx_fp32_path.exists() and winner.startswith("onnx_fp32"):
    shutil.copy2(onnx_fp32_path, DRIVE_OUT / "fashionsiglip_vision_fp32.onnx")
elif onnx_int8_path.exists() and winner.startswith("onnx_int8"):
    shutil.copy2(onnx_int8_path, DRIVE_OUT / "fashionsiglip_vision_int8.onnx")

print(f"Kazanan CPU runtime: {winner}")
print(pd.DataFrame({k: v for k, v in onnx_results.items() if isinstance(v, dict)}).T.to_string())
"""
        )
    )

    # Cell 10
    cells.append(md("## 10. Hata Analizi & `darrige.tech` 1. Sekme Statik Demo Paketi"))
    cells.append(
        code(
            """
# Her sorgu için top-5 getir
def top5_for(q_emb, g_emb):
    sims = q_emb @ g_emb.T
    idx = np.argsort(-sims, axis=1)[:, :5]
    scr = np.take_along_axis(sims, idx, axis=1)
    return idx, scr

r_idx, r_scr = top5_for(emb_resnet[test_mask], emb_resnet[gal_mask])
d_idx, d_scr = top5_for(emb_dino[test_mask], emb_dino[gal_mask])
s_idx, s_scr = top5_for(emb_siglip2[test_mask], emb_siglip2[gal_mask])
f_idx, f_scr = top5_for(emb_fs[test_mask], emb_fs[gal_mask])

gal_art = gal_meta["articleType"].to_numpy()
test_art = test_meta["articleType"].to_numpy()

# ResNet'in hata yapıp FashionSigLIP'in bildiği örnekleri bul
failure_cases = []
demo_q_indices = []
for i in range(len(test_meta)):
    qa = test_art[i]
    r_ok = bool(gal_art[r_idx[i, 0]] == qa)
    d_ok = bool(gal_art[d_idx[i, 0]] == qa)
    f_ok = bool(gal_art[f_idx[i, 0]] == qa)
    if (not r_ok) and f_ok and len(failure_cases) < 10:
        failure_cases.append({
            "query_id": str(test_meta.iloc[i]["id"]),
            "query_title": str(test_meta.iloc[i]["productDisplayName"]),
            "articleType": qa,
            "baseColour": str(test_meta.iloc[i]["baseColour"]),
            "resnet_top1": str(gal_meta.iloc[r_idx[i, 0]]["articleType"]),
            "dinov2_top1": str(gal_meta.iloc[d_idx[i, 0]]["articleType"]),
            "fashionsiglip_top1": str(gal_meta.iloc[f_idx[i, 0]]["articleType"]),
            "dinov2_ok": d_ok,
        })
        if len(demo_q_indices) < 6:
            demo_q_indices.append(i)

# Çeşitli sınıflardan ek demo görsel sorguları (toplam 12 görsel sorgu)
seen_cls = {test_art[i] for i in demo_q_indices}
for i in range(len(test_meta)):
    if len(demo_q_indices) >= 12:
        break
    if test_art[i] not in seen_cls:
        demo_q_indices.append(i)
        seen_cls.add(test_art[i])

referenced_ids = set()
def pack_hits(idxs, scrs):
    hits = []
    for j, sc in zip(idxs, scrs):
        row = gal_meta.iloc[int(j)]
        iid = str(row["id"])
        referenced_ids.add(iid)
        hits.append({
            "id": iid,
            "articleType": str(row["articleType"]),
            "baseColour": str(row["baseColour"]),
            "gender": str(row["gender"]),
            "title": str(row["productDisplayName"]),
            "cosine": round(float(sc), 4),
        })
    return hits

tab1_image_queries = []
for i in demo_q_indices:
    row = test_meta.iloc[i]
    qid = str(row["id"])
    referenced_ids.add(qid)
    tab1_image_queries.append({
        "query_id": qid,
        "articleType": str(row["articleType"]),
        "baseColour": str(row["baseColour"]),
        "gender": str(row["gender"]),
        "title": str(row["productDisplayName"]),
        "results": {
            "resnet18": pack_hits(r_idx[i], r_scr[i]),
            "dinov2_vits14": pack_hits(d_idx[i], d_scr[i]),
            "siglip2": pack_hits(s_idx[i], s_scr[i]),
            "fashionsiglip": pack_hits(f_idx[i], f_scr[i]),
        },
    })

# 3 Metin -> Görsel küratörlü sorgu (toplam 15 sorgu)
tab1_text_queries = []
for ti in np.linspace(0, max(len(t2i_texts) - 1, 0), min(3, len(t2i_texts)), dtype=int):
    s_top, s_sc = top5_for(s2_t_embs[ti:ti + 1], emb_siglip2[gal_mask])
    f_top, f_sc = top5_for(fs_t_embs[ti:ti + 1], emb_fs[gal_mask])
    tab1_text_queries.append({
        "query_text": t2i_texts[int(ti)],
        "results": {
            "siglip2": pack_hits(s_top[0], s_sc[0]),
            "fashionsiglip": pack_hits(f_top[0], f_sc[0]),
        },
    })

demo_manifest = {
    "image_queries": tab1_image_queries,
    "text_queries": tab1_text_queries,
    "pareto": pareto,
    "ood_calibration": ood_cal,
}
(DRIVE_OUT / "tab1_demo_manifest.json").write_text(json.dumps(demo_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
(DRIVE_OUT / "failure_cases.json").write_text(json.dumps(failure_cases, indent=2, ensure_ascii=False), encoding="utf-8")

# Sadece Tab 1'de referans verilen 384x384 WebP'leri küçük bir arşive paketle
demo_tar = WORK_DIR / "tab1_demo_webp.tar"
with tarfile.open(demo_tar, "w") as tf:
    for iid in sorted(referenced_ids):
        p = WEBP_DIR / f"{iid}.webp"
        if p.exists():
            tf.add(p, arcname=f"{iid}.webp")
shutil.copy2(demo_tar, DRIVE_OUT / "tab1_demo_webp.tar")

summary = {
    "dataset": {
        "source": "paramaggarwal/fashion-product-images-dataset",
        "license_note": "Non-commercial academic/portfolio showcase (Myntra-sourced imagery).",
        "total_items": int(len(df_meta)),
        "split_counts": df_meta["split"].value_counts().to_dict(),
        "num_classes": int(df_meta["articleType"].nunique()),
    },
    "image_to_image_val": i2i_val,
    "image_to_image_test": i2i_test,
    "hybrid_decision": {"weight_fashionsiglip": best_w, "val_gain_ndcg": round(hybrid_gain, 4), "status": hybrid_decision},
    "text_to_image_test": t2i_results,
    "faiss_benchmark": faiss_bench,
    "ood_calibration": ood_cal,
    "pareto_winner_runtime": winner,
}
(DRIVE_OUT / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Tab 1 demo paketi hazır: {len(referenced_ids)} benzersiz WebP | {demo_tar.stat().st_size / 1e6:.2f} MB")
print(f"Hata analizi örnek sayısı: {len(failure_cases)}")
"""
        )
    )

    # Cell 11
    cells.append(md("## 11. Final Çıktı Doğrulama Özeti"))
    cells.append(
        code(
            """
print("=== Drive Çıktıları ===")
for p in sorted(DRIVE_OUT.iterdir()):
    if p.is_file():
        print(f"  {p.name:40s} {p.stat().st_size / 1e6:8.2f} MB")

print("\\n=== Görsel -> Görsel (Test) ===")
print(pd.DataFrame(i2i_test).T.round(4).to_string())

print("\\n=== Metin -> Görsel (Test) ===")
print(pd.DataFrame(t2i_results).T.round(4).to_string())

print(f"\\nHibrit Kararı: {hybrid_decision} (w_fs={best_w:.2f}, Val ΔNDCG={hybrid_gain:+.4f})")
print(f"Kazanan CPU Runtime: {winner}")
print(f"OOD AUROC (Test) -> Görsel: {ood_cal['image']['test_auroc']:.4f} | Metin: {ood_cal['text']['test_auroc']:.4f}")
print("\\nTÜM ADIMLAR BAŞARIYLA TAMAMLANDI.")
"""
        )
    )

    return cells


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = build_cells()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    }

    code_count = 0
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            code_count += 1
            ast.parse(cell.source, filename=f"cell_{idx}")

    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NB_PATH.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)

    # JSON round-trip check
    data = json.loads(NB_PATH.read_text(encoding="utf-8"))
    print(f"OK: {NB_PATH} | cells={len(data['cells'])} | code_cells_ast_ok={code_count} | bytes={NB_PATH.stat().st_size}")


if __name__ == "__main__":
    main()
