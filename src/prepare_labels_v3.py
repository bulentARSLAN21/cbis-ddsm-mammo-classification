from pathlib import Path
import ast
import pandas as pd
from sklearn.model_selection import train_test_split

OUT = Path("data")
IMG_EXT = {".jpg", ".jpeg", ".png"}
MAX_SAMPLES = 8000

def find_dataset_root():
    roots = list(Path("data/raw").rglob("k_CBIS-DDSM"))
    if not roots:
        raise SystemExit("k_CBIS-DDSM bulunamadı. data/raw içine koyduğundan emin ol.")
    return roots[0]

def map_label(x):
    s = str(x).strip().lower()
    if "benign" in s:
        return 0
    if "malig" in s:
        return 1
    return None

def parse_candidates(v):
    if v is None:
        return []
    s = str(v).strip()
    if not s or s.lower() == "nan":
        return []
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("(") and s.endswith(")")):
        try:
            obj = ast.literal_eval(s)
            if isinstance(obj, (list, tuple)):
                return [str(x) for x in obj if str(x).strip()]
            if isinstance(obj, str):
                return [obj]
        except Exception:
            pass
    return [s]

def normalize(p: str) -> str:
    s = str(p).strip().strip('"').strip("'").replace("\\", "/").lstrip("./")
    low = s.lower()
    if low.startswith("k_cbis-ddsm/"):
        s = s[len("k_cbis-ddsm/"):]
        low = s.lower()
    key = "jpg_img/"
    if key in low:
        s = s[low.index(key):]  # jpg_img/...
    return s

def build_basename_map(jpg_root: Path):
    mp = {}
    files = 0
    for p in jpg_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            files += 1
            mp.setdefault(p.name.lower(), []).append(p)
    return mp, files

def pick_best_path_col(df: pd.DataFrame) -> str:
    # Öncelik: ROI -> crop -> full (ama mask ağırlıklıysa kolon değiştir)
    candidates = []
    for col in ["jpg_ROI_img_path", "jpg_crop_img_path", "jpg_fullMammo_img_path"]:
        if col in df.columns:
            candidates.append(col)

    # Ek: ROI içeren başka kolon varsa ekle (mask olmayan)
    for c in df.columns:
        cl = c.lower()
        if "roi" in cl and "mask" not in cl and c not in candidates:
            candidates.insert(0, c)

    if not candidates:
        raise SystemExit("jpg_*_path kolonları bulunamadı.")

    # “mask” oranı düşük olanı seç
    for c in candidates:
        sample = df[c].dropna().astype(str).head(50).str.lower()
        if sample.empty:
            continue
        mask_ratio = (sample.str.contains("mask")).mean()
        # %50’den fazlası mask ise bu kolonu geç
        if mask_ratio < 0.50:
            return c

    # hepsi mask gibi görünüyorsa ilkini döndür
    return candidates[0]

def resolve_candidate(cand: str, dataset_root: Path, jpg_root: Path, basename_map: dict):
    s = normalize(cand)
    # mask’leri ele
    if "mask" in s.lower():
        return None

    # 1) dataset_root'a göre tam yol
    p1 = dataset_root / s
    if p1.is_file() and p1.suffix.lower() in IMG_EXT:
        return p1

    # 2) jpg_root'a göre (s jpg_img/ ile başlamıyorsa)
    if not s.lower().startswith("jpg_img/"):
        p2 = jpg_root / s
        if p2.is_file() and p2.suffix.lower() in IMG_EXT:
            return p2

    # 3) sadece dosya adı geldiyse: SADECE tekil ise kullan (yoksa hepsi aynı dosyaya düşer)
    bn = Path(s).name.lower()
    hits = basename_map.get(bn, [])
    hits = [h for h in hits if "mask" not in h.name.lower()]
    if len(hits) == 1:
        return hits[0]

    return None

def build_df(csv_path: Path, lesion_type: str, dataset_root: Path, jpg_root: Path, basename_map: dict):
    df = pd.read_csv(csv_path)

    label_col = next((c for c in df.columns if c.lower() == "pathology"), None)
    if label_col is None:
        raise SystemExit(f"{csv_path.name}: pathology kolonu yok.")

    path_col = pick_best_path_col(df)

    rows = []
    misses = []
    for _, r in df.iterrows():
        y = map_label(r[label_col])
        if y is None:
            continue

        fp = None
        for cand in parse_candidates(r[path_col]):
            fp = resolve_candidate(cand, dataset_root, jpg_root, basename_map)
            if fp is not None:
                break

        if fp is None:
            if len(misses) < 5:
                misses.append(str(r[path_col]))
            continue

        rows.append({"path": fp.as_posix(), "label": y, "type": lesion_type})

    out = pd.DataFrame(rows)
    print(f"{csv_path.name} | chosen_col='{path_col}' | bulunan={len(out)} | nunique(path)={out['path'].nunique() if not out.empty else 0}")
    if misses:
        print("Örnek eşleşmeyen path (ilk 5):")
        for m in misses:
            print("  -", m)
    return out

def main():
    dataset_root = find_dataset_root()
    jpg_root = dataset_root / "jpg_img"
    if not jpg_root.exists():
        raise SystemExit(f"jpg_img yok: {jpg_root.resolve()}")

    basename_map, nfiles = build_basename_map(jpg_root)
    print("Dataset root:", dataset_root.resolve())
    print("jpg_img dosya sayısı:", nfiles)

    mass_csv = dataset_root / "mass_case(with_jpg_img).csv"
    calc_csv = dataset_root / "calc_case(with_jpg_img).csv"

    df_mass = build_df(mass_csv, "mass", dataset_root, jpg_root, basename_map)
    df_calc = build_df(calc_csv, "calc", dataset_root, jpg_root, basename_map)

    df_all = pd.concat([df_mass, df_calc], ignore_index=True)
    print("\nConcat:", len(df_all), "nunique(path):", df_all["path"].nunique())

    df = df_all.drop_duplicates(subset=["path"])
    print("Dedup:", len(df), "nunique(path):", df["path"].nunique())

    if len(df) < 100:
        raise SystemExit("Toplanan örnek hâlâ az. Yukarıdaki 'eşleşmeyen path' örneklerini gönder.")

    if len(df) > MAX_SAMPLES:
        df = df.sample(MAX_SAMPLES, random_state=42).reset_index(drop=True)

    strat = df["label"] if df["label"].value_counts().min() >= 2 else None
    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42, stratify=strat)
    strat2 = temp_df["label"] if temp_df["label"].value_counts().min() >= 2 else None
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=strat2)

    OUT.mkdir(exist_ok=True)
    train_df.to_csv(OUT / "train_labels.csv", index=False)
    val_df.to_csv(OUT / "val_labels.csv", index=False)
    test_df.to_csv(OUT / "test_labels.csv", index=False)

    print("\n✅ CSV üretildi")
    print("Toplam:", len(df))
    print("Train:", len(train_df), "Val:", len(val_df), "Test:", len(test_df))
    print("Train dağılımı:\n", train_df["label"].value_counts())

if __name__ == "__main__":
    main()
