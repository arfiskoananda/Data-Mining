#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Praktikum 8 — Data Mining Komprehensif
Advanced Data Cleaning -> K-Means (Elbow) -> Apriori & FP-Growth -> Prediksi IPK & Lama Studi

"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
TAMPIL = os.environ.get("TAMPIL") == "1"   # default mati, sesuai aturan tugas
if not TAMPIL:
    matplotlib.use("Agg")  # backend non-interaktif: grafik hanya disimpan, tidak ditampilkan
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

SEED = 42                      # seed tetap agar hasil dapat direproduksi
np.random.seed(SEED)
HASIL = "hasil"
BUKA_OTOMATIS = True
os.makedirs(HASIL, exist_ok=True)
sns.set_theme(style="whitegrid")

# Kolom numerik data (dipakai di beberapa tahap)
KOLOM_NUMERIK = [
    "semester", "umur", "jam_belajar_per_hari", "jam_sosmed_per_hari",
    "jam_tidur_mlm", "jam_olahraga_minggu", "pct_kehadiran", "jml_tugas_smt",
    "jml_praktikum_smt", "kegiatan_organisasi", "akses_lms_minggu",
    "stress_level", "ipk_smt_lalu", "ipk", "lama_studi_tahun",
]
TARGET = ["ipk", "lama_studi_tahun"]
# Fitur perilaku untuk K-Means (tanpa target, tanpa status, tanpa identitas umur/semester)
FITUR_KLASTER = [
    "jam_belajar_per_hari", "jam_sosmed_per_hari", "jam_tidur_mlm",
    "jam_olahraga_minggu", "pct_kehadiran", "jml_tugas_smt",
    "jml_praktikum_smt", "kegiatan_organisasi", "akses_lms_minggu",
    "stress_level",
]
# Fitur untuk prediksi: semua kolom numerik bersih selain target
FITUR_PREDIKSI = [k for k in KOLOM_NUMERIK if k not in TARGET]

# Batas nilai yang masuk akal (di luar batas = absurd -> dijadikan NaN)
BATAS_WAJAR = {
    "semester": (1, 14),
    "umur": (15, 60),
    "jam_belajar_per_hari": (0, 16),
    "jam_sosmed_per_hari": (0, 18),
    "jam_tidur_mlm": (2, 14),
    "jam_olahraga_minggu": (0, 30),
    "pct_kehadiran": (0, 100),
    "jml_tugas_smt": (0, 60),
    "jml_praktikum_smt": (0, 30),
    "kegiatan_organisasi": (0, 15),
    "akses_lms_minggu": (0, 100),
    "stress_level": (1, 10),
    "ipk_smt_lalu": (0, 4),
    "ipk": (0, 4),
    "lama_studi_tahun": (0.5, 10),
}

LAPORAN = {}   # menampung angka-angka penting untuk laporan_kesimpulan.txt


def simpan(fig, nama):
    """Simpan figure ke folder hasil lalu tutup agar memori tidak menumpuk."""
    fig.tight_layout()
    path = os.path.join(HASIL, nama)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    if TAMPIL:
        plt.show()
    plt.close(fig)
    if BUKA_OTOMATIS and nama.endswith(".png") and os.name == "nt":
        os.startfile(os.path.abspath(path))   # buka di aplikasi Foto bawaan Windows
    print(f"[simpan] {HASIL}/{nama}")

# =====================================================================
# TAHAP 1: ADVANCED DATA CLEANING
# =====================================================================
def cleaning(df):
    print("\n" + "=" * 70 + "\nTAHAP 1: ADVANCED DATA CLEANING\n" + "=" * 70)

    # ---- 4.1 Eksplorasi awal -------------------------------------------
    # Tujuan: mengenal kondisi data mentah sebelum diubah apa pun.
    print("\n[4.1] Eksplorasi awal")
    print("Shape   :", df.shape)
    print("Kolom   :", list(df.columns))
    print("Dtypes  :\n", df.dtypes.to_string())
    print("Contoh 10 baris:\n", df.head(10).to_string())
    kolom_hist = ["jam_belajar_per_hari", "jam_sosmed_per_hari", "jam_tidur_mlm",
                  "pct_kehadiran", "ipk", "lama_studi_tahun"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, k in zip(axes.ravel(), kolom_hist):
        ax.hist(pd.to_numeric(df[k], errors="coerce").dropna(), bins=50, color="#4c72b0")
        ax.set_title(f"{k} (data mentah)")
    fig.suptitle("T01 - Eksplorasi awal: histogram data kotor (perhatikan nilai ekstrem)")
    simpan(fig, "T01_eksplorasi.png")

    # ---- 4.2 Analisis missing ------------------------------------------
    # Tujuan: tahu kolom mana yang bolong; kolom yang hampir kosong tidak berguna.
    print("\n[4.2] Analisis missing")
    miss = pd.DataFrame({"jumlah_nan": df.isna().sum(),
                         "persen_nan": (df.isna().mean() * 100).round(2)})
    print(miss.to_string())
    fig, ax = plt.subplots(figsize=(10, 6))
    miss["persen_nan"].sort_values().plot.barh(ax=ax, color="#dd8452")
    ax.axvline(90, color="red", ls="--", label="ambang drop 90%")
    ax.set_xlabel("Persentase NaN (%)")
    ax.set_title("T02 - Missing value per kolom")
    ax.legend()
    simpan(fig, "T02_missing.png")
    kolom_drop = miss.index[miss["persen_nan"] > 90].tolist()
    print("Kolom di-DROP (>90% kosong):", kolom_drop)
    df = df.drop(columns=kolom_drop)

    # ---- 4.3 Duplikat --------------------------------------------------
    # Tujuan: satu mahasiswa tidak boleh terhitung dua kali.
    print("\n[4.3] Duplikat")
    n0 = len(df)
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Baris sebelum: {n0} | duplikat penuh: {n_dup} | sesudah: {len(df)}")
    LAPORAN["dup_penuh"] = n_dup

    # ---- 4.4 Standardisasi label kategorikal ---------------------------
    # Tujuan: "SI", "Teknik Info", "manajemen" dsb. harus menjadi satu label baku.
    print("\n[4.4] Standardisasi label kategorikal")
    peta_prodi = {
        "teknik info": "Teknik Informatika", "teknik informatika": "Teknik Informatika",
        "si": "Sistem Informasi", "sistem informasi": "Sistem Informasi",
        "manajemen": "Manajemen", "akuntansi": "Akuntansi",
        "teknik sipil": "Teknik Sipil", "teknik elektro": "Teknik Elektro",
    }
    df["prodi"] = (df["prodi"].astype(str).str.strip().str.lower()
                   .map(peta_prodi).fillna(df["prodi"].astype(str).str.strip()))
    peta_gender = {"laki-laki": "Laki-laki", "pria": "Laki-laki", "l": "Laki-laki",
                   "perempuan": "Perempuan", "wanita": "Perempuan", "p": "Perempuan"}
    g = df["gender"].astype(str).str.strip().str.lower()
    df["gender"] = g.map(peta_gender).fillna(df["gender"].astype(str).str.strip())
    df["status"] = df["status"].astype(str).str.strip()
    print("Prodi :", df["prodi"].value_counts().to_dict())
    print("Gender:", df["gender"].value_counts().to_dict())
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.countplot(data=df, y="prodi", order=df["prodi"].value_counts().index, ax=ax, color="#55a868")
    ax.set_title("T03 - Distribusi program studi (setelah standardisasi)")
    simpan(fig, "T03_prodi.png")

    # Duplikat tersembunyi: baris yang sama persis hanya berbeda penulisan label,
    # baru terlihat setelah label dirapikan, jadi dicek ulang di sini.
    n1 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    dup_id = int(df["id_mahasiswa"].duplicated().sum())
    df = df.drop_duplicates(subset="id_mahasiswa", keep="first").reset_index(drop=True)
    print(f"Duplikat tersembunyi pasca-label: {n1 - (len(df) + dup_id)} | "
          f"ID ganda dibuang (simpan yang pertama): {dup_id} | sisa baris: {len(df)}")

    # ---- 4.5 Koreksi tipe data -----------------------------------------
    # Tujuan: placeholder seperti "?" atau "+9" membuat kolom terbaca string.
    print("\n[4.5] Koreksi tipe data")
    for k in KOLOM_NUMERIK:
        if df[k].dtype == object or str(df[k].dtype).startswith("str"):
            bad = (pd.to_numeric(df[k], errors="coerce").isna() & df[k].notna()).sum()
            print(f"  {k}: {bad} nilai non-numerik (mis. '?') -> NaN")
        df[k] = pd.to_numeric(df[k], errors="coerce")
    print(df[KOLOM_NUMERIK].dtypes.to_string())

    # ---- 4.6 Outlier ---------------------------------------------------
    # Tujuan: bedakan outlier statistik (IQR) dari nilai mustahil (absurd).
    # Nilai absurd -> NaN (baris tidak dibuang agar data tidak menyusut).
    print("\n[4.6] Outlier")
    baris = []
    for k in KOLOM_NUMERIK:
        q1, q3 = df[k].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_iqr = int(((df[k] < lo) | (df[k] > hi)).sum())
        b_lo, b_hi = BATAS_WAJAR[k]
        n_absurd = int(((df[k] < b_lo) | (df[k] > b_hi)).sum())
        baris.append([k, round(lo, 2), round(hi, 2), n_iqr, b_lo, b_hi, n_absurd])
    tab_out = pd.DataFrame(baris, columns=["kolom", "batas_bawah_IQR", "batas_atas_IQR",
                                           "n_outlier_IQR", "min_wajar", "maks_wajar", "n_absurd"])
    print(tab_out.to_string(index=False))
    tab_out.to_csv(os.path.join(HASIL, "T04_ringkasan_outlier.csv"), index=False)

    kolom_box = ["jam_belajar_per_hari", "jam_sosmed_per_hari", "jam_tidur_mlm",
                 "pct_kehadiran", "ipk", "lama_studi_tahun"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, k in zip(axes.ravel(), kolom_box):
        sns.boxplot(y=df[k], ax=ax, color="#8172b3")
        ax.set_title(f"{k} (sebelum penanganan)")
    fig.suptitle("T04 - Boxplot sebelum penanganan outlier")
    simpan(fig, "T04_boxplot.png")

    for k in KOLOM_NUMERIK:
        b_lo, b_hi = BATAS_WAJAR[k]
        df.loc[(df[k] < b_lo) | (df[k] > b_hi), k] = np.nan
    print("Nilai absurd sudah diubah menjadi NaN.")

    # ---- 4.7 Imputasi --------------------------------------------------
    # Tujuan: median (kebal outlier) untuk numerik, modus untuk kategorikal.
    print("\n[4.7] Imputasi")
    print("NaN sebelum imputasi:", int(df.isna().sum().sum()))
    for k in KOLOM_NUMERIK:
        df[k] = df[k].fillna(df[k].median())
    for k in ["gender", "prodi", "status"]:
        df[k] = df[k].fillna(df[k].mode()[0])
    # Kolom diskret dibulatkan kembali agar tetap bilangan bulat
    for k in ["semester", "umur", "stress_level", "akses_lms_minggu",
              "jml_tugas_smt", "jml_praktikum_smt", "kegiatan_organisasi"]:
        df[k] = df[k].round().astype(int)
    print("NaN tersisa:", int(df.isna().sum().sum()))

    # ---- 4.8 Validasi & korelasi ---------------------------------------
    print("\n[4.8] Validasi & korelasi")
    print("Shape bersih :", df.shape)
    print("Missing      :", int(df.isna().sum().sum()))
    print("Duplikat     :", int(df.duplicated().sum()))
    print(df[KOLOM_NUMERIK].describe().T.round(2).to_string())
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(df[KOLOM_NUMERIK].corr(), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title("T05 - Korelasi variabel numerik (data bersih)")
    simpan(fig, "T05_korelasi.png")
    df.to_csv(os.path.join(HASIL, "T06_data_bersih.csv"), index=False)
    print("   [simpan] hasil/T06_data_bersih.csv")
    LAPORAN["shape_bersih"] = df.shape
    LAPORAN["korelasi"] = df[KOLOM_NUMERIK].corr()
    return df


# =====================================================================
# TAHAP 2: K-MEANS + ELBOW
# =====================================================================
def _titik_siku(ks, wcss):
    """Titik siku = titik kurva WCSS dengan jarak terjauh dari garis lurus
    yang menghubungkan titik pertama dan terakhir (metode 'kneedle' sederhana)."""
    x = np.array(ks, float)
    y = np.array(wcss, float)
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min())
    jarak = np.abs(yn + xn - 1) / np.sqrt(2)   # garis dari (0,1) ke (1,0)
    return int(x[np.argmax(jarak)])


def clustering(df):
    print("\n" + "=" * 70 + "\nTAHAP 2: K-MEANS + ELBOW\n" + "=" * 70)
    # Standardisasi wajib: K-Means berbasis jarak, skala besar (mis. kehadiran 0-100)
    # akan mendominasi skala kecil (mis. stres 1-10) jika tidak disamakan.
    X = StandardScaler().fit_transform(df[FITUR_KLASTER])

    ks = list(range(2, 11))
    wcss, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        wcss.append(km.inertia_)
        # silhouette dihitung pada sampel 10.000 titik agar cepat (seed tetap)
        sil.append(silhouette_score(X, km.labels_, sample_size=10000, random_state=SEED))
        print(f"  k={k:2d} | WCSS={km.inertia_:,.0f} | silhouette={sil[-1]:.4f}")

    k_siku = _titik_siku(ks, wcss)
    k_sil = ks[int(np.argmax(sil))]
    # Keputusan: pakai titik siku sebagai k utama (struktur klaster yang paling
    # "murah" secara WCSS). Silhouette dipakai sebagai pembanding/penjelas.
    k_opt = k_siku
    print(f"Titik siku elbow = {k_siku} | silhouette terbaik di k = {k_sil} | k dipilih = {k_opt}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(ks, wcss, "o-", color="#4c72b0")
    axes[0].axvline(k_opt, color="red", ls="--", label=f"k terpilih = {k_opt}")
    axes[0].set_xlabel("Jumlah klaster (k)"); axes[0].set_ylabel("WCSS (inertia)")
    axes[0].set_title("Metode Elbow"); axes[0].legend()
    axes[1].plot(ks, sil, "s-", color="#55a868")
    axes[1].axvline(k_opt, color="red", ls="--")
    axes[1].set_xlabel("Jumlah klaster (k)"); axes[1].set_ylabel("Silhouette score")
    axes[1].set_title("Silhouette vs k")
    fig.suptitle("T07 - Penentuan jumlah klaster")
    simpan(fig, "T07_elbow.png")

    km = KMeans(n_clusters=k_opt, n_init=10, random_state=SEED).fit(X)
    df = df.copy()
    df["klaster"] = km.labels_
    print("Ukuran klaster:", df["klaster"].value_counts().sort_index().to_dict())

    # Visualisasi 2D dengan PCA (hanya untuk tampilan; klaster dibuat di ruang asli)
    pca = PCA(n_components=2, random_state=SEED)
    P = pca.fit_transform(X)
    idx = np.random.RandomState(SEED).choice(len(df), size=min(8000, len(df)), replace=False)
    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(P[idx, 0], P[idx, 1], c=df["klaster"].values[idx], cmap="tab10", s=8, alpha=0.6)
    ax.legend(*sc.legend_elements(), title="Klaster")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title(f"T08 - Sebaran klaster K-Means (k={k_opt}) pada PCA 2D")
    simpan(fig, "T08_klaster.png")

    profil = df.groupby("klaster")[FITUR_KLASTER + ["ipk", "lama_studi_tahun"]].mean().round(2)
    profil.insert(0, "jumlah_mhs", df["klaster"].value_counts().sort_index())
    print(profil.T.to_string())
    profil.to_csv(os.path.join(HASIL, "T09_profil_klaster.csv"))
    print("   [simpan] hasil/T09_profil_klaster.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=df, x="klaster", y="ipk", ax=axes[0], palette="tab10", hue="klaster", legend=False)
    axes[0].set_title("IPK per klaster")
    sns.boxplot(data=df, x="klaster", y="lama_studi_tahun", ax=axes[1], palette="tab10", hue="klaster", legend=False)
    axes[1].set_title("Lama studi (tahun) per klaster")
    fig.suptitle("T10 - IPK dan lama studi per klaster")
    simpan(fig, "T10_klaster_ipk.png")

    LAPORAN.update(k_opt=k_opt, k_siku=k_siku, k_sil=k_sil, sil_opt=sil[ks.index(k_opt)],
                   profil=profil)
    return df


# =====================================================================
# TAHAP 3: APRIORI & FP-GROWTH
# =====================================================================
def _diskritisasi(seri, label):
    """Bagi menjadi 3 kelompok sama besar (tertil). rank(method='first')
    dipakai agar nilai yang kembar tidak membuat batas bin bertabrakan."""
    return pd.qcut(seri.rank(method="first"), q=3, labels=label)


def _hitung_rules(frequent, n_transaksi):
    """association_rules dengan kompatibilitas antar versi mlxtend."""
    try:
        r = association_rules(frequent, num_itemsets=n_transaksi, metric="lift", min_threshold=1.0)
    except TypeError:  # versi mlxtend lama tidak punya argumen num_itemsets
        r = association_rules(frequent, metric="lift", min_threshold=1.0)
    return r[r["confidence"] >= 0.55].sort_values("lift", ascending=False).reset_index(drop=True)


def _rapikan_rules(rules):
    out = rules.copy()
    out["antecedents"] = out["antecedents"].apply(lambda s: " & ".join(sorted(s)))
    out["consequents"] = out["consequents"].apply(lambda s: " & ".join(sorted(s)))
    return out[["antecedents", "consequents", "support", "confidence", "lift"]]


def asosiasi(df):
    print("\n" + "=" * 70 + "\nTAHAP 3: APRIORI & FP-GROWTH\n" + "=" * 70)
    # 1. Diskritisasi numerik -> kategori supaya bisa menjadi itemset
    rl, rs, rt = ["Rendah", "Sedang", "Tinggi"], ["Rendah", "Sedang", "Tinggi"], ["Rendah", "Sedang", "Tinggi"]
    kat = pd.DataFrame({
        "belajar=": _diskritisasi(df["jam_belajar_per_hari"], rl),
        "sosmed=": _diskritisasi(df["jam_sosmed_per_hari"], rs),
        "tidur=": _diskritisasi(df["jam_tidur_mlm"], rt),
        "olahraga=": _diskritisasi(df["jam_olahraga_minggu"], rl),
        "hadir=": _diskritisasi(df["pct_kehadiran"], rl),
        "lms=": _diskritisasi(df["akses_lms_minggu"], rl),
        "stres=": _diskritisasi(df["stress_level"], rl),
        "ipklalu=": _diskritisasi(df["ipk_smt_lalu"], rl),
        "ipk=": _diskritisasi(df["ipk"], rl),
        "lamastudi=": pd.qcut(df["lama_studi_tahun"].rank(method="first"), q=3,
                              labels=["Cepat", "Normal", "Lama"]),
        "status=": df["status"].str.replace(" ", ""),
    }).astype(str)

    # 2. Transaksi one-hot Boolean; prefix berakhiran "=" agar rule terbaca: belajar=Tinggi
    onehot = pd.concat([pd.get_dummies(kat[c], prefix=c, prefix_sep="") for c in kat.columns], axis=1)
    onehot = onehot.astype(bool)
    print("Matriks transaksi:", onehot.shape, "(baris=mahasiswa, kolom=item)")

    MIN_SUP, MIN_CONF = 0.10, 0.55

    # 3. Apriori
    freq_a = apriori(onehot, min_support=MIN_SUP, use_colnames=True)
    rules_a = _hitung_rules(freq_a, len(onehot))
    # 4. FP-Growth (ambang sama)
    freq_f = fpgrowth(onehot, min_support=MIN_SUP, use_colnames=True)
    rules_f = _hitung_rules(freq_f, len(onehot))

    # 5. Perbandingan
    set_a = {(frozenset(i), round(s, 6)) for i, s in zip(freq_a["itemsets"], freq_a["support"])}
    set_f = {(frozenset(i), round(s, 6)) for i, s in zip(freq_f["itemsets"], freq_f["support"])}
    itemset_sama = set_a == set_f
    kunci = lambda r: {(frozenset(a), frozenset(c)) for a, c in zip(r["antecedents"], r["consequents"])}
    rule_sama = kunci(rules_a) == kunci(rules_f)
    print(f"Apriori   : {len(freq_a)} itemset, {len(rules_a)} aturan (lift>=1.0, conf>={MIN_CONF})")
    print(f"FP-Growth : {len(freq_f)} itemset, {len(rules_f)} aturan")
    print("Itemset identik?", itemset_sama, "| Aturan identik?", rule_sama)
    print("Catatan: keduanya mencari itemset frequent yang SAMA (hasil identik); beda hanya "
          "pada algoritma/kecepatan (FP-Growth memakai FP-tree, tanpa generate kandidat berulang).")

    # 6. Simpan 30 aturan terbaik (urut lift)
    top_a = _rapikan_rules(rules_a).head(30)
    top_f = _rapikan_rules(rules_f).head(30)
    top_a.to_csv(os.path.join(HASIL, "T11_rules_apriori.csv"), index=False)
    top_f.to_csv(os.path.join(HASIL, "T11_rules_fpgrowth.csv"), index=False)
    print("   [simpan] hasil/T11_rules_apriori.csv & T11_rules_fpgrowth.csv")
    print(top_a.head(10).round(3).to_string())

    # 7. Grafik
    fig, ax = plt.subplots(figsize=(12, 7))
    t15 = top_a.head(15).iloc[::-1]
    lab = t15["antecedents"] + "  →  " + t15["consequents"]
    ax.barh(lab, t15["lift"], color="#4c72b0")
    ax.set_xlabel("Lift"); ax.set_title("T12 - Top-15 aturan asosiasi (Apriori) berdasarkan lift")
    ax.tick_params(axis="y", labelsize=7)
    simpan(fig, "T12_top_rules.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    for ax, r, nama in zip(axes, [rules_a, rules_f], ["Apriori", "FP-Growth"]):
        s = ax.scatter(r["support"], r["confidence"], c=r["lift"], cmap="viridis", s=25, alpha=0.8)
        ax.set_title(f"{nama} ({len(r)} aturan)")
        ax.set_xlabel("Support"); ax.set_ylabel("Confidence")
        fig.colorbar(s, ax=ax, label="Lift")
    fig.suptitle("T13 - Support–Confidence–Lift: Apriori vs FP-Growth")
    simpan(fig, "T13_support_conf.png")

    LAPORAN.update(n_item_a=len(freq_a), n_rule_a=len(rules_a), n_item_f=len(freq_f),
                   n_rule_f=len(rules_f), itemset_sama=itemset_sama, rule_sama=rule_sama,
                   top3=top_a.head(3))
    return rules_a


# =====================================================================
# TAHAP 4: PREDIKSI
# =====================================================================
def prediksi(df):
    print("\n" + "=" * 70 + "\nTAHAP 4: PREDIKSI IPK & LAMA STUDI\n" + "=" * 70)
    X = df[FITUR_PREDIKSI]
    hasil, model_terlatih, imp_semua = {}, {}, {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig_imp, axes_imp = plt.subplots(1, 2, figsize=(14, 6))
    for i, tgt in enumerate(TARGET):
        y = df[tgt]
        # Split 70/30 dengan seed tetap
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, random_state=SEED)
        rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=SEED)
        rf.fit(Xtr, ytr)
        yp = rf.predict(Xte)
        mae = mean_absolute_error(yte, yp)
        rmse = float(np.sqrt(mean_squared_error(yte, yp)))
        r2 = r2_score(yte, yp)
        hasil[tgt] = dict(MAE=mae, RMSE=rmse, R2=r2)
        model_terlatih[tgt] = rf
        print(f"  {tgt:18s} | MAE={mae:.4f} | RMSE={rmse:.4f} | R2={r2:.4f}")

        ax = axes[i]
        ax.scatter(yte, yp, s=5, alpha=0.3, color="#4c72b0")
        lim = [min(yte.min(), yp.min()), max(yte.max(), yp.max())]
        ax.plot(lim, lim, "r--", label="prediksi ideal")
        ax.set_xlabel("Aktual"); ax.set_ylabel("Prediksi")
        ax.set_title(f"{tgt}  (R²={r2:.3f}, MAE={mae:.3f})"); ax.legend()

        imp = pd.Series(rf.feature_importances_, index=FITUR_PREDIKSI).sort_values()
        imp_semua[tgt] = imp.sort_values(ascending=False)
        imp.plot.barh(ax=axes_imp[i], color="#55a868")
        axes_imp[i].set_title(f"Feature importance - {tgt}")
    fig.suptitle("T14 - Aktual vs prediksi (data uji 30%)")
    simpan(fig, "T14_prediksi.png")
    fig_imp.suptitle("T15 - Feature importance Random Forest")
    simpan(fig_imp, "T15_feature_importance.png")

    imp_df = pd.DataFrame({"fitur": FITUR_PREDIKSI})
    for t in TARGET:
        imp_df[f"importance_{t}"] = imp_df["fitur"].map(imp_semua[t])
    imp_df = imp_df.sort_values("importance_ipk", ascending=False)
    imp_df.to_csv(os.path.join(HASIL, "T16_importance.csv"), index=False)
    print("   [simpan] hasil/T16_importance.csv")
    print(imp_df.round(4).to_string(index=False))
    LAPORAN.update(metrik=hasil, importance=imp_semua)
    return model_terlatih


def skenario(df, model):
    """BONUS: prediksi IPK & lama studi untuk beberapa profil perilaku."""
    print("\n" + "=" * 70 + "\nBONUS: PREDIKSI SKENARIO PERILAKU\n" + "=" * 70)
    dasar = df[FITUR_PREDIKSI].median()   # fitur yang tidak disebut = nilai median
    profil = {
        "Disiplin": dict(jam_belajar_per_hari=8, jam_sosmed_per_hari=1, jam_tidur_mlm=7,
                         pct_kehadiran=98, stress_level=4),
        "Candu sosmed": dict(jam_belajar_per_hari=2, jam_sosmed_per_hari=9, jam_tidur_mlm=5,
                             pct_kehadiran=62, stress_level=8),
        "Umum/rata-rata": {},
    }
    baris = []
    for nama, ubah in profil.items():
        x = dasar.copy()
        for k, v in ubah.items():
            x[k] = v
        x = pd.DataFrame([x])[FITUR_PREDIKSI]
        baris.append({"profil": nama,
                      "prediksi_ipk": round(float(model["ipk"].predict(x)[0]), 2),
                      "prediksi_lama_studi_tahun": round(float(model["lama_studi_tahun"].predict(x)[0]), 2)})
    hasil = pd.DataFrame(baris)
    print(hasil.to_string(index=False))
    hasil.to_csv(os.path.join(HASIL, "T17_prediksi_skenario.csv"), index=False)
    print("   [simpan] hasil/T17_prediksi_skenario.csv")
    LAPORAN["skenario"] = hasil


# =====================================================================
# TAHAP 6: FORECASTING FILE KEDUA (forecasting_mahasiswa.csv)
# =====================================================================
# File kedua TIDAK punya kolom ipk / lama studi / status, jadi tidak bisa dipakai
# untuk melatih model. Model dilatih dari data bersih file pertama, lalu dipakai
# memprediksi mahasiswa di file kedua. Karena nama & isi kolom kedua file berbeda,
# hanya kolom yang maknanya sama yang dipakai (dipetakan di bawah).
FITUR_FORECAST = ["semester", "jam_belajar_per_hari", "jam_sosmed_per_hari",
                  "jam_tidur_mlm", "pct_kehadiran"]
KANDIDAT_FILE_FORECAST = ["forecasting_mahasiswa.csv", "forcasting_mahasiswa.csv"]


def _cari_file_forecast():
    """Cari file kedua di folder kerja & folder skrip (dua variasi ejaan nama)."""
    folder = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
    for d in folder:
        for nm in KANDIDAT_FILE_FORECAST:
            p = os.path.join(d, nm)
            if os.path.exists(p):
                return p
    return None


def _petakan_fitur_forecast(f):
    """Ubah kolom file kedua menjadi kolom yang sama dengan data latih."""
    x = pd.DataFrame(index=f.index)
    x["semester"] = pd.to_numeric(f["semester"], errors="coerce")
    # file kedua: jam belajar per MINGGU -> data latih: per HARI (bagi 7)
    x["jam_belajar_per_hari"] = pd.to_numeric(f["studi_jam_per_minggu"], errors="coerce") / 7.0
    x["jam_sosmed_per_hari"] = pd.to_numeric(f["jam_sosmed_per_hari"], errors="coerce")
    x["jam_tidur_mlm"] = pd.to_numeric(f["jam_tidur_per_malam"], errors="coerce")
    x["pct_kehadiran"] = pd.to_numeric(f["tingkat_kehadiran_persen"], errors="coerce")
    return x


def forecasting(df, path_forecast=None):
    print("\n" + "=" * 70 + "\nTAHAP 6: FORECASTING MAHASISWA (FILE KEDUA)\n" + "=" * 70)
    path = path_forecast or _cari_file_forecast()
    if path is None or not os.path.exists(path):
        print("File forecasting_mahasiswa.csv tidak ditemukan -> tahap forecasting dilewati.")
        print("Letakkan file di folder yang sama dengan skrip, atau jalankan:")
        print("   python praktikum_komprehensif.py perilaku_mahasiswa.csv forecasting_mahasiswa.csv")
        return None
    f = pd.read_csv(path)
    f.columns = [c.strip() for c in f.columns]
    f = f.loc[:, ~f.columns.str.startswith("Unnamed")]   # buang kolom kosong akibat koma di akhir header
    print(f"File: {path} | {f.shape[0]} baris x {f.shape[1]} kolom")

    # 6.1 Siapkan fitur: petakan, tandai nilai absurd -> NaN, isi median data latih
    X_baru = _petakan_fitur_forecast(f)
    for k in FITUR_FORECAST:
        lo, hi = BATAS_WAJAR[k]
        X_baru.loc[(X_baru[k] < lo) | (X_baru[k] > hi), k] = np.nan
    n_nan = int(X_baru.isna().sum().sum())
    X_baru = X_baru.fillna(df[FITUR_FORECAST].median())
    # Peringatan: nilai di luar rentang data latih membuat prediksi kurang andal
    q = df[FITUR_FORECAST].quantile([0.01, 0.99])
    luar = (X_baru < q.loc[0.01]) | (X_baru > q.loc[0.99])
    print(f"Nilai kosong/absurd diisi median data latih: {n_nan}")
    for k in FITUR_FORECAST:
        if luar[k].any():
            print(f"  PERINGATAN: {int(luar[k].sum())} baris punya {k} di luar rentang 1%-99% data latih")

    # 6.2 Latih 3 model pada data bersih (fitur sama dengan file kedua)
    X = df[FITUR_FORECAST]
    y_ipk = df["ipk"]
    y_sem = df["lama_studi_tahun"] * 2               # tahun -> semester
    y_lulus = (df["status"] == "Tepat Waktu").astype(int)
    idx_tr, idx_te = train_test_split(df.index, test_size=0.30, random_state=SEED)
    m_ipk = RandomForestRegressor(n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=SEED)
    m_sem = RandomForestRegressor(n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=SEED)
    m_lulus = RandomForestClassifier(n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=SEED)
    metrik = {}
    for nama, m, y in [("ipk", m_ipk, y_ipk), ("lama_studi_semester", m_sem, y_sem),
                       ("lulus_tepat_waktu", m_lulus, y_lulus)]:
        m.fit(X.loc[idx_tr], y.loc[idx_tr])           # uji akurasi dulu pada data uji 30%
        yp = m.predict(X.loc[idx_te])
        if nama == "lulus_tepat_waktu":
            metrik[nama] = {"Akurasi": accuracy_score(y.loc[idx_te], yp)}
        else:
            metrik[nama] = {"MAE": mean_absolute_error(y.loc[idx_te], yp),
                            "R2": r2_score(y.loc[idx_te], yp)}
        m.fit(X, y)                                    # lalu latih ulang pada seluruh data
        print(f"  Model {nama:20s}: " + ", ".join(f"{a}={b:.3f}" for a, b in metrik[nama].items()))

    # 6.3 Forecasting
    hasil = pd.DataFrame({"nim": f["nim"].values})
    hasil["prodi"] = f["prodi"].values if "prodi" in f.columns else ""
    hasil["semester"] = X_baru["semester"].astype(int).values
    hasil["ipk"] = np.clip(m_ipk.predict(X_baru), 0, 4).round(2)
    hasil["lama_studi_semester"] = m_sem.predict(X_baru).round(1)
    p_lulus = m_lulus.predict_proba(X_baru)[:, 1]
    hasil["peluang_tepat_waktu_%"] = (p_lulus * 100).round(1)
    hasil["lulus_tepat_waktu"] = np.where(p_lulus >= 0.5, "Ya", "Tidak")
    # Kolom pembanding: rata-rata nilai akademik berjalan (tidak dipakai model)
    nilai = [c for c in ["nilai_kuis_rata", "nilai_uts", "nilai_uas"] if c in f.columns]
    if nilai:
        hasil["rata_nilai_berjalan"] = f[nilai].mean(axis=1).round(1).values
    print("\n" + hasil.to_string(index=False))
    hasil.to_csv(os.path.join(HASIL, "T18_forecasting_mahasiswa.csv"), index=False)
    print("   [simpan] hasil/T18_forecasting_mahasiswa.csv")

    # 6.4 Grafik ringkas
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    lab = hasil["nim"].astype(str).str[-4:]
    axes[0].bar(lab, hasil["ipk"], color="#4c72b0"); axes[0].set_ylim(0, 4)
    axes[0].set_title("Forecast IPK"); axes[0].set_xlabel("4 digit akhir NIM")
    axes[1].bar(lab, hasil["lama_studi_semester"], color="#dd8452")
    axes[1].axhline(8, color="red", ls="--", label="batas tepat waktu (8 smt)")
    axes[1].set_title("Forecast lama studi (semester)"); axes[1].legend(); axes[1].set_xlabel("4 digit akhir NIM")
    axes[2].bar(lab, hasil["peluang_tepat_waktu_%"], color="#55a868"); axes[2].set_ylim(0, 100)
    axes[2].axhline(50, color="red", ls="--")
    axes[2].set_title("Peluang lulus tepat waktu (%)"); axes[2].set_xlabel("4 digit akhir NIM")
    fig.suptitle("T19 - Hasil forecasting mahasiswa (file kedua)")
    simpan(fig, "T19_forecasting.png")

    LAPORAN.update(forecast=hasil, forecast_metrik=metrik, forecast_luar=[k for k in FITUR_FORECAST if luar[k].any()])
    return hasil


# =====================================================================
# TAHAP 5: LAPORAN
# =====================================================================
def tulis_laporan():
    L = LAPORAN
    m_ipk, m_ls = L["metrik"]["ipk"], L["metrik"]["lama_studi_tahun"]
    imp_ipk, imp_ls = L["importance"]["ipk"], L["importance"]["lama_studi_tahun"]
    baris = []
    baris.append("LAPORAN KESIMPULAN — PRAKTIKUM 8 DATA MINING KOMPREHENSIF")
    baris.append("=" * 64)
    baris.append(f"\n1. Data bersih: {L['shape_bersih'][0]} baris x {L['shape_bersih'][1]} kolom "
                 f"(0 missing, 0 duplikat; {L['dup_penuh']} duplikat penuh dibuang, "
                 f"kolom 'catatan_pribadi' di-drop karena >90% kosong).")
    baris.append(f"\n2. K-Means: k terpilih = {L['k_opt']} (titik siku elbow = {L['k_siku']}; "
                 f"silhouette terbaik pada k = {L['k_sil']}; silhouette k terpilih = {L['sil_opt']:.3f}).")
    baris.append("   Profil rata-rata per klaster ada di hasil/T09_profil_klaster.csv.")
    baris.append(f"\n3. Apriori : {L['n_item_a']} itemset, {L['n_rule_a']} aturan.\n"
                 f"   FP-Growth: {L['n_item_f']} itemset, {L['n_rule_f']} aturan.\n"
                 f"   Itemset identik: {L['itemset_sama']}; aturan identik: {L['rule_sama']}. "
                 f"(min_support=0.10, lift>=1.0, confidence>=0.55)")
    baris.append("\n4. Tiga aturan asosiasi terkuat (urut lift):")
    for _, r in L["top3"].iterrows():
        baris.append(f"   - {r['antecedents']}  →  {r['consequents']}  "
                     f"(lift={r['lift']:.3f}, conf={r['confidence']:.3f}, support={r['support']:.3f})")
    baris.append("\n5. Akurasi model Random Forest (data uji 30%):")
    baris.append(f"   IPK        : MAE={m_ipk['MAE']:.4f}, RMSE={m_ipk['RMSE']:.4f}, R2={m_ipk['R2']:.4f}")
    baris.append(f"   Lama studi : MAE={m_ls['MAE']:.4f}, RMSE={m_ls['RMSE']:.4f}, R2={m_ls['R2']:.4f}")
    baris.append("\n6. Fitur paling berpengaruh:")
    baris.append("   IPK        : " + ", ".join(f"{k} ({v:.3f})" for k, v in imp_ipk.head(3).items()))
    baris.append("   Lama studi : " + ", ".join(f"{k} ({v:.3f})" for k, v in imp_ls.head(3).items()))
    baris.append("   Interpretasi: importance menunjukkan seberapa besar fitur menurunkan error "
                 "prediksi; ini ukuran keterkaitan prediktif, bukan bukti sebab-akibat.")
    baris.append("\n7. Kesimpulan perilaku yang mendukung IPK tinggi / lulus cepat:")
    kor = L["korelasi"]
    fitur_perilaku = [f for f in FITUR_KLASTER]
    c_ipk = kor.loc[fitur_perilaku, "ipk"].sort_values()
    c_ls = kor.loc[fitur_perilaku, "lama_studi_tahun"].sort_values()
    baris.append("   Korelasi dengan IPK (positif = IPK naik): " +
                 ", ".join(f"{k} ({v:+.2f})" for k, v in c_ipk.iloc[::-1].head(3).items()) +
                 "; negatif terkuat: " + ", ".join(f"{k} ({v:+.2f})" for k, v in c_ipk.head(2).items()) + ".")
    baris.append("   Korelasi dengan lama studi (negatif = lulus lebih cepat): " +
                 ", ".join(f"{k} ({v:+.2f})" for k, v in c_ls.head(3).items()) +
                 "; positif terkuat (studi lebih lama): " + ", ".join(f"{k} ({v:+.2f})" for k, v in c_ls.iloc[::-1].head(2).items()) + ".")
    pr = L["profil"]
    b, w = pr["ipk"].idxmax(), pr["ipk"].idxmin()
    baris.append(f"   Klaster terbaik = {b} (IPK {pr.loc[b,'ipk']:.2f}, studi {pr.loc[b,'lama_studi_tahun']:.2f} th): "
                 f"sosmed {pr.loc[b,'jam_sosmed_per_hari']:.1f} jam, tidur {pr.loc[b,'jam_tidur_mlm']:.1f} jam, stres {pr.loc[b,'stress_level']:.1f}.")
    baris.append(f"   Klaster terlemah = {w} (IPK {pr.loc[w,'ipk']:.2f}, studi {pr.loc[w,'lama_studi_tahun']:.2f} th): "
                 f"sosmed {pr.loc[w,'jam_sosmed_per_hari']:.1f} jam, tidur {pr.loc[w,'jam_tidur_mlm']:.1f} jam, stres {pr.loc[w,'stress_level']:.1f}.")
    baris.append("   Rekomendasi: batasi sosial media, tingkatkan jam belajar & kehadiran, jaga tidur cukup dan "
                 "kelola stres. Catatan: ini hubungan statistik pada data simulasi, bukan bukti sebab-akibat.")
    if "skenario" in L:
        baris.append("\nBONUS — prediksi skenario perilaku:")
        baris.append(L["skenario"].to_string(index=False))
    if "forecast" in L:
        baris.append("\n8. Forecasting file kedua (forecasting_mahasiswa.csv):")
        baris.append("   Model dilatih dari data bersih file pertama memakai fitur yang sama di kedua file: "
                     + ", ".join(FITUR_FORECAST) + ".")
        for nama, mt in L["forecast_metrik"].items():
            baris.append(f"   Akurasi model {nama}: " + ", ".join(f"{a}={b:.3f}" for a, b in mt.items()))
        baris.append(L["forecast"].to_string(index=False))
        if L["forecast_luar"]:
            baris.append("   Catatan: fitur " + ", ".join(L["forecast_luar"]) + " pada file kedua berada di luar "
                         "rentang umum data latih (mis. jam belajar per minggu dibagi 7 jauh lebih kecil daripada "
                         "jam belajar per hari di file pertama), sehingga prediksi cenderung konservatif.")
    with open("laporan_kesimpulan.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(baris) + "\n")
    print("\n[simpan] laporan_kesimpulan.txt")


# =====================================================================
# MAIN
# =====================================================================
if __name__ == "__main__":
    path_csv = sys.argv[1] if len(sys.argv) > 1 else "perilaku_mahasiswa.csv"
    df = pd.read_csv(path_csv)
    df = cleaning(df)
    df = clustering(df)
    asosiasi(df)
    model = prediksi(df)
    skenario(df, model)
    forecasting(df, sys.argv[2] if len(sys.argv) > 2 else None)
    tulis_laporan()
    print("\nSELESAI. Semua hasil ada di folder hasil/ dan laporan_kesimpulan.txt")
