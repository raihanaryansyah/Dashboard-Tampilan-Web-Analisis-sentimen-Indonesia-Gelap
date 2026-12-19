# ==========================================================================
# Dashboard Analisis Sentimen Tweet Protes "Indonesia Gelap" 2025
# Raihan Aryansyah (432022611055) · Teknik Informatika · Universitas Darussalam Gontor
#
# Semua data dibaca dari folder data/ dan berasal dari notebook penelitian:
#   - data_preprocessing.csv   : 1.634 tweet bersih + label validasi pakar (Bagian II Langkah 11)
#   - hasil_prediksi_knn.csv   : 327 tweet data uji + label asli + tebakan KNN (Bagian III Langkah 12)
#   - tabel_evaluasi_bab4.xlsx : tabel evaluasi model KNN (Bagian III Langkah 12)
# ==========================================================================
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from wordcloud import WordCloud

st.set_page_config(page_title="Analisis Sentimen Indonesia Gelap 2025", page_icon="📊", layout="wide")

FOLDER = Path(__file__).parent
FILE_DATA = FOLDER / "data" / "data_preprocessing.csv"
FILE_PREDIKSI = FOLDER / "data" / "hasil_prediksi_knn.csv"
FILE_EVALUASI = FOLDER / "data" / "tabel_evaluasi_bab4.xlsx"
FILE_BANNER = FOLDER / "gambar" / "banner_indonesia_gelap.png"

TWEET_AWAL = 1654                                   # tweet hasil scraping (Bagian I), sebelum dibersihkan
URUTAN = ["positif", "negatif", "netral"]
WARNA = {"positif": "#257de0", "negatif": "#ec4647", "netral": "#8c8c8c"}   # sama dengan warna grafik di notebook
KATA_PENCARIAN = {"indonesia", "gelap", "indonesiagelap"}                   # kata kunci pencarian, ada di hampir semua tweet
WARNA_WORDCLOUD = {"positif": ("#6fa8e8", "#1b5fae"),                      # (warna kata kecil, warna kata besar)
                   "negatif": ("#ee8080", "#b8292a"),
                   "netral": ("#9e9e9e", "#4d4d4d")}


# ==========================================================================
# Fungsi bantu
# ==========================================================================
def angka(n):
    """1634 -> '1.634' (format angka Indonesia)."""
    return f"{int(n):,}".replace(",", ".")


def persen(nilai, digit=2):
    """0.7951 -> '79,51%'."""
    return f"{nilai * 100:.{digit}f}%".replace(".", ",")


def koma(nilai, digit=2):
    """0.9225 -> '0,92'."""
    return f"{nilai:.{digit}f}".replace(".", ",")


def rapikan_tweet(teks):
    """Samarkan @akun dan tautan supaya tampilan rapi dan privasi pengguna terjaga."""
    teks = re.sub(r"@\w+", "@pengguna", str(teks))
    return re.sub(r"http\S+|www\.\S+", "[tautan]", teks)


def campur_warna(muda, tua, t):
    """Campur dua warna hex: t = 0 hasilnya warna muda, t = 1 hasilnya warna tua."""
    a = [int(muda[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(tua[i:i + 2], 16) for i in (1, 3, 5)]
    merah, hijau, biru = (round(x + (y - x) * t) for x, y in zip(a, b))
    return f"rgb({merah}, {hijau}, {biru})"


def tabel(isi):
    """Tampilkan tabel; kolom Tweet dibuat lebar supaya isinya lebih kebaca."""
    st.dataframe(isi, hide_index=True, column_config={"Tweet": st.column_config.TextColumn("Tweet", width="large")})


def tampilkan(gambar):
    """Tampilkan grafik matplotlib, lalu tutup supaya memori gak numpuk."""
    st.pyplot(gambar)
    plt.close(gambar)


@st.cache_data
def baca_data():
    data = pd.read_csv(FILE_DATA, dtype=str, keep_default_na=False)
    prediksi = pd.read_csv(FILE_PREDIKSI, dtype=str, keep_default_na=False)
    evaluasi = pd.read_excel(FILE_EVALUASI, sheet_name=None)
    return data, prediksi, evaluasi


@st.cache_data
def hitung_kata(data):
    """Hitung kemunculan kata (hasil stemming) di tiap label, tanpa kata kunci pencarian."""
    hasil = {}
    for label in URUTAN:
        hitung = Counter()
        for teks in data.loc[data["label"] == label, "stemming"]:
            hitung.update(kata for kata in teks.split() if kata not in KATA_PENCARIAN)
        hasil[label] = hitung
    return hasil


@st.cache_data
def gambar_wordcloud(frekuensi, label):
    """Wordcloud satu label: makin sering kata muncul, makin besar dan makin pekat warnanya."""
    wc = WordCloud(width=900, height=480, background_color="white", max_words=120, random_state=42)
    wc.generate_from_frequencies(frekuensi)
    terbesar = max(ukuran for _, ukuran, _, _, _ in wc.layout_)
    muda, tua = WARNA_WORDCLOUD[label]

    def warna_kata(word, font_size, **kwargs):
        return campur_warna(muda, tua, font_size / terbesar)

    return wc.recolor(color_func=warna_kata).to_array()


def gambar_pie(jumlah):
    total = jumlah.sum()
    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.pie(jumlah.values, colors=[WARNA[l] for l in jumlah.index], startangle=90, counterclock=False,
           labels=[f"{l}\n{angka(n)} tweet ({persen(n / total, 1)})" for l, n in jumlah.items()],
           wedgeprops={"edgecolor": "white", "linewidth": 2}, textprops={"color": "#191919", "fontsize": 10})
    ax.set_title(f"Distribusi sentimen ({angka(total)} tweet)", fontsize=12)
    ax.axis("equal")
    fig.tight_layout()
    return fig


def gambar_evaluasi(laporan):
    ukuran = {"precision": "Precision", "recall": "Recall", "f1-score": "F1-score"}
    warna = ["#f47230", "#00b894", "#6a4ce2"]
    nilai = laporan.loc[URUTAN, list(ukuran)]
    posisi = np.arange(len(URUTAN))
    fig, ax = plt.subplots(figsize=(6, 4.8))
    for i, (kolom, nama) in enumerate(ukuran.items()):
        batang = ax.bar(posisi + (i - 1) * 0.26, nilai[kolom].values, width=0.24, label=nama, color=warna[i])
        ax.bar_label(batang, labels=[koma(v) for v in nilai[kolom].values], padding=2, fontsize=9)
    ax.set_xticks(posisi, URUTAN)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Nilai")
    ax.set_title("Precision, recall, dan F1-score per label", fontsize=12)
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def gambar_nilai_k(tabel_k, k_terpilih):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    warna = ["#257de0" if k == k_terpilih else "#9dc8f7" for k in tabel_k["K"]]
    batang = ax.bar(tabel_k["K"].astype(str), tabel_k["akurasi_rata_rata"], color=warna, width=0.6)
    ax.bar_label(batang, labels=[koma(v, 4) for v in tabel_k["akurasi_rata_rata"]], padding=3)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Nilai K")
    ax.set_ylabel("Akurasi rata-rata")
    ax.set_title(f"Pemilihan nilai K (terpilih K = {k_terpilih})", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def gambar_confusion(cm, k_terpilih):
    nilai = cm.loc[URUTAN, URUTAN].to_numpy()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.imshow(nilai, cmap="Blues", aspect="auto")
    for i in range(len(URUTAN)):
        for j in range(len(URUTAN)):
            ax.text(j, i, nilai[i, j], ha="center", va="center", fontsize=13,
                    color="white" if nilai[i, j] > nilai.max() / 2 else "#191919")
    ax.set_xticks(range(len(URUTAN)), URUTAN)
    ax.set_yticks(range(len(URUTAN)), URUTAN)
    ax.set_xlabel("Label tebakan KNN")
    ax.set_ylabel("Label asli (validasi pakar)")
    ax.set_title(f"Confusion matrix (K = {k_terpilih})", fontsize=12)
    fig.tight_layout()
    return fig


def gambar_asli_vs_tebakan(asli, tebakan):
    posisi = np.arange(len(URUTAN))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for geser, (nama, nilai, warna) in zip((-0.2, 0.2), (("Label asli", asli, "#00b894"), ("Tebakan KNN", tebakan, "#f47230"))):
        batang = ax.bar(posisi + geser, nilai.values, width=0.38, label=nama, color=warna)
        ax.bar_label(batang, padding=2)
    ax.set_xticks(posisi, URUTAN)
    ax.set_ylim(0, max(asli.max(), tebakan.max()) * 1.18)
    ax.set_ylabel("Jumlah tweet")
    ax.set_title(f"Label asli vs tebakan KNN ({angka(asli.sum())} tweet data uji)", fontsize=12)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ==========================================================================
# Baca data
# ==========================================================================
try:
    data, prediksi, evaluasi = baca_data()
except Exception as e:
    st.error(f"Gagal membaca data: {e}")
    st.stop()

data["tweet"] = data["full_text"].map(rapikan_tweet)
prediksi["tweet"] = prediksi["full_text"].map(rapikan_tweet)
jumlah_label = data["label"].value_counts().reindex(URUTAN, fill_value=0)
laporan = evaluasi["classification_report"].set_index(evaluasi["classification_report"].columns[0])
akurasi = float(laporan.loc["accuracy", "precision"])
tabel_k = evaluasi["uji_nilai_k"]
k_terpilih = int(tabel_k.loc[tabel_k["akurasi_rata_rata"].idxmax(), "K"])
cm = evaluasi["confusion_matrix"].set_index(evaluasi["confusion_matrix"].columns[0])
akurasi_cv = evaluasi["10_fold_cv"]["akurasi"]
pembagian = evaluasi["pembagian_data"].set_index("label")
n_latih, n_uji = int(pembagian.loc["TOTAL", "data latih"]), int(pembagian.loc["TOTAL", "data uji"])


# ==========================================================================
# Sidebar navigasi
# ==========================================================================
st.sidebar.title("🧭 Navigasi")
halaman = st.sidebar.radio("Pilih Halaman", ["Deskripsi", "Statistik Sentimen", "Keyword Sentimen", "Penutup"])
st.sidebar.markdown("---")
st.sidebar.caption(f'Data: {angka(len(data))} tweet berkata kunci "indonesia gelap" (28 April–9 Mei 2025), '
                   "hasil notebook penelitian Bagian II dan III.")
st.sidebar.caption("Raihan Aryansyah · Teknik Informatika · Universitas Darussalam Gontor")


# ==========================================================================
# Halaman 1: Deskripsi
# ==========================================================================
if halaman == "Deskripsi":
    st.title('📚 Analisis Sentimen Tweet Protes "Indonesia Gelap" 2025')
    if FILE_BANNER.exists():
        st.image(str(FILE_BANNER), width="stretch",
                 caption='Tweet berkata kunci "indonesia gelap" di X (Twitter), 28 April–9 Mei 2025')

    st.subheader("🔦 Apa Itu Gerakan Indonesia Gelap?")
    st.write(
        "Indonesia Gelap adalah gerakan protes yang ramai pada tahun 2025 dan digerakkan oleh mahasiswa serta "
        "masyarakat sipil. Lewat tagar #IndonesiaGelap, warganet menyuarakan kekecewaan terhadap sejumlah kebijakan "
        "pemerintah yang dinilai kurang berpihak kepada rakyat dan kurang transparan. Media sosial X (Twitter) menjadi "
        "salah satu tempat utama percakapan ini, sehingga isi tweet-nya bisa dipakai untuk melihat sentimen masyarakat "
        "terhadap isu tersebut."
    )

    st.subheader("🧪 Tentang Penelitian Ini")
    st.markdown(f"""
- **Judul:** Penerapan Metode K-Nearest Neighbors (KNN) Untuk Klasifikasi Sentimen Tweet Terkait Protes 'Indonesia Gelap' Di Aplikasi X (Twitter)
- **Data:** {angka(TWEET_AWAL)} tweet berkata kunci "indonesia gelap" periode 28 April–9 Mei 2025 (waktu UTC), diambil dengan tweet-harvest. Setelah dibersihkan menjadi {angka(len(data))} tweet.
- **Label:** positif, negatif, dan netral, divalidasi oleh pakar Ilmu Komunikasi (Al-Ustadzah Elfa Nuzila Halwa, M.Med.Kom.).
- **Metode:** preprocessing (cleaning, case folding, tokenizing, stopword removal, stemming), pembobotan TF-IDF, lalu klasifikasi K-Nearest Neighbors (K = {k_terpilih}, jarak cosine) dengan data latih 80% dan data uji 20%.
- **Evaluasi:** akurasi, precision, recall, F1-score, confusion matrix, dan 10-fold cross-validation di seluruh data.
""")
    st.info("Pilih halaman lain di menu Navigasi sebelah kiri untuk melihat statistik sentimen, keyword, dan penutup.")


# ==========================================================================
# Halaman 2: Statistik Sentimen
# ==========================================================================
elif halaman == "Statistik Sentimen":
    st.title("📊 Statistik Sentimen Masyarakat")

    st.subheader("🔢 Ringkasan Data Sentimen")
    kotak = st.columns(6)
    kotak[0].metric("Tweet Awal", angka(TWEET_AWAL))
    kotak[1].metric("Data Bersih", angka(len(data)))
    kotak[2].metric("Positif", angka(jumlah_label["positif"]))
    kotak[3].metric("Negatif", angka(jumlah_label["negatif"]))
    kotak[4].metric("Netral", angka(jumlah_label["netral"]))
    kotak[5].metric("Akurasi KNN", persen(akurasi))
    st.caption(f"{angka(TWEET_AWAL)} tweet awal dikurangi 3 tweet yang labelnya tidak jelas dan 17 tweet dobel, "
               f"sehingga tersisa {angka(len(data))} data bersih. Label positif, negatif, dan netral berasal dari validasi pakar.")

    st.subheader("📈 Diagram Pie Sentimen")
    kiri, kanan = st.columns(2)
    with kiri:
        tampilkan(gambar_pie(jumlah_label))
        st.caption("Distribusi sentimen masyarakat (label validasi pakar)")
    with kanan:
        tampilkan(gambar_evaluasi(laporan))
        st.caption(f"Evaluasi model KNN per label di data uji ({angka(n_uji)} tweet)")

    st.subheader("🤖 Hasil Model K-Nearest Neighbors")
    kotak = st.columns(4)
    kotak[0].metric("Nilai K Terpilih", k_terpilih)
    kotak[1].metric("Akurasi Data Uji", persen(akurasi))
    kotak[2].metric("10-Fold CV Seluruh Data", persen(akurasi_cv.mean()))
    kotak[3].metric("Data Latih : Data Uji", f"{angka(n_latih)} : {angka(n_uji)}")
    st.caption(f"Akurasi data uji dihitung dari {angka(n_uji)} tweet data uji. Angka 10-fold cross-validation adalah rata-rata "
               f"akurasi 10 putaran di seluruh {angka(len(data))} tweet dengan K = {k_terpilih}, sebagai pembanding kestabilan model.")
    kiri, kanan = st.columns(2)
    with kiri:
        tampilkan(gambar_nilai_k(tabel_k, k_terpilih))
        st.caption("Nilai K dipilih dari akurasi rata-rata 10-fold cross-validation di data latih saja (data uji tidak dipakai)")
    with kanan:
        tampilkan(gambar_confusion(cm, k_terpilih))
        st.caption("Angka di diagonal = tebakan benar, di luar diagonal = tebakan salah")

    st.subheader("🔄 Label Asli vs Tebakan KNN di Data Uji")
    asli = prediksi["label_asli"].value_counts().reindex(URUTAN, fill_value=0)
    tebakan = prediksi["label_tebakan_knn"].value_counts().reindex(URUTAN, fill_value=0)
    kiri, kanan = st.columns([3, 2])
    with kiri:
        tampilkan(gambar_asli_vs_tebakan(asli, tebakan))
    with kanan:
        tabel(pd.DataFrame({"Sentimen": URUTAN, "Label asli": asli.values, "Tebakan KNN": tebakan.values}))
        salah = cm.loc[URUTAN, URUTAN].copy()
        for label in URUTAN:
            salah.loc[label, label] = 0
        dari, ke = salah.stack().idxmax()
        st.markdown(f"Kesalahan paling banyak: tweet **{dari}** ditebak **{ke}** sebanyak **{salah.loc[dari, ke]}** tweet. "
                    f"Label netral paling sulit dikenali (F1-score {koma(laporan.loc['netral', 'f1-score'])}).")

    st.subheader("📝 Contoh Hasil Tebakan KNN")
    benar = prediksi["benar"].str.lower() == "true"
    contoh = pd.concat([prediksi[benar].head(5), prediksi[~benar].head(5)])
    tabel(pd.DataFrame({
        "Tweet": contoh["tweet"],
        "Label asli": contoh["label_asli"],
        "Tebakan KNN": contoh["label_tebakan_knn"],
        "Hasil": np.where(contoh["benar"].str.lower() == "true", "✅ Benar", "❌ Salah"),
    }))
    st.caption("Contoh 5 tebakan benar dan 5 tebakan salah dari data uji.")


# ==========================================================================
# Halaman 3: Keyword Sentimen
# ==========================================================================
elif halaman == "Keyword Sentimen":
    st.title("🔑 Keyword Berdasarkan Sentimen")
    st.markdown(f"""
Berikut kata yang paling sering muncul di tiap kategori sentimen, dihitung dari {angka(len(data))} tweet berlabel validasi pakar:

- ✅ **Positif**: tweet bernada positif, misalnya optimis, apresiatif, atau berisi ajakan yang baik.
- ❌ **Negatif**: tweet bernada negatif, misalnya berisi kritik, kekecewaan, atau keluhan.
- ⚪ **Netral**: tweet yang tidak condong ke positif maupun negatif, misalnya berisi informasi atau pertanyaan.

Label setiap tweet ditentukan lewat validasi pakar Ilmu Komunikasi.
""")
    st.caption('Kata "indonesia" dan "gelap" tidak ditampilkan karena merupakan kata kunci pencarian dan muncul di hampir '
               "semua tweet (sekitar 85%), sehingga tidak membedakan sentimen. Kata yang tampil sudah melalui stemming "
               "(bentuk kata dasar).")

    frekuensi = hitung_kata(data)
    for urut, (label, ikon) in enumerate([("positif", "✅"), ("negatif", "❌"), ("netral", "⚪")]):
        st.subheader(f"{ikon} {label.capitalize()}")
        teratas = frekuensi[label].most_common(10)
        if urut % 2 == 0:
            kol_kata, kol_gambar = st.columns([1, 2])
        else:
            kol_gambar, kol_kata = st.columns([2, 1])
        with kol_kata:
            st.markdown(f"**Contoh keyword {label}** ({angka(jumlah_label[label])} tweet):")
            st.markdown("\n".join(f"{i}. {kata} ({angka(n)})" for i, (kata, n) in enumerate(teratas, 1)))
        with kol_gambar:
            st.image(gambar_wordcloud(frekuensi[label], label), width="stretch", caption=f"Visualisasi keyword {label}")

    st.subheader("🔍 Cek Kata dalam Tweet dan Sentimennya")
    kata = st.text_input("Masukkan kata yang ingin dicek (misal: rakyat)").strip()
    if kata:
        cocok = data[data["tweet"].str.contains(kata, case=False, regex=False)]
        if cocok.empty:
            st.warning(f'Tidak ada tweet yang mengandung kata "{kata}".')
        else:
            st.info(f'🔎 Ditemukan {angka(len(cocok))} tweet yang mengandung kata **"{kata}"**.')
            per_label = cocok["label"].value_counts().reindex(URUTAN, fill_value=0)
            kotak = st.columns(3)
            for kolom, label in zip(kotak, URUTAN):
                kolom.metric(label.capitalize(), angka(per_label[label]))
            tabel(pd.DataFrame({"Tweet": cocok["tweet"], "Sentimen": cocok["label"]}))


# ==========================================================================
# Halaman 4: Penutup
# ==========================================================================
else:
    st.title("📜 Penutup")
    st.markdown("---")
    st.markdown("> ✨ *Suara publik di media sosial layak dibaca dengan jujur dan didengar dengan adil.*")
    st.markdown("---")

    st.subheader("📌 Ringkasan Hasil")
    total = jumlah_label.sum()
    st.markdown(f"""
1. Dari {angka(total)} tweet bersih, sentimen positif berjumlah {angka(jumlah_label['positif'])} ({persen(jumlah_label['positif'] / total, 1)}), negatif {angka(jumlah_label['negatif'])} ({persen(jumlah_label['negatif'] / total, 1)}), dan netral {angka(jumlah_label['netral'])} ({persen(jumlah_label['netral'] / total, 1)}).
2. Model K-Nearest Neighbors dengan K = {k_terpilih} dan jarak cosine mencapai akurasi {persen(akurasi)} di data uji, dengan rata-rata akurasi {persen(akurasi_cv.mean())} pada 10-fold cross-validation di seluruh data.
3. Label positif paling mudah dikenali (F1-score {koma(laporan.loc['positif', 'f1-score'])}), sedangkan label netral paling sulit dikenali (F1-score {koma(laporan.loc['netral', 'f1-score'])}).
""")

    st.subheader("🙏 Ucapan Terima Kasih")
    st.markdown("""
✨ Dengan penuh rasa syukur, penulis menyampaikan terima kasih yang sebesar-besarnya kepada:

✨ Al-Ustadz Dihin Muriyatmoko, S.ST., M.T., selaku Ketua Program Studi Teknik Informatika Universitas Darussalam Gontor.

✨ Al-Ustadz Faisal Reza Pradhana, S.Kom., M.Kom., selaku dosen pembimbing skripsi.

✨ Al-Ustadz Aziz Musthafa, S.Kom., M.T., selaku dosen pembimbing skripsi.

✨ Al-Ustadz Miftahuddin Fahmi, S.Kom., M.Kom., selaku dosen konsultasi bidang data sains.

✨ Al-Ustadzah Elfa Nuzila Halwa, M.Med.Kom., selaku dosen Program Studi Ilmu Komunikasi yang telah memvalidasi label sentimen data penelitian ini.

✨ Ibu, Bapak, dan keluarga atas doa dan dukungan yang tidak pernah putus.

Semoga segala kebaikan dan ilmu yang telah diberikan menjadi amal jariyah dan mendapat balasan terbaik dari Allah SWT. Semoga karya ini bermanfaat bagi masyarakat luas.
""")
    st.caption("Raihan Aryansyah · NIM 432022611055 · Program Studi Teknik Informatika · Universitas Darussalam Gontor")
