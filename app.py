import ast
import csv
import os
import html
from io import StringIO
from collections import Counter

import pandas as pd
import streamlit as st

import matplotlib.pyplot as plt

try:
    from wordcloud import WordCloud
    WORDCLOUD_OK = True
except Exception:
    WORDCLOUD_OK = False


# =========================
# helper kecil (biar anti-error)
# =========================
TEXT_CANDIDATES = [
    "hasil_stemming", "stemming", "stopwords_removed", "case folding",
    "komentar_cleaning", "text", "full_text", "tweet", "content", "text_joined"
]
LABEL_CANDIDATES = ["label_asli", "label", "sentiment_label", "sentimen", "kelas", "target"]
PRED_CANDIDATES = ["label_tebakan_knn", "prediksi_model","prediksi","prediction","label_prediksi","label_pred","y_pred","pred"]

# warna tetap tiap sentimen (dipakai di diagram pie dan batang)
WARNA_SENTIMEN = {"positif": "#257de0", "netral": "#8c8c8c", "negatif": "#ec4647"}
WARNA_URUT = [WARNA_SENTIMEN["positif"], WARNA_SENTIMEN["netral"], WARNA_SENTIMEN["negatif"]]


def _safe_read_csv(file_obj_or_path, sep: str | None, encoding: str | None):
    """
    baca CSV dengan mode yang lebih tahan error:
    - bisa dari uploader (BytesIO) atau dari path string
    - bisa auto-detect delimiter
    """
    if isinstance(file_obj_or_path, str):
        raw = open(file_obj_or_path, "rb").read()
    else:
        raw = file_obj_or_path.read()

    if isinstance(raw, bytes):
        text = None
        for enc in [encoding, "utf-8", "utf-8-sig", "latin-1"]:
            if not enc:
                continue
            try:
                text = raw.decode(enc, errors="replace")
                break
            except Exception:
                pass
        if text is None:
            text = raw.decode("utf-8", errors="replace")
    else:
        text = str(raw)

    sio = StringIO(text)

    if sep is None:
        sample = text[:5000]
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t", "|"])
            sep = dialect.delimiter
        except Exception:
            sep = ","

    try:
        df = pd.read_csv(sio, sep=sep)
        return df, sep
    except Exception:
        sio.seek(0)
        df = pd.read_csv(sio, sep=sep, engine="python", on_bad_lines="skip")
        return df, sep


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def _pick_col(df: pd.DataFrame, candidates: list[str]):
    cols = set(df.columns)
    for c in candidates:
        if c.lower() in cols:
            return c.lower()
    return None


def _to_tokens(x):
    """
    dukung 3 format umum:
    1) string biasa
    2) string list python: "['a','b']"
    3) string dipisah koma
    """
    if pd.isna(x):
        return []

    if isinstance(x, list):
        return [str(t).strip() for t in x if str(t).strip()]

    s = str(x).strip()
    if not s or s.lower() == "nan":
        return []

    if s.startswith("[") and s.endswith("]"):
        try:
            obj = ast.literal_eval(s)
            if isinstance(obj, list):
                return [str(t).strip() for t in obj if str(t).strip()]
        except Exception:
            pass

    if "," in s:
        parts = [p.strip() for p in s.split(",")]
        parts = [p for p in parts if p]
        if len(parts) >= 2:
            return parts

    return [p for p in s.split() if p.strip()]


def _join_tokens(tokens: list[str]) -> str:
    return " ".join(tokens).strip()


def _standardize_label(x: str) -> str:
    """
    output: positif / negatif / netral (kalau bisa)
    """
    s = str(x).strip().lower()
    if s in {"positif", "positive", "pos"}:
        return "positif"
    if s in {"negatif", "negative", "neg"}:
        return "negatif"
    if s in {"netral", "neutral", "neu"}:
        return "netral"
    if s in {"1", "+1"}:
        return "positif"
    if s in {"-1"}:
        return "negatif"
    if s in {"0"}:
        return "netral"
    return s


def _top_words(tokens_series: pd.Series, top_n: int = 30):
    all_tokens = []
    for toks in tokens_series:
        if isinstance(toks, list):
            all_tokens.extend(toks)
    all_tokens = [t for t in all_tokens if t and len(t) >= 2]
    cnt = Counter(all_tokens)
    return cnt.most_common(top_n)


def _make_wordcloud(text: str):
    wc = WordCloud(width=1200, height=700, background_color="white").generate(text)
    return wc

def _render_tabel_contoh(rows):
    """
    rows: list of dict dengan keys: sentimen, komentar, prediksi, ok (bool)
    """
    def esc(x):
        return html.escape(str(x))

    trs = []
    for r in rows:
        icon = "✅" if r.get("ok", False) else "❌"
        icon_html = f'<span style="font-size:18px; color:#1faa59;">{icon}</span>' if r.get("ok", False) \
            else f'<span style="font-size:18px; color:#d9534f;">{icon}</span>'

        trs.append(
            "<tr>"
            f'<td style="padding:10px 12px; border-top:1px solid #dbe7f7;">{esc(r.get("sentimen",""))}</td>'
            f'<td style="padding:10px 12px; border-top:1px solid #dbe7f7;">{esc(r.get("komentar",""))}</td>'
            f'<td style="padding:10px 12px; border-top:1px solid #dbe7f7; text-align:center;">{esc(r.get("prediksi",""))} {icon_html}</td>'
            "</tr>"
        )

    html_block = f"""
    <div style="
        max-width: 900px;
        background: #f5fbff;
        border: 1px solid #d7e3f3;
        border-radius: 18px;
        padding: 18px 18px 10px 18px;
        box-shadow: 0 10px 30px rgba(0,0,0,.18);
        margin-top: 8px;
    ">
      <div style="text-align:center; font-size:26px; font-weight:800; color:#0f172a; margin-bottom:12px;">
        tabel contoh komentar
      </div>
      <table style="width:100%; border-collapse:collapse; font-size:15px; color:#0f172a;">
        <thead>
          <tr style="background:#ffffff;">
            <th style="text-align:left; padding:10px 12px; border-bottom:2px solid #bcd3f3;">sentimen</th>
            <th style="text-align:left; padding:10px 12px; border-bottom:2px solid #bcd3f3;">komentar</th>
            <th style="text-align:center; padding:10px 12px; border-bottom:2px solid #bcd3f3;">prediksi model</th>
          </tr>
        </thead>
        <tbody>
          {''.join(trs)}
        </tbody>
      </table>
    </div>
    """
    st.markdown(html_block, unsafe_allow_html=True)



# =========================
# style (dashboard gelap)
# =========================
st.set_page_config(page_title="dashboard sentimen twitter", layout="wide")

st.markdown(
    """
<style>
[data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at top left, #121826, #0b1220 55%, #070d18 100%);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0e1628, #0b1220);
}
html, body, [class*="css"]  {
    color: #e8eefc;
}
.kartu {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.10);
    padding: 14px 16px;
    border-radius: 14px;
}
.kecil {opacity: 0.85; font-size: 0.95rem;}
</style>
""",
    unsafe_allow_html=True
)

# =========================
# sidebar
# =========================
st.sidebar.markdown("### navigasi")
page = st.sidebar.radio(
    "pilih halaman",
    ["beranda", "statistik sentimen", "keyword berdasarkan sentimen", "penutup"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### input data")
uploaded = st.sidebar.file_uploader("upload hasil_prediksi_knn.csv (hasil Tahap 3)", type=["csv"])

sep_choice = st.sidebar.selectbox("delimiter", ["auto", ",", ";", "\\t", "|"], index=0)
encoding_choice = st.sidebar.selectbox("encoding", ["auto", "utf-8", "utf-8-sig", "latin-1"], index=0)

sep = None if sep_choice == "auto" else ("\t" if sep_choice == "\\t" else sep_choice)
encoding = None if encoding_choice == "auto" else encoding_choice

st.sidebar.markdown("---")
st.sidebar.markdown("### tampilan")
show_rows = st.sidebar.slider("baris preview", 5, 100, 20)
top_n = st.sidebar.slider("top kata (keyword)", 10, 60, 30)
contoh_rows = st.sidebar.slider("jumlah contoh komentar", 3, 10, 3)

# =========================
# load data
# =========================
df = None
used_sep = None


if uploaded is not None:
    df, used_sep = _safe_read_csv(uploaded, sep=sep, encoding=encoding)

if df is None:
    st.title("dashboard sentimen tweet indonesia gelap 2025")
    st.info("upload file hasil_prediksi_knn.csv (hasil Tahap 3) dulu di sidebar sebelah kiri.")
    st.stop()

df = _normalize_columns(df)

# auto detect kolom
text_col = _pick_col(df, TEXT_CANDIDATES)
label_col = _pick_col(df, LABEL_CANDIDATES)
pred_col = _pick_col(df, PRED_CANDIDATES)

# fallback kalau csv cuma 2 kolom tanpa header
if text_col is None and label_col is None and df.shape[1] >= 2:
    df = df.rename(columns={df.columns[0]: "hasil_stemming", df.columns[1]: "label"})
    df = _normalize_columns(df)
    text_col = "hasil_stemming"
    label_col = "label"

if text_col is None:
    st.error(f"kolom teks tidak ketemu. kolom yang ada: {list(df.columns)}")
    st.stop()

df[text_col] = df[text_col].astype(str).fillna("").str.strip()
df = df[df[text_col] != ""].copy().reset_index(drop=True)

df["tokens"] = df[text_col].apply(_to_tokens)
df["text_joined"] = df["tokens"].apply(_join_tokens)

has_label = label_col is not None
if has_label:
    df[label_col] = df[label_col].astype(str).fillna("").str.strip()
    df["label_std"] = df[label_col].apply(_standardize_label)
else:
    df["label_std"] = ""

# prediksi model (kalau kolomnya ada)
has_pred = pred_col is not None
if has_pred:
    df[pred_col] = df[pred_col].astype(str).fillna("").str.strip()
    df["pred_std"] = df[pred_col].apply(_standardize_label)
else:
    df["pred_std"] = ""

if not has_pred:
    st.error(f"kolom tebakan KNN (label_tebakan_knn) tidak ketemu. upload file hasil_prediksi_knn.csv dari Tahap 3. "
             f"kolom yang ada: {list(df.columns)}")
    st.stop()

# teks yang ditampilkan ke pembaca: tweet asli kalau ada (kolom teks olahan tetap dipakai buat keyword)
disp_col = "full_text" if "full_text" in df.columns else text_col

total = len(df)
counts = df["pred_std"].value_counts()   # hasil tebakan KNN
pos = int(counts.get("positif", 0))
neg = int(counts.get("negatif", 0))
neu = int(counts.get("netral", 0))
counts_asli = df["label_std"].value_counts()
n_benar = int((df["label_std"] == df["pred_std"]).sum()) if has_label else 0

st.caption(
    f"delimiter: `{used_sep}` | total data uji: {total} | kolom teks: `{text_col}` | kolom label asli: `{label_col if label_col else '-'}` | kolom tebakan KNN: `{pred_col}`"
)

# =========================
# beranda
# =========================
if page == "beranda":
    st.title("sentimen tweet indonesia gelap 2025 (hasil tebakan KNN)")
    st.markdown('<div class="kartu kecil">ringkasan cepat + preview data.</div>', unsafe_allow_html=True)
    st.write("")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("total data uji", total)
    c2.metric("positif (tebakan KNN)", pos)
    c3.metric("netral (tebakan KNN)", neu)
    c4.metric("negatif (tebakan KNN)", neg)
    st.caption("yang ditampilkan: hasil tebakan KNN pada data uji (20% data yang tidak dipakai untuk melatih model).")
    if has_label:
        st.caption(f"tebakan KNN yang sama dengan label asli: {n_benar} dari {total} ({n_benar / total:.2%})")

    st.subheader("preview data")
    preview = df[[disp_col, "text_joined", "tokens"] + ([label_col] if has_label else []) + [pred_col]].head(show_rows).copy()
    preview["tokens"] = preview["tokens"].apply(lambda x: x[:40])
    st.dataframe(preview, width="stretch")


    st.subheader("contoh hasil prediksi model (tabel contoh komentar)")

    rows = []
    if has_label:
        sample = df[[disp_col, "label_std", "pred_std"]].head(contoh_rows).copy()
        for _, r in sample.iterrows():
            ok = str(r["label_std"]).lower() == str(r["pred_std"]).lower()
            rows.append({
                "sentimen": r["label_std"],
                "komentar": r[disp_col],
                "prediksi": r["pred_std"],
                "ok": ok
            })
        _render_tabel_contoh(rows)
    else:
        st.info("kolom label asli tidak ada, tabel perbandingan dilewati.")

# =========================
# statistik
# =========================
elif page == "statistik sentimen":
    st.title("statistik sentimen masyarakat (hasil tebakan KNN)")

    a, b, c, d = st.columns(4)
    a.metric("total data uji", total)
    b.metric("positif", pos)
    c.metric("netral", neu)
    d.metric("negatif", neg)
    st.caption("yang ditampilkan: hasil tebakan KNN pada data uji (20% data yang tidak dipakai untuk melatih model).")

    left, right = st.columns(2)

    left.subheader("diagram pie")
    fig1 = plt.figure()
    plt.pie([pos, neu, neg], labels=["positif", "netral", "negatif"], autopct="%1.1f%%",
            colors=WARNA_URUT, wedgeprops={"edgecolor": "white", "linewidth": 2})
    left.pyplot(fig1, width="stretch")

    right.subheader("diagram batang")
    fig2 = plt.figure()
    plt.bar(["positif", "netral", "negatif"], [pos, neu, neg], color=WARNA_URUT)
    right.pyplot(fig2, width="stretch")

    st.subheader("tabel ringkas")
    ringkas = pd.DataFrame({"label": ["positif", "netral", "negatif"], "jumlah tebakan KNN": [pos, neu, neg]})
    if has_label:
        ringkas["jumlah label asli"] = [int(counts_asli.get(k, 0)) for k in ["positif", "netral", "negatif"]]
        st.caption(f"tebakan KNN yang sama dengan label asli: {n_benar} dari {total} ({n_benar / total:.2%})")
    st.dataframe(ringkas, width="stretch")

# =========================
# keyword
# =========================
elif page == "keyword berdasarkan sentimen":
    st.title("keyword berdasarkan sentimen (tebakan KNN)")

    # =========================
    # positif vs negatif (2 kolom) — sama seperti contoh kamu
    # =========================
    left, right = st.columns(2)

    # positif
    df_pos = df[df["pred_std"] == "positif"]
    top_pos = _top_words(df_pos["tokens"], top_n=top_n)
    left.subheader("positif")
    left.dataframe(pd.DataFrame(top_pos, columns=["kata", "jumlah"]), width="stretch")

    if WORDCLOUD_OK and len(df_pos) > 0:
        wc_text = " ".join(df_pos["text_joined"].tolist())
        wc = _make_wordcloud(wc_text)
        fig = plt.figure()
        plt.imshow(wc)
        plt.axis("off")
        left.pyplot(fig, width="stretch")
    else:
        left.caption("wordcloud tidak aktif atau data positif kosong.")

    # negatif
    df_neg = df[df["pred_std"] == "negatif"]
    top_neg = _top_words(df_neg["tokens"], top_n=top_n)
    right.subheader("negatif")
    right.dataframe(pd.DataFrame(top_neg, columns=["kata", "jumlah"]), width="stretch")

    if WORDCLOUD_OK and len(df_neg) > 0:
        wc_text = " ".join(df_neg["text_joined"].tolist())
        wc = _make_wordcloud(wc_text)
        fig = plt.figure()
        plt.imshow(wc)
        plt.axis("off")
        right.pyplot(fig, width="stretch")
    else:
        right.caption("wordcloud tidak aktif atau data negatif kosong.")

    st.markdown("---")

    # =========================
    # wordcloud netral (tambahan) — buat bahan presentasi
    # =========================
    st.subheader("wordcloud netral")

    df_neu = df[df["pred_std"] == "netral"]
    top_neu = _top_words(df_neu["tokens"], top_n=top_n)

    n_left, n_right = st.columns([2, 1])

    # wordcloud netral (besar)
    if WORDCLOUD_OK and len(df_neu) > 0:
        wc_text = " ".join(df_neu["text_joined"].tolist())
        wc = _make_wordcloud(wc_text)
        fig = plt.figure()
        plt.imshow(wc)
        plt.axis("off")
        n_left.pyplot(fig, width="stretch")
    else:
        n_left.caption("wordcloud tidak aktif atau data netral kosong.")

    # top keyword + ringkasan singkat (biar mirip slide)
    n_right.markdown('<div class="kartu kecil">ringkasan netral (otomatis)</div>', unsafe_allow_html=True)
    n_right.write("")
    n_right.metric("jumlah data netral", len(df_neu))

    n_right.write("top keyword netral:")
    n_right.dataframe(pd.DataFrame(top_neu[:15], columns=["kata", "jumlah"]), width="stretch")

    if len(top_neu) > 0:
        kata_dominan = ", ".join([k for k, _ in top_neu[:5]])
        n_right.write("dominasi kata:")
        n_right.write(kata_dominan)


# =========================
# penutup
# =========================
else:
    st.title("penutup")
    st.markdown('<div class="kartu kecil">ringkasan hasil + tombol download data.</div>', unsafe_allow_html=True)

    st.subheader("ringkasan hasil")
    poin = [
        f"1) jumlah data uji: {total} tweet",
        f"2) tebakan KNN: positif {pos} ({pos / total:.1%}), netral {neu} ({neu / total:.1%}), negatif {neg} ({neg / total:.1%})",
    ]
    if has_label:
        poin.append(f"3) tebakan KNN yang sama dengan label asli: {n_benar} dari {total} ({n_benar / total:.2%})")
    st.write("\n".join(poin))

    out = df.copy()
    out["tokens"] = out["tokens"].apply(lambda x: ", ".join(x) if isinstance(x, list) else str(x))
    csv_bytes = out.to_csv(index=False).encode("utf-8")
    st.download_button(
        "download csv (dashboard_output.csv)",
        data=csv_bytes,
        file_name="dashboard_output.csv",
        mime="text/csv"
    )
