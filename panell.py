import difflib
import io
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import _tree
import streamlit as st

st.set_page_config(page_title="Algoritmik İddaa Örüntü Analizi", layout="wide")


@st.cache_resource
def modeli_hazirla():
  satirlar = []
  with open("maclar.csv", "r", encoding="utf-8-sig", errors="ignore") as f:
    basliklar = f.readline().strip().split(",")
    beklenen_uzunluk = len(basliklar)
    for line in f:
      parcalar = line.strip().split(",")
      if len(parcalar) >= 15:
        satirlar.append(
            parcalar[:beklenen_uzunluk]
            + [np.nan] * (beklenen_uzunluk - len(parcalar))
        )

  df = pd.DataFrame(satirlar, columns=basliklar)

  for b365, avg in [("B365H", "AvgH"), ("B365D", "AvgD"), ("B365A", "AvgA")]:
    if b365 in df.columns and avg in df.columns:
      df[b365] = pd.to_numeric(df[b365], errors="coerce").fillna(
          pd.to_numeric(df[avg], errors="coerce")
      )

  oran_sutunlari = ["B365H", "B365D", "B365A"]
  sayisal_sutunlar = ["FTHG", "FTAG", "HC", "AC"] + oran_sutunlari
  if "HTHG" in df.columns and "HTAG" in df.columns:
    sayisal_sutunlar += ["HTHG", "HTAG"]

  for col in sayisal_sutunlar:
    if col in df.columns:
      df[col] = pd.to_numeric(df[col], errors="coerce")

  gerekli = [
      "Date",
      "HomeTeam",
      "AwayTeam",
      "FTHG",
      "FTAG",
      "HC",
      "AC",
  ] + oran_sutunlari
  df = df.dropna(subset=gerekli).copy()

  df["Olasilik_Toplami"] = (
      (1 / df["B365H"]) + (1 / df["B365D"]) + (1 / df["B365A"])
  )
  df = df[
      (df["Olasilik_Toplami"].between(1.01, 1.15))
      & (df["B365D"] >= 2.20)
      & (df["HC"].between(0, 25))
      & (df["AC"].between(0, 25))
  ].copy()

  df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
  df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
  takim_gecmisi = {}
  ev_gol, dep_gol, ev_korner, dep_korner = [], [], [], []

  for idx, row in df.iterrows():
    ev, dep = str(row["HomeTeam"]).strip(), str(row["AwayTeam"]).strip()
    if ev not in takim_gecmisi:
      takim_gecmisi[ev] = {"attigi_gol": [], "attigi_korner": []}
    if dep not in takim_gecmisi:
      takim_gecmisi[dep] = {"attigi_gol": [], "attigi_korner": []}

    ev_gol.append(
        np.mean(takim_gecmisi[ev]["attigi_gol"][-5:])
        if len(takim_gecmisi[ev]["attigi_gol"]) >= 5
        else np.nan
    )
    dep_gol.append(
        np.mean(takim_gecmisi[dep]["attigi_gol"][-5:])
        if len(takim_gecmisi[dep]["attigi_gol"]) >= 5
        else np.nan
    )
    ev_korner.append(
        np.mean(takim_gecmisi[ev]["attigi_korner"][-5:])
        if len(takim_gecmisi[ev]["attigi_korner"]) >= 5
        else np.nan
    )
    dep_korner.append(
        np.mean(takim_gecmisi[dep]["attigi_korner"][-5:])
        if len(takim_gecmisi[dep]["attigi_korner"]) >= 5
        else np.nan
    )

    takim_gecmisi[ev]["attigi_gol"].append(row["FTHG"])
    takim_gecmisi[ev]["attigi_korner"].append(row["HC"])
    takim_gecmisi[dep]["attigi_gol"].append(row["FTAG"])
    takim_gecmisi[dep]["attigi_korner"].append(row["AC"])

  df["Ev_Son5_Gol"] = ev_gol
  df["Dep_Son5_Gol"] = dep_gol
  df["Ev_Son5_Korner"] = ev_korner
  df["Dep_Son5_Korner"] = dep_korner

  df_analiz = df.dropna(
      subset=["Ev_Son5_Gol", "Dep_Son5_Gol", "Ev_Son5_Korner", "Dep_Son5_Korner"]
  ).reset_index(drop=True)

  toplam_gol = df_analiz["FTHG"] + df_analiz["FTAG"]
  toplam_korner = df_analiz["HC"] + df_analiz["AC"]

  df_analiz["Ust_15"] = (toplam_gol >= 2).astype(int)
  df_analiz["Ust_25"] = (toplam_gol >= 3).astype(int)
  df_analiz["Korner_9_Ust"] = (toplam_korner >= 9).astype(int)
  df_analiz["Korner_10_Ust"] = (toplam_korner >= 10).astype(int)
  df_analiz["KG_Var"] = (
      (df_analiz["FTHG"] > 0) & (df_analiz["FTAG"] > 0)
  ).astype(int)
  df_analiz["MS_1"] = (df_analiz["FTHG"] > df_analiz["FTAG"]).astype(int)
  df_analiz["MS_2"] = (df_analiz["FTAG"] > df_analiz["FTHG"]).astype(int)

  df_analiz["Ust_35"] = (toplam_gol >= 4).astype(int)
  df_analiz["Ust_45"] = (toplam_gol >= 5).astype(int)
  df_analiz["Gol_6_Ust"] = (toplam_gol >= 6).astype(int)
  df_analiz["Korner_12_Ust"] = (toplam_korner >= 12).astype(int)
  df_analiz["MS_X"] = (df_analiz["FTHG"] == df_analiz["FTAG"]).astype(int)
  banko_hedefler = [
      ("Ust_15", "1.5 ÜST"),
      ("Ust_25", "2.5 ÜST"),
      ("Korner_9_Ust", "8.5 KORNER ÜST (9+)"),
      ("Korner_10_Ust", "9.5 KORNER ÜST (10+)"),
      ("KG_Var", "KG VAR"),
      ("MS_1", "MAÇ SONUCU 1"),
      ("MS_2", "MAÇ SONUCU 2"),
  ]

  if "HTHG" in df_analiz.columns and "HTAG" in df_analiz.columns:
    df_analiz["IY_05_Ust"] = (
        (df_analiz["HTHG"].fillna(0) + df_analiz["HTAG"].fillna(0)) >= 1
    ).astype(int)
    banko_hedefler.append(("IY_05_Ust", "İY 0.5 ÜST"))

  surpriz_hedefler = [
      ("Ust_35", "3.5 ÜST (4+ Gol)"),
      ("Ust_45", "4.5 ÜST (5+ Gol)"),
      ("Gol_6_Ust", "+6 GOL SÜRPRİZ"),
      ("Korner_12_Ust", "11.5 KORNER ÜST (12+)"),
      ("MS_X", "BERABERLİK (MS X)"),
  ]

  ozellikler = [
      "B365H",
      "B365D",
      "B365A",
      "Ev_Son5_Gol",
      "Dep_Son5_Gol",
      "Ev_Son5_Korner",
      "Dep_Son5_Korner",
  ]

  def kurallari_cikar(hedef_listesi, min_basari, min_ornek):
    sonuc_listesi = []
    for hedef_sutun, hedef_adi in hedef_listesi:
      X = df_analiz[ozellikler]
      y = df_analiz[hedef_sutun]
      rf = RandomForestClassifier(
          n_estimators=100,
          max_depth=4,
          min_samples_leaf=min_ornek,
          random_state=42,
      )
      rf.fit(X, y)

      bulunanlar = set()
      for agac in rf.estimators_:
        tree_ = agac.tree_
        feature_name = [
            ozellikler[i] if i != _tree.TREE_UNDEFINED else "undefined!"
            for i in tree_.feature
        ]

        def gez(node, kosullar):
          if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_name[node]
            threshold = tree_.threshold[node]
            gez(
                tree_.children_left[node],
                kosullar + [f"{name} <= {threshold:.2f}"],
            )
            gez(
                tree_.children_right[node],
                kosullar + [f"{name} > {threshold:.2f}"],
            )
          else:
            kural_metni = " and ".join(kosullar)
            alt_kume = df_analiz.query(kural_metni)
            toplam = len(alt_kume)
            if toplam >= min_ornek:
              tutan = int(alt_kume[hedef_sutun].sum())
              yuzde = (tutan / toplam) * 100
              if yuzde >= min_basari:
                bulunanlar.add(
                    (round(yuzde, 1), tutan, int(toplam), hedef_adi, kural_metni)
                )

        gez(0, [])
      sonuc_listesi.extend(list(bulunanlar))
    sonuc_listesi.sort(reverse=True, key=lambda x: (x[0], x[2]))
    return sonuc_listesi

  tum_kurallar = kurallari_cikar(banko_hedefler, min_basari=80.0, min_ornek=25)
  surpriz_kurallar = kurallari_cikar(
      surpriz_hedefler, min_basari=20.0, min_ornek=20
  )

  genel_ort = {
      "gol": df_analiz["Ev_Son5_Gol"].mean(),
      "korner": df_analiz["Ev_Son5_Korner"].mean(),
  }
  return df_analiz, tum_kurallar, surpriz_kurallar, takim_gecmisi, genel_ort
def turkcelestir(kural_str):
  sozluk = {
      "B365H": "MS1 Oranı",
      "B365D": "MSX Oranı",
      "B365A": "MS2 Oranı",
      "Ev_Son5_Gol": "Ev Son 5 Gol Ort.",
      "Dep_Son5_Gol": "Dep Son 5 Gol Ort.",
      "Ev_Son5_Korner": "Ev Son 5 Korner Ort.",
      "Dep_Son5_Korner": "Dep Son 5 Korner Ort.",
      " and ": " VE ",
  }
  for k, v in sozluk.items():
    kural_str = kural_str.replace(k, v)
  return kural_str


def takim_bul(isim, takim_sozlugu):
  if isim in takim_sozlugu:
    return isim
  eslesmeler = difflib.get_close_matches(
      isim, list(takim_sozlugu.keys()), n=1, cutoff=0.6
  )
  return eslesmeler[0] if eslesmeler else None


st.title("⚽ Algoritmik İddaa Örüntü & Sürpriz Analiz Paneli")
st.markdown(
    "Geçmiş binlerce maçtaki **%80 - %100 tutarlılıktaki banko kuralları** ve"
    " **yüksek oranlı (+6 Gol, 3.5 Üst, 12+ Korner) sürpriz örüntülerini**"
    " otomatik yakalar."
)

with st.spinner(
    "Geçmiş maç veritabanı, banko ve sürpriz kuralları taranıyor..."
):
  df_analiz, tum_kurallar, surpriz_kurallar, takim_gecmisi, genel_ort = (
      modeli_hazirla()
  )

st.sidebar.header("⚙️ Ana Filtreler")
min_yuzde_filtre = st.sidebar.slider("Banko Minimum Yüzde (%)", 80, 100, 85)
min_orneklem_filtre = st.sidebar.slider("Minimum Benzer Maç Sayısı", 20, 100, 25)

tum_tahmin_turleri = sorted(list(set([str(k[3]) for k in tum_kurallar])))
secilen_turler = st.sidebar.multiselect(
    "🎯 Gösterilecek Banko Tahminler",
    options=tum_tahmin_turleri,
    default=tum_tahmin_turleri,
)

st.sidebar.markdown("---")
st.sidebar.header("⚡ Sürpriz Avcısı Ayarı")
min_surpriz_yuzde = st.sidebar.slider("Sürpriz Minimum Yüzde (%)", 20, 75, 25)

tab1, tab2, tab3 = st.tabs([
    "🚀 Güncel Bülten (Banko Fırsatlar)",
    "⚡ Sürpriz Avcısı (+6 Gol / 3.5 Üst / 12+ Korner)",
    "📊 Keşfedilen Tüm Tarihsel Kurallar",
])

with tab1:
  st.subheader("📋 Güncel Bülten Analizi")
  yuklenen_dosya = st.file_uploader(
      "İsteğe bağlı: Farklı bir bülten (.xlsx veya .csv) yüklemek isterseniz"
      " buraya sürükleyin (Boş bırakırsanız GitHub'daki kayıtlı bülten"
      " otomatik analiz edilir)",
      type=["xlsx", "csv"],
  )

  bulten_df = None
  if yuklenen_dosya is not None:
    if yuklenen_dosya.name.endswith(".csv"):
      bulten_df = pd.read_csv(
          yuklenen_dosya,
          sep=None,
          engine="python",
          on_bad_lines="skip",
          encoding="latin1",
      )
    else:
      bulten_df = pd.read_excel(yuklenen_dosya)
  elif os.path.exists("fixtures.xlsx"):
    bulten_df = pd.read_excel("fixtures.xlsx")
    st.info(
        "📂 GitHub deponuzdaki kayıtlı **fixtures.xlsx** bülteni otomatik"
        " yüklendi."
    )
  elif os.path.exists("fixtures.csv"):
    bulten_df = pd.read_csv(
        "fixtures.csv",
        sep=None,
        engine="python",
        on_bad_lines="skip",
        encoding="latin1",
    )
    st.info(
        "📂 GitHub deponuzdaki kayıtlı **fixtures.csv** bülteni otomatik"
        " yüklendi."
    )

  if bulten_df is not None:
    bulten_df.columns = [str(c).strip() for c in bulten_df.columns]

    if "Oran_1" not in bulten_df.columns:
      oran_gruplari = [
          ("B365H", "B365D", "B365A"),
          ("AvgH", "AvgD", "AvgA"),
          ("PSH", "PSD", "PSA"),
          ("MaxH", "MaxD", "MaxA"),
          ("BWH", "BWD", "BWA"),
          ("IWH", "IWD", "IWA"),
      ]
      bulten_df["Oran_1"] = np.nan
      bulten_df["Oran_X"] = np.nan
      bulten_df["Oran_2"] = np.nan

      for h_col, d_col, a_col in oran_gruplari:
        if (
            h_col in bulten_df.columns
            and d_col in bulten_df.columns
            and a_col in bulten_df.columns
        ):
          bulten_df["Oran_1"] = bulten_df["Oran_1"].fillna(
              pd.to_numeric(bulten_df[h_col], errors="coerce")
          )
          bulten_df["Oran_X"] = bulten_df["Oran_X"].fillna(
              pd.to_numeric(bulten_df[d_col], errors="coerce")
          )
          bulten_df["Oran_2"] = bulten_df["Oran_2"].fillna(
              pd.to_numeric(bulten_df[a_col], errors="coerce")
          )
    if bulten_df["Oran_1"].isna().all():
      st.error(
          "Dosyada oran sütunu bulunamadı! Dosyadaki sütunlar:"
          f" {list(bulten_df.columns)}"
      )
    else:
      gerekli_bulten = ["HomeTeam", "AwayTeam", "Oran_1", "Oran_X", "Oran_2"]
      for col in ["Oran_1", "Oran_X", "Oran_2"]:
        bulten_df[col] = pd.to_numeric(bulten_df[col], errors="coerce")
      bulten_df = (
          bulten_df.dropna(subset=gerekli_bulten).copy().reset_index(drop=True)
      )

      ev_g_list, dep_g_list, ev_k_list, dep_k_list = [], [], [], []
      for idx, row in bulten_df.iterrows():
        ev = takim_bul(str(row["HomeTeam"]).strip(), takim_gecmisi)
        dep = takim_bul(str(row["AwayTeam"]).strip(), takim_gecmisi)

        ev_g_list.append(
            np.mean(takim_gecmisi[ev]["attigi_gol"][-5:])
            if ev and len(takim_gecmisi[ev]["attigi_gol"]) >= 5
            else genel_ort["gol"]
        )
        dep_g_list.append(
            np.mean(takim_gecmisi[dep]["attigi_gol"][-5:])
            if dep and len(takim_gecmisi[dep]["attigi_gol"]) >= 5
            else genel_ort["gol"]
        )
        ev_k_list.append(
            np.mean(takim_gecmisi[ev]["attigi_korner"][-5:])
            if ev and len(takim_gecmisi[ev]["attigi_korner"]) >= 5
            else genel_ort["korner"]
        )
        dep_k_list.append(
            np.mean(takim_gecmisi[dep]["attigi_korner"][-5:])
            if dep and len(takim_gecmisi[dep]["attigi_korner"]) >= 5
            else genel_ort["korner"]
        )

      bulten_df["B365H"] = bulten_df["Oran_1"].astype(float)
      bulten_df["B365D"] = bulten_df["Oran_X"].astype(float)
      bulten_df["B365A"] = bulten_df["Oran_2"].astype(float)
      bulten_df["Ev_Son5_Gol"] = ev_g_list
      bulten_df["Dep_Son5_Gol"] = dep_g_list
      bulten_df["Ev_Son5_Korner"] = ev_k_list
      bulten_df["Dep_Son5_Korner"] = dep_k_list

      sonuclar = []
      aktif_kurallar = [
          k
          for k in tum_kurallar
          if float(k[0]) >= min_yuzde_filtre
          and int(k[2]) >= min_orneklem_filtre
          and str(k[3]) in secilen_turler
      ]

      for yuzde, tutan, toplam, tahmin, kural_str in aktif_kurallar:
        eslesen_maclar = bulten_df.query(kural_str)
        for idx, row in eslesen_maclar.iterrows():
          lig_bilgisi = row["Div"] if "Div" in bulten_df.columns else "-"
          tarih_bilgisi = (
              str(row["Date"]).split(" ")[0]
              if "Date" in bulten_df.columns
              else "-"
          )
          saat_bilgisi = (
              str(row["Time"])[:5]
              if "Time" in bulten_df.columns and pd.notna(row["Time"])
              else "-"
          )
          sonuclar.append({
              "Lig": lig_bilgisi,
              "Tarih": tarih_bilgisi,
              "Saat": saat_bilgisi,
              "Maç": f"{row['HomeTeam']} - {row['AwayTeam']}",
              "Oranlar (1-X-2)": (
                  f"{row['Oran_1']:.2f} / {row['Oran_X']:.2f} /"
                  f" {row['Oran_2']:.2f}"
              ),
              "Yakalanan Tahmin": tahmin,
              "Başarı Oranı (%)": f"%{yuzde}",
              "Geçmiş Örneklem": f"{tutan}/{toplam} Maç",
              "Uyan Kural Detayı": turkcelestir(kural_str),
          })

      if sonuclar:
        sonuc_df = pd.DataFrame(sonuclar).drop_duplicates(
            subset=["Maç", "Yakalanan Tahmin"]
        )
        st.success(
            f"🎯 {len(bulten_df)} maç tarandı ve yüksek olasılıklı"
            f" **{len(sonuc_df)} banko fırsat** saniyeler içinde yakalandı!"
        )
        st.dataframe(sonuc_df, use_container_width=True)

        out_buffer = io.BytesIO()
        with pd.ExcelWriter(out_buffer, engine="openpyxl") as writer:
          sonuc_df.to_excel(writer, index=False, sheet_name="Banko_Firsatlar")
        st.download_button(
            label="📥 Banko Sonuçları Excel Olarak İndir",
            data=out_buffer.getvalue(),
            file_name="yakalanan_banko_firsatlar.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
      else:
        st.warning(
            "Seçili banko filtrelerinde eşleşme bulunamadı. Sol menüden"
            " minimum yüzdeyi düşürebilirsiniz."
        )

      surpriz_sonuclar = []
      aktif_surprizler = [
          k
          for k in surpriz_kurallar
          if float(k[0]) >= min_surpriz_yuzde
          and int(k[2]) >= min_orneklem_filtre
      ]
      for yuzde, tutan, toplam, tahmin, kural_str in aktif_surprizler:
        eslesen_maclar = bulten_df.query(kural_str)
        for idx, row in eslesen_maclar.iterrows():
          lig_bilgisi = row["Div"] if "Div" in bulten_df.columns else "-"
          tarih_bilgisi = (
              str(row["Date"]).split(" ")[0]
              if "Date" in bulten_df.columns
              else "-"
          )
          saat_bilgisi = (
              str(row["Time"])[:5]
              if "Time" in bulten_df.columns and pd.notna(row["Time"])
              else "-"
          )
          surpriz_sonuclar.append({
              "Lig": lig_bilgisi,
              "Tarih": tarih_bilgisi,
              "Saat": saat_bilgisi,
              "Maç": f"{row['HomeTeam']} - {row['AwayTeam']}",
              "Oranlar (1-X-2)": (
                  f"{row['Oran_1']:.2f} / {row['Oran_X']:.2f} /"
                  f" {row['Oran_2']:.2f}"
              ),
              "Sürpriz Tahmin": tahmin,
              "Gerçekleşme (%)": f"%{yuzde}",
              "Geçmiş Örneklem": f"{tutan}/{toplam} Maç",
              "Uyan Kural Detayı": turkcelestir(kural_str),
          })
      st.session_state["surpriz_df"] = (
          pd.DataFrame(surpriz_sonuclar).drop_duplicates(
              subset=["Maç", "Sürpriz Tahmin"]
          )
          if surpriz_sonuclar
          else pd.DataFrame()
      )

with tab2:
  st.subheader("⚡ Bültendeki Yüksek Oranlı Sürpriz Potansiyeli Olan Maçlar")
  st.info(
      "Not: Örneğin +6 Gol normalde maçların sadece %3'ünde görülür. Burada"
      " geçmiş benzer maçların **%25 - %50'sinde** gerçekleşmiş ekstrem"
      " maçlar listelenir."
  )
  if (
      "surpriz_df" in st.session_state
      and not st.session_state["surpriz_df"].empty
  ):
    s_df = st.session_state["surpriz_df"]
    st.success(f"🔥 Bültende **{len(s_df)} adet** sürpriz adayı yakalandı!")
    st.dataframe(s_df, use_container_width=True)

    s_buffer = io.BytesIO()
    with pd.ExcelWriter(s_buffer, engine="openpyxl") as writer:
      s_df.to_excel(writer, index=False, sheet_name="Surpriz_Maclar")
    st.download_button(
        label="📥 Sürpriz Maçları Excel Olarak İndir",
        data=s_buffer.getvalue(),
        file_name="yakalanan_surpriz_maclar.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
  else:
    st.warning(
        "Sol menüdeki 'Sürpriz Minimum Yüzde' ayarını düşürerek farklı sürpriz"
        " adaylarını inceleyebilirsiniz."
    )

with tab3:
  st.subheader(
      f"Veritabanından Çıkarılan Tüm Kurallar (Toplam {len(df_analiz)} Maç"
      " Analiz Edildi)"
  )
  kural_df = pd.DataFrame(
      tum_kurallar + surpriz_kurallar,
      columns=[
          "Başarı (%)",
          "Tutan Maç",
          "Toplam Benzer Maç",
          "Tahmin",
          "Kural Şartları",
      ],
  )
  kural_df["Kural Şartları"] = kural_df["Kural Şartları"].apply(turkcelestir)
  st.dataframe(kural_df, use_container_width=True)
