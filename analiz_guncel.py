from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore", message="Workbook contains no default style")
KLASOR = Path(__file__).resolve().parent


def normalize_text(text):
    trans = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return str(text).translate(trans).lower()


excel_dosyalari = sorted([
    p for p in KLASOR.glob("*.xlsx")
    if not p.name.startswith("~$")
    and "tuketim" in normalize_text(p.name)
    and not normalize_text(p.stem).startswith("sonuc")
])

print("Kodun bulunduğu klasör:", KLASOR)
print("Bulunan veri dosyaları:")
for p in excel_dosyalari:
    print("-", p.name)

if not excel_dosyalari:
    raise FileNotFoundError("Klasörde tüketim verisi içeren Excel dosyası bulunamadı.")

parcalar = []
for dosya in excel_dosyalari:
    excel = pd.ExcelFile(dosya)
    if "Günlük Veriler" in excel.sheet_names:
        sheet = "Günlük Veriler"
    elif "Gunluk_Veriler" in excel.sheet_names:
        sheet = "Gunluk_Veriler"
    elif "Gerçek Zamanlı Tüketim" in excel.sheet_names:
        sheet = "Gerçek Zamanlı Tüketim"
    else:
        sheet = excel.sheet_names[0]
    temp = pd.read_excel(dosya, sheet_name=sheet)
    temp["Kaynak Dosya"] = dosya.name
    parcalar.append(temp)

# VERİ BİRLEŞTİRME VE TEMİZLEME
df = pd.concat(parcalar, ignore_index=True)
df.columns = df.columns.astype(str).str.strip()
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

tuketim_sutunu = "Tüketim Miktarı(MWh)"
if "Tarih" not in df.columns or "Saat" not in df.columns or tuketim_sutunu not in df.columns:
    raise ValueError("Beklenen sütunlar bulunamadı: Tarih, Saat, Tüketim Miktarı(MWh)")

df["Tarih"] = pd.to_datetime(df["Tarih"], dayfirst=True, errors="coerce")
df["Saat"] = pd.to_datetime(df["Saat"].astype(str), errors="coerce").dt.hour

if not pd.api.types.is_numeric_dtype(df[tuketim_sutunu]):
    df[tuketim_sutunu] = (
        df[tuketim_sutunu].astype(str)
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
df[tuketim_sutunu] = pd.to_numeric(df[tuketim_sutunu], errors="coerce")

# 2. MADDE: EKSİK VERİ ANALİZİ
eksik_veri_df = pd.DataFrame({
    "Sütun": df.columns,
    "Eksik Sayısı": [int(df[c].isna().sum()) for c in df.columns],
    "Eksik Oranı (%)": [round(float(df[c].isna().mean() * 100), 4) for c in df.columns]
})
eksik_veri_ozet = pd.DataFrame({
    "Bilgi": ["Toplam satır", "Toplam sütun", "Toplam eksik hücre", "Tekrarlı satır", "Uygulama"],
    "Değer": [len(df), len(df.columns), int(df.isna().sum().sum()), int(df.duplicated().sum()), "Eksik gözlemler modelleme veri setinden dropna() ile çıkarılmıştır."]
})

# MODEL İÇİN DEĞİŞKENLER
df = df.sort_values(["Tarih", "Saat"]).reset_index(drop=True)
df["Yıl"] = df["Tarih"].dt.year
df["Ay"] = df["Tarih"].dt.month
df["Gün"] = df["Tarih"].dt.day
df["Haftanın Günü"] = df["Tarih"].dt.weekday + 1
df["Hafta Sonu"] = df["Haftanın Günü"].isin([6, 7]).astype(int)
df["Önceki Tüketim"] = df[tuketim_sutunu].shift(1)


df["Tarih_Saat"] = df["Tarih"] + pd.to_timedelta(df["Saat"], unit="h")

# 3. MADDE: AYKIRI DEĞER ANALİZİ - IQR
q1 = df[tuketim_sutunu].quantile(0.25)
q3 = df[tuketim_sutunu].quantile(0.75)
iqr = q3 - q1
alt_sinir = q1 - 1.5 * iqr
ust_sinir = q3 + 1.5 * iqr
aykiri_mask = (df[tuketim_sutunu] < alt_sinir) | (df[tuketim_sutunu] > ust_sinir)
aykiri_sayisi = int(aykiri_mask.sum())
aykiri_orani = round(aykiri_sayisi / len(df) * 100, 4)

aykiri_ozet_df = pd.DataFrame({
    "Yöntem": ["IQR"],
    "Q1": [q1],
    "Q3": [q3],
    "IQR": [iqr],
    "Alt Sınır": [alt_sinir],
    "Üst Sınır": [ust_sinir],
    "Aykırı Değer Sayısı": [aykiri_sayisi],
    "Aykırı Değer Oranı (%)": [aykiri_orani],
    "Uygulanan İşlem": ["Aykırı değerler doğal tüketim dalgalanması olabileceği için silinmemiştir."]
})
aykiri_ornek_df = df.loc[aykiri_mask, ["Tarih", "Saat", tuketim_sutunu, "Kaynak Dosya"]].sort_values(tuketim_sutunu, ascending=False).head(30)

# REGRESYON MODELİ
reg_df = df.dropna().copy()
X = reg_df[["Yıl", "Ay", "Gün", "Saat", "Haftanın Günü", "Hafta Sonu", "Önceki Tüketim"]]
y = reg_df[tuketim_sutunu]
model = LinearRegression()
model.fit(X, y)
reg_df["Tahmin"] = model.predict(X)
reg_df["Tahmin Hatası"] = reg_df[tuketim_sutunu] - reg_df["Tahmin"]
reg_df["Mutlak Hata"] = reg_df["Tahmin Hatası"].abs()

r2 = r2_score(y, reg_df["Tahmin"])
mae = mean_absolute_error(y, reg_df["Tahmin"])
rmse = np.sqrt(mean_squared_error(y, reg_df["Tahmin"]))

yorum = "Model gerçek tüketimi çok yüksek başarıyla açıklıyor." if r2 >= 0.90 else "Model iyileştirmeye açıktır."

# 4. MADDE: EDA ÇIKTILARI
reg_df["Yıl-Ay"] = reg_df["Tarih"].dt.to_period("M").astype(str)

grafik_df = reg_df.groupby("Yıl-Ay", as_index=False).agg({tuketim_sutunu: "mean", "Tahmin": "mean"})
grafik_df = grafik_df.rename(columns={tuketim_sutunu: "Gerçek Ortalama Tüketim", "Tahmin": "Model Tahmini"})
grafik_df["Tahmin Hatası"] = grafik_df["Gerçek Ortalama Tüketim"] - grafik_df["Model Tahmini"]

tanimlayici_df = reg_df[[tuketim_sutunu, "Tahmin", "Tahmin Hatası", "Mutlak Hata"]].describe().T.reset_index().rename(columns={"index": "Değişken"})

saatlik_eda_df = reg_df.groupby("Saat", as_index=False).agg({tuketim_sutunu: ["mean", "min", "max", "std", "count"]})
saatlik_eda_df.columns = ["Saat", "Ortalama Tüketim", "Minimum", "Maksimum", "Standart Sapma", "Gözlem Sayısı"]

hafta_sonu_eda_df = reg_df.assign(Gün_Türü=np.where(reg_df["Hafta Sonu"] == 1, "Hafta Sonu", "Hafta İçi")).groupby("Gün_Türü", as_index=False).agg({tuketim_sutunu: ["mean", "min", "max", "std", "count"]})
hafta_sonu_eda_df.columns = ["Gün Türü", "Ortalama Tüketim", "Minimum", "Maksimum", "Standart Sapma", "Gözlem Sayısı"]

yillik_eda_df = reg_df.groupby("Yıl", as_index=False).agg({tuketim_sutunu: ["mean", "min", "max", "std", "count"]})
yillik_eda_df.columns = ["Yıl", "Ortalama Tüketim", "Minimum", "Maksimum", "Standart Sapma", "Gözlem Sayısı"]

aylik_eda_df = reg_df.groupby("Ay", as_index=False).agg({tuketim_sutunu: ["mean", "min", "max", "std", "count"]})
aylik_eda_df.columns = ["Ay", "Ortalama Tüketim", "Minimum", "Maksimum", "Standart Sapma", "Gözlem Sayısı"]

korelasyon_df = reg_df[["Yıl", "Ay", "Gün", "Saat", "Haftanın Günü", "Hafta Sonu", "Önceki Tüketim", tuketim_sutunu]].corr(numeric_only=True).reset_index().rename(columns={"index": "Değişken"})

katsayi_df = pd.DataFrame({"Değişken": X.columns, "Regresyon Katsayısı": model.coef_})
katsayi_df = pd.concat([pd.DataFrame({"Değişken": ["Sabit Terim"], "Regresyon Katsayısı": [model.intercept_]}), katsayi_df], ignore_index=True)

ozet_df = pd.DataFrame({
    "Metrik": ["R2", "MAE", "RMSE", "Yorum", "Aykırı Değer Sayısı", "Aykırı Değer Oranı (%)", "Toplam Gözlem Sayısı", "Modelde Kullanılan Gözlem Sayısı"],
    "Değer": [r2, mae, rmse, yorum, aykiri_sayisi, aykiri_orani, len(df), len(reg_df)]
})

eda_yorum_df = pd.DataFrame({
    "Başlık": ["Eksik Veri", "Aykırı Değer", "Saatlik Değişim", "Hafta İçi / Hafta Sonu", "Model Başarısı"],
    "Yorum": [
        "Ana tüketim verisinde eksik değer bulunmamıştır.",
        "IQR yöntemiyle aykırı değerler belirlenmiş, fakat doğal tüketim dalgalanması olabileceği için silinmemiştir.",
        "Saatlik ortalamalar tüketimin gün içinde değiştiğini göstermektedir.",
        "Hafta içi ve hafta sonu ortalamaları takvim etkisini incelemek için kullanılmıştır.",
        yorum
    ]
})

# EXCEL ÇIKTISI
cikti = KLASOR / "Sonuc_Guncel.xlsx"
with pd.ExcelWriter(cikti, engine="xlsxwriter", datetime_format="yyyy-mm-dd hh:mm", date_format="yyyy-mm-dd") as writer:
    df.to_excel(writer, sheet_name="Tum_Veriler", index=False)
    reg_df.to_excel(writer, sheet_name="Regresyon", index=False)
    grafik_df.to_excel(writer, sheet_name="Aylik_Grafik_Verisi", index=False)
    ozet_df.to_excel(writer, sheet_name="Model_Yorumu", index=False)
    eksik_veri_ozet.to_excel(writer, sheet_name="Eksik_Veri_Ozet", index=False)
    eksik_veri_df.to_excel(writer, sheet_name="Eksik_Veri_Analizi", index=False)
    aykiri_ozet_df.to_excel(writer, sheet_name="Aykiri_Deger_Analizi", index=False)
    aykiri_ornek_df.to_excel(writer, sheet_name="Aykiri_Ornekler", index=False)
    tanimlayici_df.to_excel(writer, sheet_name="Tanimlayici_Istatistik", index=False)
    saatlik_eda_df.to_excel(writer, sheet_name="Saatlik_EDA", index=False)
    aylik_eda_df.to_excel(writer, sheet_name="Aylik_EDA", index=False)
    yillik_eda_df.to_excel(writer, sheet_name="Yillik_EDA", index=False)
    hafta_sonu_eda_df.to_excel(writer, sheet_name="HaftaSonu_EDA", index=False)
    korelasyon_df.to_excel(writer, sheet_name="Korelasyon", index=False)
    katsayi_df.to_excel(writer, sheet_name="Model_Katsayilari", index=False)
    eda_yorum_df.to_excel(writer, sheet_name="EDA_Yorumlari", index=False)

    workbook = writer.book
    header_fmt = workbook.add_format({"bold": True, "font_color": "white", "bg_color": "#1F4E78", "align": "center", "valign": "vcenter", "text_wrap": True, "border": 1})
    normal_fmt = workbook.add_format({"text_wrap": True, "valign": "vcenter"})
    num_fmt = workbook.add_format({"num_format": "#,##0.00", "valign": "vcenter"})
    title_fmt = workbook.add_format({"bold": True, "font_size": 16, "font_color": "#1F4E78"})
    metric_fmt = workbook.add_format({"bold": True, "bg_color": "#D9EAF7", "border": 1})

    for sheet_name, sheet_df in {
        "Tum_Veriler": df, "Regresyon": reg_df, "Aylik_Grafik_Verisi": grafik_df, "Model_Yorumu": ozet_df,
        "Eksik_Veri_Ozet": eksik_veri_ozet, "Eksik_Veri_Analizi": eksik_veri_df, "Aykiri_Deger_Analizi": aykiri_ozet_df,
        "Aykiri_Ornekler": aykiri_ornek_df, "Tanimlayici_Istatistik": tanimlayici_df, "Saatlik_EDA": saatlik_eda_df,
        "Aylik_EDA": aylik_eda_df, "Yillik_EDA": yillik_eda_df, "HaftaSonu_EDA": hafta_sonu_eda_df,
        "Korelasyon": korelasyon_df, "Model_Katsayilari": katsayi_df, "EDA_Yorumlari": eda_yorum_df
    }.items():
        ws = writer.sheets[sheet_name]
        for col_num, value in enumerate(sheet_df.columns.values):
            ws.write(0, col_num, value, header_fmt)
            width = min(max(len(str(value)) + 3, 12), 35)
            if len(sheet_df) > 0:
                sample = sheet_df.iloc[:200, col_num].astype(str).str.len().max()
                width = min(max(width, int(sample) + 3), 38)
            ws.set_column(col_num, col_num, width, normal_fmt)
        ws.freeze_panes(1, 0)

    # Grafik sayfası
    graf = workbook.add_worksheet("Grafik")
    graf.write("B2", "Elektrik Tüketimi Model Analizi", title_fmt)
    graf.write("B4", "Model Yorumu", metric_fmt)
    graf.write("B5", yorum, normal_fmt)
    for i, (ad, deger) in enumerate([("R2", r2), ("MAE", mae), ("RMSE", rmse), ("Aykırı Değer", aykiri_sayisi), ("Aykırı Oranı (%)", aykiri_orani)], start=7):
        graf.write(i-1, 1, ad, metric_fmt)
        graf.write(i-1, 2, deger, num_fmt if isinstance(deger, float) else normal_fmt)
    graf.set_column("B:B", 28)
    graf.set_column("C:C", 18)

    # Aylık gerçek-tahmin grafiği
    chart1 = workbook.add_chart({"type": "line"})
    max_row = len(grafik_df) + 1
    chart1.add_series({"name": "Gerçek Ortalama Tüketim", "categories": ["Aylik_Grafik_Verisi", 1, 0, max_row-1, 0], "values": ["Aylik_Grafik_Verisi", 1, 1, max_row-1, 1]})
    chart1.add_series({"name": "Model Tahmini", "categories": ["Aylik_Grafik_Verisi", 1, 0, max_row-1, 0], "values": ["Aylik_Grafik_Verisi", 1, 2, max_row-1, 2]})
    chart1.set_title({"name": "Aylık Ortalama Tüketim: Gerçek ve Tahmin"})
    chart1.set_x_axis({"name": "Aylar", "interval_unit": 3})
    chart1.set_y_axis({"name": "Tüketim (MWh)"})
    chart1.set_legend({"position": "bottom"})
    graf.insert_chart("B13", chart1, {"x_scale": 1.6, "y_scale": 1.35})

    # Aylık hata grafiği
    chart2 = workbook.add_chart({"type": "line"})
    chart2.add_series({"name": "Tahmin Hatası", "categories": ["Aylik_Grafik_Verisi", 1, 0, max_row-1, 0], "values": ["Aylik_Grafik_Verisi", 1, 3, max_row-1, 3]})
    chart2.set_title({"name": "Aylık Tahmin Hatası"})
    chart2.set_x_axis({"name": "Aylar", "interval_unit": 3})
    chart2.set_y_axis({"name": "Gerçek - Tahmin"})
    chart2.set_legend({"none": True})
    graf.insert_chart("B35", chart2, {"x_scale": 1.6, "y_scale": 1.1})

    # Saatlik EDA grafiği
    chart3 = workbook.add_chart({"type": "line"})
    smax = len(saatlik_eda_df) + 1
    chart3.add_series({"name": "Ortalama Tüketim", "categories": ["Saatlik_EDA", 1, 0, smax-1, 0], "values": ["Saatlik_EDA", 1, 1, smax-1, 1]})
    chart3.set_title({"name": "Saatlere Göre Ortalama Tüketim"})
    chart3.set_x_axis({"name": "Saat"})
    chart3.set_y_axis({"name": "Tüketim (MWh)"})
    chart3.set_legend({"none": True})
    graf.insert_chart("B56", chart3, {"x_scale": 1.45, "y_scale": 1.1})

    # Hafta sonu / yıl grafikleri
    chart4 = workbook.add_chart({"type": "column"})
    hmax = len(hafta_sonu_eda_df) + 1
    chart4.add_series({"name": "Ortalama Tüketim", "categories": ["HaftaSonu_EDA", 1, 0, hmax-1, 0], "values": ["HaftaSonu_EDA", 1, 1, hmax-1, 1]})
    chart4.set_title({"name": "Hafta İçi / Hafta Sonu Ortalama Tüketim"})
    chart4.set_legend({"none": True})
    graf.insert_chart("B77", chart4, {"x_scale": 1.05, "y_scale": 1.0})

    chart5 = workbook.add_chart({"type": "column"})
    ymax = len(yillik_eda_df) + 1
    chart5.add_series({"name": "Ortalama Tüketim", "categories": ["Yillik_EDA", 1, 0, ymax-1, 0], "values": ["Yillik_EDA", 1, 1, ymax-1, 1]})
    chart5.set_title({"name": "Yıllara Göre Ortalama Tüketim"})
    chart5.set_legend({"none": True})
    graf.insert_chart("J77", chart5, {"x_scale": 1.05, "y_scale": 1.0})

print("Excel çıktısı oluşturuldu:", cikti)
print("R2:", r2, "MAE:", mae, "RMSE:", rmse, "Aykırı değer:", aykiri_sayisi)
