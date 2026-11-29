"""Hàm dùng chung cho đồ án ML dự đoán giá tai nghe Bluetooth (Lazada).

Người 1 giữ file này; mọi thay đổi báo Người 1.
Hiện có: B0 (bài toán, thang đo), B1 (doc_du_lieu_tho, doc_dom, lam_sach, doc_du_lieu_sach).
B3 (tao_preprocessor) và B5 (danh_gia_cv) sẽ thêm sau.
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

# ---------------------------------------------------------------- B0: bài toán
RANDOM_STATE = 42
TARGET = "log_price"          # log10(price), đơn vị gốc: VNĐ
NGUONG_SAI_TUONG_DOI = 0.20   # "đoán trúng" = sai dưới 20% giá thật

# Các cột KHÔNG được làm đặc trưng: sản phẩm mới đăng chưa có, hoặc chứa đáp án.
COT_RO_RI = [
    "price", "original_price", "discount_raw",          # giá gốc x giảm giá = giá
    "rating_score", "review_count", "sold_raw", "sold_num",
    "rating_avg_detail", "rating_count_detail",
    "star_1", "star_2", "star_3", "star_4", "star_5",
    "repurchase_rate", "returning_customers",
    "reviews_with_media", "review_tag_repurchase", "review_tags_raw",
    "search_page", "rank_in_page",                       # thứ hạng phụ thuộc lượt bán
]


# ---------------------------------------------------------------- B1: làm sạch
DUONG_DAN_THO = "data/raw/lazada_tai_nghe_1500.csv"
DUONG_DAN_SACH = "data/lazada_sach.csv"
THU_MUC_DOM = "data/raw/details_dom"          # trang chi tiết thô (JSON) do Agent đọc
LOAI_TAI_NGHE = [
    "Tai nghe không dây", "Tai nghe chụp tai cỡ lớn", "Tai nghe nhét tai",
    "Tai nghe hở tai", "Tai nghe chụp tai", "Tai nghe một bên kèm mic",
]
# Cột mã số: phải đọc dạng chuỗi. Đọc dạng số thì cột có ô trống bị đổi sang float và lưu ra "123.0".
COT_ID = ["item_id", "sku_id", "brand_id", "seller_id", "shop_id"]

# Ngưỡng ngoại lệ giá = hàng rào Tukey 3×IQR trên log10(price) của bộ thô (dẫn chứng ở notebook B1.2):
# 10**(Q1 - 3·IQR) ≈ 2.921 đ, 10**(Q3 + 3·IQR) ≈ 20.141.427 đ → làm tròn. Cố định thành hằng số
# để không phụ thuộc cách chia dữ liệu. Chỉ loại 1 dòng (Kinera 77,2 triệu).
GIA_MIN, GIA_MAX = 3_000, 20_000_000

# Giá trị giữ chỗ (shop không khai) → coi là trống. So khớp NGUYÊN Ô, sau khi strip.
GIA_TRI_RONG = {"info unavailable", "default", "khác", "không áp dụng", "no", "not rated",
                "none", "n/a", "na", "-", "không", "null", ""}
COT_THONG_SO_CHU = ["bluetooth_version", "battery_hours", "waterproof", "model", "connection",
                    "driver_type", "impedance", "warranty", "warranty_type"]
# Tên thương hiệu thực chất là "không thương hiệu" (đã đọc toàn bộ giá trị brand)
BRAND_KHONG_TH = {"no brand", "nobard", "oem", "tws"}
# Khoảng hợp lệ của thông số (ngoài khoảng → trống, để Imputer điền ở B3). Dẫn chứng ở notebook B1.4
KHOANG_HOP_LE = {
    "bluetooth_version_num": (4.0, 6.1),   # chuẩn Bluetooth SIG; 1 / 3 / 7.1 không phải phiên bản BT của tai nghe 2026
    "battery_hours_num": (1, 100),         # tai nghe chụp tai flagship tối đa ~80–100 h; 0 h vô nghĩa
    "impedance_ohm": (4, 200),             # tai nghe Bluetooth 16–64 Ω; 300 Ω là thông số tai nghe có dây
    "warranty_months": (0, 60),
    "shipping_fee": (0, 100_000),          # phí đọc đúng từ DOM tối đa 84.600 đ; 1.928.000 đ là lỗi nhập
}

# driver_type: gộp song ngữ về một tên; token không có trong bảng (tên shop, size áo…) là rác.
# Ô có hai loại driver khác nhau (vd "Planar,Năng động") → Hybrid.
DRIVER_CHUAN = {
    "năng động": "Dynamic", "dynamic": "Dynamic", "dynamic driver": "Dynamic", "động lực học": "Dynamic",
    "loa động cơ": "Dynamic", "13mm drivers": "Dynamic",
    "balanced armature": "Balanced Armature", "cánh tay cân bằng": "Balanced Armature",
    "electrostatic": "Electrostatic", "tĩnh điện": "Electrostatic",
    "planar": "Planar", "phẳng": "Planar",
    "hybrid": "Hybrid", "công nghệ lai": "Hybrid",
    "bone conduction": "Bone Conduction", "dẫn truyền qua xương": "Bone Conduction",
    "tai nghe dẫn truyền xương": "Bone Conduction",
    "nguyên lý giọng hát không khí": "Air Conduction",
}

# Hãng tai nghe đã biết + các cách viết trong tên sản phẩm (dùng cho luật C5: brand gắn sai / trống).
# Khóa = tên brand chuẩn; giá trị = các chuỗi nhận diện trong tên (viết thường, khớp nguyên từ).
HANG_TAI_NGHE = {
    "Sony": ["sony"], "JBL": ["jbl"], "Sennheiser": ["sennheiser"], "Bose": ["bose"],
    "Apple": ["airpods"], "Samsung": ["galaxy buds"], "Beats": ["beats"], "Marshall": ["marshall"],
    "Jabra": ["jabra"], "Shokz": ["shokz"], "Anker": ["soundcore", "anker"],
    "Xiaomi": ["redmi buds", "xiaomi buds"], "Huawei": ["freebuds"], "OPPO": ["oppo enco"],
    "Edifier": ["edifier"], "QCY": ["qcy"], "hoco": ["hoco"], "BASEUS": ["baseus"],
    "Lenovo": ["lenovo", "thinkplus"], "Haylou": ["haylou"], "KZ": ["kz"],
    "Attack Shark": ["attack shark"], "Audio-Technica": ["audio-technica", "audio technica"],
    "Skullcandy": ["skullcandy"], "Sudio": ["sudio"], "Soundpeats": ["soundpeats"],
    "UGREEN": ["ugreen"], "Havit": ["havit"], "Remax": ["remax"], "Philips": ["philips"],
    "Panasonic": ["panasonic"], "JVC": ["jvc"], "1MORE": ["1more"], "Moondrop": ["moondrop"],
    "Tribit": ["tribit"], "Nothing": ["nothing ear"], "Realme": ["realme buds"],
}
# Brand có tên khác trong tên sản phẩm (đã đọc các dòng brand không xuất hiện trong tên)
CACH_VIET_BRAND = {"vitog": ["vtuoge"]}
# Tên hãng nằm trong ngữ cảnh "tương thích với ..." không phải hãng của sản phẩm: có từ chỉ tương thích
# trong 6 từ trước đó, hoặc nằm trong danh sách điện thoại ("... Xiaomi Huawei Oppo Vivo Sony Samsung")
_TU_TUONG_THICH = r"(cho|với|dành|tương thích|compatible|for|thay thế|như|giống|kiểu)\W*(\w+\W+){0,6}$"
_DS_DIEN_THOAI = r"(iphone|android|ios|samsung|xiaomi|huawei|oppo|vivo|redmi|honor|realme)\W+(\w+\W+){0,2}$"


def _chuan_hoa_chuoi(s):
    """Unicode NFC, bỏ BOM, đổi \\xa0/tab/xuống dòng thành dấu cách, gộp khoảng trắng thừa."""
    return (s.str.normalize("NFC")
             .str.replace("[\ufeff\u200b\u200c\u200d]", "", regex=True)
             # li\u1ec7t k\u00ea \xa0 t\u01b0\u1eddng minh: v\u1edbi ki\u1ec3u chu\u1ed7i pyarrow (pandas \u2265 3, regex RE2) \s kh\u00f4ng kh\u1edbp \xa0.
             # Chu\u1ed7i th\u01b0\u1eddng (kh\u00f4ng r"") \u0111\u1ec3 Python ch\u00e8n s\u1eb5n k\u00fd t\u1ef1, v\u00ec RE2 kh\u00f4ng hi\u1ec3u c\u00e1ch vi\u1ebft \uXXXX.
             .str.replace("[\\s\xa0\u2007\u202f]+", " ", regex=True).str.strip())


def doc_du_lieu_tho(duong_dan=DUONG_DAN_THO):
    """Đọc CSV thô với các cột mã số ở dạng chuỗi (tránh lỗi '123.0')."""
    return pd.read_csv(duong_dan, dtype={c: "string" for c in COT_ID})


def doc_du_lieu_sach(duong_dan=DUONG_DAN_SACH):
    """Đọc lazada_sach.csv; cả nhóm dùng hàm này thay cho pd.read_csv trực tiếp."""
    return pd.read_csv(duong_dan, dtype={c: "string" for c in COT_ID})


def _phi_ship_tu_chu(van_ban):
    """'... phí vận chuyển 32.700 ₫' → 32700; '... phí vận chuyển Miễn phí' → 0; không thấy → NaN."""
    m = re.search(r"phí vận chuyển\s+(Miễn phí|[\d.]+\s*₫)", van_ban or "")
    if not m:
        return np.nan
    return 0.0 if m.group(1).startswith("Miễn") else float(re.sub(r"\D", "", m.group(1)))


def doc_dom(thu_muc=THU_MUC_DOM):
    """Đọc mọi file trang chi tiết thô trong details_dom/.

    Trả về DataFrame (index = item_id): phi_ship_dom (phí đọc lại đúng từ dòng 'phí vận chuyển'),
    nguong_freeship (các mốc 'Miễn phí vận chuyển khi mua từ N ₫' xuất hiện ở trang đó).
    Một sản phẩm cào nhiều lần thì lấy lần sau cùng (theo thứ tự tên file).
    """
    ban_ghi = {}
    for f in sorted(glob.glob(os.path.join(thu_muc, "*chitiet_*.json"))):
        if "STATUS" in os.path.basename(f):
            continue
        with open(f, encoding="utf-8") as fh:
            du_lieu = json.load(fh)
        for item_id, v in du_lieu.items():
            if isinstance(v, dict) and v.get("delivery"):
                ban_ghi[str(item_id)] = v["delivery"]
    dom = pd.DataFrame({"delivery": pd.Series(ban_ghi, dtype="object")})
    dom.index.name = "item_id"
    dom["phi_ship_dom"] = dom["delivery"].map(_phi_ship_tu_chu)
    dom["nguong_freeship"] = dom["delivery"].map(
        lambda t: [float(re.sub(r"\D", "", x)) for x in re.findall(r"khi mua từ\s+([\d.]+)\s*₫", t)])
    return dom


def _dem_phan_loai(chuoi):
    """Tách variant_names 'A | B | C' → (số mục, số mục khác nhau, mỗi mục lặp đúng 2 lần?)."""
    muc = [p.strip() for p in str(chuoi).split(" | ") if p.strip()] if isinstance(chuoi, str) else []
    dem = pd.Series(muc, dtype="object").value_counts()
    return len(muc), len(dem), bool(len(dem) >= 2 and (dem == 2).all())


def _hang_trong_ten(ten):
    """Hãng tai nghe đã biết được nêu trong tên như hãng của sản phẩm (bỏ qua 'tương thích với X').
    Trả về tên hãng chuẩn, hoặc None nếu không có / có nhiều hơn một hãng."""
    ten_thuong = ten.lower()
    tim = set()
    for hang, cach_viet in HANG_TAI_NGHE.items():
        for cv in cach_viet:
            for m in re.finditer(r"(?<![a-z0-9])" + re.escape(cv) + r"(?![a-z0-9])", ten_thuong):
                truoc = ten_thuong[:m.start()]
                if not (re.search(_TU_TUONG_THICH, truoc) or re.search(_DS_DIEN_THOAI, truoc)):
                    tim.add(hang)
    return tim.pop() if len(tim) == 1 else None


def _brand_co_trong_ten(brand, ten):
    """Brand hiện tại có xuất hiện trong tên không (kể cả cách viết khác đã biết, bỏ dấu cách)."""
    b, t = brand.lower(), ten.lower()
    cach_viet = HANG_TAI_NGHE.get(brand, []) + CACH_VIET_BRAND.get(brand, []) + [b, b.replace(" ", "")]
    return any(cv and cv in t for cv in cach_viet)


def lam_sach(raw, dom=None):
    """Luật làm sạch B1. Mọi luật chỉ dùng thông tin của chính dòng đó (ngưỡng là hằng số cố định,
    DOM là trang chi tiết của chính sản phẩm đó), nên làm trước khi chia train/test mà không rò rỉ.
    B1 chỉ sửa cái SAI; chọn cột, điền khuyết, cắt trần, log thuộc B2/B3.

    raw: bảng thô (nên đọc bằng doc_du_lieu_tho()).
    dom: kết quả doc_dom(); None thì bỏ qua phần đọc lại phí ship từ trang chi tiết (luật C8a).

    Trả về (df_sach, nhat_ky_dong, nhat_ky_sua):
      - nhat_ky_dong: list (bước, số dòng bỏ, số dòng còn)
      - nhat_ky_sua : list (bước, cột, số ô bị sửa) cho các luật sửa giá trị, không bỏ dòng
    """
    df = raw.copy()
    nhat_ky_dong = [("0. Dữ liệu thô", 0, len(df))]
    nhat_ky_sua = []

    def ghi_dong(buoc, truoc):
        nhat_ky_dong.append((buoc, truoc - len(df), len(df)))

    def ghi_sua(buoc, cot, mask):
        nhat_ky_sua.append((buoc, cot, int(np.asarray(mask).sum())))

    def thay(buoc, cot, mask, gia_tri):
        """Gán gia_tri vào các ô mask (chỉ đếm ô thật sự đổi) và ghi nhật ký."""
        mask = pd.Series(mask, index=df.index).fillna(False).astype(bool)
        moi = pd.Series(gia_tri, index=df.index) if np.ndim(gia_tri) else gia_tri
        cu = df[cot].copy()
        df.loc[mask, cot] = moi[mask] if np.ndim(gia_tri) else gia_tri
        doi = mask & ~((cu == df[cot]) | (cu.isna() & df[cot].isna()))
        ghi_sua(buoc, cot, doi)

    # ================================================================ A. Chuẩn hóa định dạng
    # A0. Mã số về chuỗi số nguyên (phòng khi raw đọc bằng pd.read_csv thường: "123.0" → "123")
    for c in COT_ID:
        cu = df[c].copy()
        df[c] = df[c].astype("string").str.replace(r"\.0$", "", regex=True)
        ghi_sua("A0. Mã số dạng chuỗi (bỏ đuôi .0)", c, (cu.astype("string") != df[c]).fillna(False))

    # A1. Mọi cột chữ: NFC, bỏ BOM, \xa0, tab, khoảng trắng thừa
    for c in df.select_dtypes(include=["object", "string"]).columns.difference(COT_ID):
            cu = df[c].copy()
            df[c] = _chuan_hoa_chuoi(df[c].astype("string")).astype(object).where(df[c].notna())
            doi = (cu != df[c]) & cu.notna()
            if doi.any():
                ghi_sua("A1. Unicode NFC, bỏ BOM/\\xa0/tab/khoảng trắng thừa", c, doi)

    # A2. Giá trị giữ chỗ → trống
    for c in COT_THONG_SO_CHU:
        thay("A2. Giá trị giữ chỗ → trống", c, df[c].str.lower().isin(GIA_TRI_RONG), np.nan)

    # A3. Tên shop: gộp các cách viết chỉ khác hoa/thường (quan trọng cho GroupKFold theo shop)
    khoa = df["seller_name"].str.lower()
    chuan = df.groupby(khoa)["seller_name"].agg(lambda s: s.value_counts().index[0])
    thay("A3. Gộp cách viết tên shop", "seller_name", df["seller_name"].notna(), khoa.map(chuan))

    # A4. Nơi bán: cùng một nơi, hai cách ghi
    thay("A4. Gộp tên nơi bán", "location", df["location"].eq("Hồ Chí Minh"), "Thành phố Hồ Chí Minh")

    # ================================================================ B. Bỏ dòng
    n = len(df); df = df.drop_duplicates("item_id"); ghi_dong("1. Bỏ trùng item_id", n)

    # Cùng shop đăng lại y hệt (cùng tên, cùng giá) dưới item_id khác → bản sao, giữ bản đầu.
    # seller trống (timeout) vẫn so được: cặp trống trùng tên + giá được cào cách nhau vài giây.
    # Cùng tên + shop nhưng KHÁC giá thì giữ (cột trung_lap của bộ thô đánh dấu cả các dòng này).
    n = len(df)
    df = df.drop_duplicates(["name", "seller_name", "price"], keep="first")
    ghi_dong("2. Bỏ tin đăng trùng (cùng tên + shop + giá)", n)

    n = len(df); df = df[df["price"].between(GIA_MIN, GIA_MAX)]
    ghi_dong(f"3. Bỏ ngoại lệ giá (ngoài {GIA_MIN:,} – {GIA_MAX:,} đ)", n)
    # Không bỏ dòng nào vì "không phải tai nghe": đã đọc tên mọi dòng, tất cả đều là tai nghe
    # Bluetooth; không có tai nghe chỉ có dây (notebook B1.2).
    df = df.copy()

    # ================================================================ C. Sửa giá trị sai
    # C1. product_type ngoài danh mục tai nghe (shop chọn sai danh mục) → trống + cờ
    sai = df["product_type"].notna() & ~df["product_type"].isin(LOAI_TAI_NGHE)
    df["sai_danh_muc"] = sai.astype(int)
    thay("C1. product_type sai danh mục → trống", "product_type", sai, np.nan)

    # C2. Thông số ghi nhầm đại lượng
    thay("C2. Trở kháng ghi nhầm đơn vị (mm, dB) → trống", "impedance_ohm",
         df["impedance"].str.contains(r"mm|dB", case=False, na=False), np.nan)   # cỡ driver / độ nhạy
    thay("C2. Giờ pin là thời gian chờ → trống", "battery_hours_num",
         df["battery_hours"].str.contains(r"chờ|standby", case=False, na=False), np.nan)

    # C3. Ngoài khoảng hợp lệ → trống (shipping_fee làm ở C8 sau khi đọc lại DOM)
    for c, (lo, hi) in KHOANG_HOP_LE.items():
        if c != "shipping_fee":
            thay(f"C3. Ngoài khoảng hợp lệ {lo}–{hi} → trống", c, df[c].notna() & ~df[c].between(lo, hi), np.nan)

    # C4. Thương hiệu: gộp "không thương hiệu", gộp hoa/thường
    df["brand"] = df["brand"].str.rstrip(".").str.strip()
    thay("C4. Gộp các tên 'không thương hiệu' → No Brand", "brand",
         df["brand"].str.lower().isin(BRAND_KHONG_TH), "No Brand")
    khoa = df["brand"].str.lower()
    thay("C4. Gộp cách viết thương hiệu", "brand", df["brand"].notna(),
         khoa.map(df.groupby(khoa)["brand"].agg(lambda s: s.value_counts().index[0])))

    # C5. Thương hiệu trống hoặc gắn sai → lấy từ tên sản phẩm
    #  a) Trống: tiền tố "X | ..." (khớp brand 98% khi có cả hai, notebook B1.5)
    tien_to = df["name"].str.extract(r"^([^|【\[\(]{2,30}?)\s*\|")[0].str.strip()
    thay("C5a. Brand trống ← tiền tố tên 'X | ...'", "brand",
         df["brand"].isna() & tien_to.notna() & ~tien_to.str.contains("tai nghe", case=False, na=False), tien_to)
    #  b) Brand là một hãng cụ thể (không phải No Brand) nhưng KHÔNG xuất hiện trong tên, trong khi tên
    #     nêu đúng một hãng tai nghe đã biết (không phải dạng "tương thích với X")
    #     → shop chọn nhầm brand (vd Sennheiser MOMENTUM 4 gắn OtterBox, Hoco W35 gắn 'TKT PUMPS').
    hang_ten = df["name"].map(_hang_trong_ten)
    co_brand = df["brand"].notna() & df["brand"].ne("No Brand")
    lech = co_brand & hang_ten.notna() & ~pd.Series(
        [_brand_co_trong_ten(b, t) if isinstance(b, str) else True for b, t in zip(df["brand"], df["name"])],
        index=df.index)
    df["brand_tu_ten"] = 0
    df.loc[lech, "brand_tu_ten"] = 1
    thay("C5b. Brand gắn sai ← hãng nêu trong tên", "brand", lech, hang_ten)
    #  c) Vẫn trống mà tên nêu một hãng đã biết
    m = df["brand"].isna() & hang_ten.notna()
    df.loc[m, "brand_tu_ten"] = 1
    thay("C5c. Brand trống ← hãng nêu trong tên", "brand", m, hang_ten)
    # gộp lại hoa/thường lần cuối (giá trị mới điền có thể khác cách viết)
    khoa = df["brand"].str.lower()
    df["brand"] = khoa.map(df.groupby(khoa)["brand"].agg(lambda s: s.value_counts().index[0]))

    # C6. Thông số dạng chữ
    m = df["waterproof"].str.match(r"(?i)^ip", na=False)
    thay("C6. Viết hoa mã IP", "waterproof", m, df["waterproof"].str.upper())
    # driver_type: bỏ token rác ("Cutequeen", "UK:28G/US:28F/Int:60H"…), gộp song ngữ
    def _driver(o):
        if not isinstance(o, str):
            return np.nan
        loai = {DRIVER_CHUAN[t.strip().lower()] for t in o.split(",") if t.strip().lower() in DRIVER_CHUAN}
        return np.nan if not loai else (loai.pop() if len(loai) == 1 else "Hybrid")
    thay("C6. driver_type: bỏ rác, gộp song ngữ", "driver_type", df["driver_type"].notna(),
         df["driver_type"].map(_driver))
    # bluetooth_version (chữ): bỏ token rác ("5,Nic Sheff"); cột số đã đúng
    # (ô mà cột số đã bị C3 đặt trống, vd "7.1" là âm thanh vòm, thì cột chữ cũng trống)
    bt = (df["bluetooth_version"].str.extract(r"(?<![\d.])(\d(?:\.\d)?)(?![\d.])")[0]
          .where(df["bluetooth_version_num"].notna()))
    thay("C6. bluetooth_version: bỏ token rác", "bluetooth_version", df["bluetooth_version"].notna(), bt)
    thay("C6. warranty: 'Năm' → 'năm'", "warranty", df["warranty"].notna(),
         df["warranty"].str.replace("Năm", "năm", regex=False))

    # C7. n_variants bị nhân bình phương: bộ cào đọc một nhóm phân loại hai lần (variant_names liệt kê
    #     mỗi mục đúng 2 lần) rồi nhân số mục của "hai nhóm" → 27 mục thành 676 = 26², 5 mục thành 25.
    #     Sửa: số phân loại = số mục khác nhau. Cắt trần thuộc B3.
    dem = df["variant_names"].map(_dem_phan_loai)
    so_khac, lap_doi = dem.str[1], dem.str[2]
    thay("C7. n_variants bị đếm một nhóm 2 lần → số mục khác nhau", "n_variants",
         lap_doi & df["n_variants"].gt(so_khac), so_khac.astype(float))

    # C8. shipping_fee: bộ cào lấy số ₫ ĐẦU TIÊN sau "phí vận chuyển". Khi phí là chữ "Miễn phí", số
    #     đầu tiên lại là mốc "Miễn phí vận chuyển khi mua từ 529.000 ₫" → phí 529k giả (tương quan đảo dấu).
    #  a) Có trang chi tiết: đọc lại đúng dòng phí, dùng làm giá trị chuẩn
    df["ship_tu_dom"] = 0
    if dom is not None:
        phi_dom = df["item_id"].map(dom["phi_ship_dom"])
        m = phi_dom.notna()
        df.loc[m, "ship_tu_dom"] = 1
        thay("C8a. shipping_fee ← đọc lại từ trang chi tiết", "shipping_fee", m, phi_dom)
        nguong = set(v for ds in dom["nguong_freeship"] for v in ds)
    else:
        nguong = set()
    #  b) Không có trang chi tiết: giá trị trùng một mốc freeship đã thấy trong DOM → chính là lỗi trên,
    #     phí thật là "Miễn phí" (shop Prime Supply: 62/62 trang có mốc 529k đều ghi Miễn phí)
    thay("C8b. shipping_fee = mốc freeship (không có DOM) → 0", "shipping_fee",
         df["ship_tu_dom"].eq(0) & df["shipping_fee"].isin(nguong) & df["shipping_fee"].gt(0), 0.0)
    lo, hi = KHOANG_HOP_LE["shipping_fee"]
    thay(f"C8c. shipping_fee ngoài {lo:,}–{hi:,} → trống", "shipping_fee",
         df["shipping_fee"].notna() & ~df["shipping_fee"].between(lo, hi), np.nan)

    # C9. is_lazmall trống → lấy is_authentic_guarantee. Ở đợt 1 (cào trực tiếp) hai cột trùng nhau
    #     441/441 dòng: nên dùng cột này điền chỗ trống là có cơ sở.
    thay("C9. is_lazmall trống ← is_authentic_guarantee", "is_lazmall",
         df["is_lazmall"].isna() & df["is_authentic_guarantee"].notna(), df["is_authentic_guarantee"])

    # ================================================================ D. Cờ cho các bước sau
    df["thieu_chi_tiet"] = df["detail_status"].isin(["timeout", "app_only"]).astype(int)
    df["dot_cao"] = df["crawl_time"].str[:10]
    df[TARGET] = np.log10(df["price"])
    return df.reset_index(drop=True), nhat_ky_dong, nhat_ky_sua


def ve_vnd(y_log):
    """Đổi log10(giá) về VNĐ."""
    return np.power(10.0, np.asarray(y_log, dtype=float))


# ---------------------------------------------------------------- B0: thang đo
def rmse_log(y_true_log, y_pred_log):
    """Thang đo CHÍNH: RMSE trên log10(giá). Nhỏ hơn là tốt hơn."""
    return float(np.sqrt(mean_squared_error(y_true_log, y_pred_log)))


def r2_log(y_true_log, y_pred_log):
    return float(r2_score(y_true_log, y_pred_log))


def mae_vnd(y_true_log, y_pred_log):
    """Sai số tuyệt đối trung bình, đơn vị VNĐ."""
    return float(np.mean(np.abs(ve_vnd(y_true_log) - ve_vnd(y_pred_log))))


def mape(y_true_log, y_pred_log):
    """Sai số tương đối trung bình, đơn vị %."""
    t, p = ve_vnd(y_true_log), ve_vnd(y_pred_log)
    return float(np.mean(np.abs(p - t) / t) * 100)


def ty_le_trung_20(y_true_log, y_pred_log):
    """% sản phẩm có giá dự đoán lệch dưới 20% so với giá thật."""
    t, p = ve_vnd(y_true_log), ve_vnd(y_pred_log)
    return float(np.mean(np.abs(p - t) / t < NGUONG_SAI_TUONG_DOI) * 100)


def he_so_sai(rmse_log10):
    """Diễn giải RMSE log10: giá dự đoán thường lệch khoảng x lần (nhân hoặc chia)."""
    return float(10 ** rmse_log10)


def tinh_thang_do(y_true_log, y_pred_log):
    """Trả về dict đủ 5 thang đo; tên khóa thống nhất cho cả nhóm."""
    return {
        "rmse_log": rmse_log(y_true_log, y_pred_log),
        "r2": r2_log(y_true_log, y_pred_log),
        "mae_vnd": mae_vnd(y_true_log, y_pred_log),
        "mape_pct": mape(y_true_log, y_pred_log),
        "trung_20_pct": ty_le_trung_20(y_true_log, y_pred_log),
    }
