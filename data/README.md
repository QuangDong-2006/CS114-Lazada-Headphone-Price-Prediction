# Dữ liệu: tai nghe bluetooth trên Lazada Việt Nam

File: `lazada_tai_nghe_1500.csv` (UTF-8 có BOM, đọc bằng `pd.read_csv(..., encoding="utf-8-sig")`). Bản giống hệt nằm ở `raw/lazada_tai_nghe_1500.csv` (đường dẫn mà `chung.DUONG_DAN_THO` dùng). Từ điển dữ liệu: `data_dictionary_lazada.csv`.

| Mục | Giá trị |
|---|---|
| Kích thước | **1550 dòng × 80 cột**, mỗi dòng 1 sản phẩm, `item_id` không trùng |
| Nguồn | https://www.lazada.vn, tự thu thập (chỉ phục vụ học tập) |
| Từ khóa tìm kiếm (`search_query`) | tai nghe bluetooth (561), tai nghe nhét tai bluetooth (285), tai nghe không dây (284), tai nghe chụp tai bluetooth (210), tai nghe true wireless (210) |
| Thời gian thu thập | Đợt 1: 13/11/2026 (444 sp) · Đợt 2: 19/11/2026 (1106 sp) · cào lại trang chi tiết + lấy lại JSON tìm kiếm: 28–29/11/2026 |
| Cập nhật bản này | 29/11/2026 – đã sửa thiếu dữ liệu đợt 2 và đồng nhất 2 đợt |

## Bộ chính thức 1500 dòng

```python
df = pd.read_csv("data/lazada_tai_nghe_1500.csv", encoding="utf-8-sig")
chinh_thuc = df[(df.la_tai_nghe == 1) & (df.co_chi_tiet == 1) & (df.trung_lap == 0)]   # 1500 dòng
```

## Cột cờ và ghi chú (thêm trong bản 29/11)

| Cột | Ý nghĩa |
|---|---|
| `dot_thu_thap` | 1 = đợt 1 (444 sp, danh sách từ JSON tìm kiếm); 2 = đợt 2 (1106 sp) |
| `co_chi_tiet` | 1 = có dữ liệu trang chi tiết (1513 dòng); 0 = chỉ có dữ liệu trang tìm kiếm (33 timeout + 4 chỉ xem trên app) |
| `la_tai_nghe` | 1 = là tai nghe (cả 1550 dòng) |
| `danh_muc_sai` | 1 = shop chọn danh mục không thuộc "Các loại tai nghe" (37 dòng, vẫn là tai nghe) |
| `trung_lap` | 1 = trùng tên + shop với một dòng phía trên (13 dòng) → bỏ khi phân tích |
| `location_nhom` | nơi gửi chuẩn hóa: TP.HCM / Hà Nội / Tỉnh khác / Nước ngoài |
| `ghi_chu_sua` | các giá trị được điền/suy ra khi sửa dữ liệu (minh bạch nguồn) |
| `detail_status` | `ok` (48, từ API, có `star_1..5`), `ok_dom` (1465, đọc giao diện), `timeout` (33), `app_only` (4) |

## Đã sửa gì so với bản 25/11

- Đợt 2 lúc đầu lấy danh sách từ **chữ trên thẻ sản phẩm** (JSON tìm kiếm bị reCAPTCHA ngày 19/11) nên thiếu id, thương hiệu, LazMall, freeship, tồn kho. Bản này đã **lấy lại JSON trang tìm kiếm** (cùng nguồn đợt 1) cho 788/1106 sản phẩm đợt 2.
- 318 sản phẩm đợt 2 không còn trên trang tìm kiếm: LazMall suy từ cam kết "100% chính hãng" (kiểm chứng trùng JSON 99,1%), thương hiệu tìm trong tên / "No Brand" khi trang không khai; ghi rõ trong `ghi_chu_sua`.
- Cào lại 149 trang chi tiết bị timeout (còn 33). Bảo hành tách từ mục "Đổi trả và Bảo hành" ("Không áp dụng chính sách bảo hành" → 0 tháng).
- Đồng nhất: thời gian cùng múi giờ VN, điểm sao 1 chữ số lẻ, số nguyên không còn ".0", thống nhất viết hoa thương hiệu.

## Tỉ lệ thiếu cột chính (%)

| Cột | Đợt 1 | Đợt 2 |
|---|---|---|
| price | 0 | 0 |
| brand | 0 | 1,8 |
| is_lazmall | 0 | 2,7 |
| review_count | 0 | 0 |
| sold_num | 8,8 | 9,2 |
| original_price / discount_pct | 4,7 | 11,8 |
| product_type | 0,7 | 3,1 |
| positive_seller_rating | 1,1 | 4,8 |
| warranty_months | 4,1 | 3,1 |
| rating_score | 5,6 | 47,3 (sản phẩm chưa có đánh giá → không có điểm) |
| bluetooth_version_num | 14,6 | 30,8 |
| waterproof | 43,9 | 58,8 |
| battery_hours_num | 61,3 | 72,0 |

## Lưu ý / hạn chế
- Giá, % giảm, lượt bán, số đánh giá là ảnh chụp ngày **13/11** (đợt 1) và **19/11** (đợt 2).
- Thông số (Bluetooth, pin, chống nước, trở kháng) do shop tự khai, thiếu nhiều; `battery_hours_num` có ngoại lai tới vài trăm giờ.
- Không dùng phân tích: `chat_response_rate` (trống), `is_sponsored` / `in_stock` / `is_freeship` (hằng số), `star_1..5` (chỉ 48 dòng), các cột id và chuỗi gốc — xem cột `dung_phan_tich` trong từ điển.
- `seller_id`, `shop_id`, `category_ids`, `brand_id`, `sku_id` vẫn trống ở 28,8% dòng đợt 2 (không khớp JSON) – chỉ là mã số.
- `price` lệch phải mạnh → cân nhắc log(price) khi huấn luyện mô hình.
- `lazada_sach.csv` đã tạo lại từ bản này (29/11) bằng `notebooks/01_chuan_bi_du_lieu.ipynb`: **1544 dòng × 86 cột**. Đồ án ML dùng file này (đọc bằng `chung.doc_du_lieu_sach()`), không dùng bộ lọc "1500 dòng" ở trên.
- `shipping_fee` trong file thô có **98 dòng sai** (bộ cào lấy nhầm mốc "Miễn phí vận chuyển khi mua từ 529.000 ₫" khi phí là "Miễn phí"); `n_variants` có 17 dòng bị nhân bình phương (tới 676). Cả hai đã sửa trong `lazada_sach.csv` (luật C7, C8 của `chung.lam_sach`).
- `pd.read_csv` thường vẫn đọc các cột mã số thành số thực (`123.0`) vì có ô trống → dùng `chung.doc_du_lieu_tho()`.
- Không chứa thông tin cá nhân người mua; tên shop, giá, đánh giá là thông tin công khai trên trang.
