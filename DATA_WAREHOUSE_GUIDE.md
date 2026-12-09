# Hướng Dẫn Sử Dụng Kho Dữ Liệu (Clarity Data Warehouse)

Tài liệu này hướng dẫn chi tiết kiến trúc, cách lưu trữ tự động, đồng bộ dữ liệu cũ (ETL) và các phương thức truy xuất dữ liệu từ **Clarity Data Warehouse** (`data/clarity_warehouse.db`).

---

## 1. Kiến Trúc & Mô Hình Dữ Liệu (Star Schema)

Kho dữ liệu sử dụng **SQLite 3** ở chế độ `WAL` (`Write-Ahead Logging`) kết hợp **FTS5** (`Full-Text Search`) tại đường dẫn:
- **Database**: `data/clarity_warehouse.db`
- **Thumbnail Cache**: `outputs/wh_thumbs/*.webp`
- **Module xử lý**: `data_warehouse.py`

### Các bảng chính (Star Schema)
1. **`dim_assets`** — Lưu toàn bộ tệp tải lên (`upload`) và kết quả xử lý (`output`):
   - Định danh & chống trùng lặp: `asset_id`, `sha256` (UNIQUE), `ingest_count`
   - Đường dẫn & hiển thị: `original_filename`, `stored_filename`, `relative_path`, `url_path`, `thumbnail_url`
   - Thuộc tính media: `file_ext`, `mime_type`, `width`, `height`, `aspect_ratio`, `color_mode`, `has_alpha`, `file_size_bytes`, `file_size_kb`, `svg_path_count`
   - Phân loại & quản lý: `asset_role` (`'upload'` | `'output'`), `source_module`, `tags`, `notes`, `is_favorite`, `is_archived`, `created_at`, `last_accessed_at`
2. **`fact_pipeline_jobs`** — Lưu **Data Lineage** (truy vết nguồn gốc từ ảnh gốc → job xử lý → ảnh kết quả):
   - `job_id`, `date_key`, `module_key`, `input_asset_id`, `output_asset_id`, `preset_or_model`, `params_json`, `duration_sec`, `input_size_kb`, `output_size_kb`, `size_delta_pct`, `status`, `created_at`
3. **`dim_modules`** — Danh mục module xử lý (`enhance`, `batch_enhance`, `aspect`, `resize`, `compress`, `rmbg`, `format_convert`, `generate`, `svg_vectorize`, `svg_xml`, `manual_ingest`).
4. **`dim_date`** — Chiều thời gian (`date_key`, `year`, `quarter`, `month`, `day`, `day_of_week`, `is_weekend`) phục vụ thống kê theo ngày/tháng/quý.
5. **`dim_assets_fts`** — Bảng ảo FTS5 tự động đồng bộ qua trigger `INSERT/UPDATE/DELETE` trên `dim_assets`.

---

## 2. Cơ Chế Nạp Dữ Liệu Tự Động & Đồng Bộ ETL

### Nạp tự động khi sử dụng ứng dụng
Khi bạn chạy các tác vụ trong ứng dụng (`/api/enhance`, `/api/remove-background`, `/api/svg/vectorize`), hệ thống tự động:
1. Tính mã băm `SHA-256` của tệp đầu vào và tệp đầu ra.
2. Nếu tệp đã tồn tại trong kho, **không lưu trùng lặp** mà tăng `ingest_count` (+1) và cập nhật `last_accessed_at`.
3. Tạo thumbnail WebP gọn nhẹ trong `outputs/wh_thumbs/` (với file `.svg` dùng trực tiếp URL SVG).
4. Ghi lại liên kết nguồn gốc vào `fact_pipeline_jobs`.

### Đồng bộ dữ liệu cũ (ETL Backfill)
Để nạp toàn bộ ảnh đã tải lên và kết quả cũ từ các thư mục `uploads/` và `outputs/` trước khi có Kho Dữ Liệu:
- **Trên giao diện Web**: Vào tab **Kho Dữ Liệu** → bấm nút **Đồng Bộ ETL Dữ Liệu Cũ**.
- **Qua API**: `POST http://127.0.0.1:7860/api/warehouse/sync`

---

## 3. Cách 1: Truy Xuất Trên Giao Diện Web (Tab `Kho Dữ Liệu`)

1. Khởi động server (`run.bat` hoặc `python server.py`) và mở `http://127.0.0.1:7860`.
2. Chọn tab **Kho Dữ Liệu (DW)** trên thanh điều hướng trên cùng.
3. Sử dụng thanh công cụ để tìm kiếm và lọc:
   - **Ô tìm kiếm**: Tìm theo tên tệp, `tags`, `notes`, mã `SHA-256`, hoặc tên module.
   - **Loại**: Tất cả / Chỉ Ảnh Tải Lên (`Upload`) / Chỉ Kết Quả (`Output`).
   - **Định dạng**: `.PNG`, `.JPG`, `.SVG`, `.WEBP`.
   - **Module**: `svg_vectorize`, `enhance`, `rmbg`, `aspect`, `manual_ingest`.
   - **Sắp xếp**: Mới nhất, Dung lượng lớn nhất, Dùng lại nhiều nhất, Cũ nhất.
   - **Nút Yêu thích**: Lọc các tài nguyên đã gắn sao ★.
4. Click vào ảnh hoặc nút **Truy vết** để mở cửa sổ chi tiết:
   - Xem mã `SHA-256`, kích thước, dung lượng, số lần nạp.
   - Gắn `Tags` và `Ghi chú` phục vụ tìm kiếm sau này → bấm **Lưu Metadata**.
   - Xem cây **Data Lineage** (biết ảnh gốc nào tạo ra kết quả nào và thông số đã dùng).
   - Bấm **Tải Tệp Gốc** hoặc **Xóa khỏi Kho**.
5. Bấm **Xuất CSV** hoặc **Xuất JSON** ở góc phải trên để tải toàn bộ danh mục kho.

---

## 4. Cách 2: Truy Xuất Qua REST API

Server mặc định chạy tại `http://127.0.0.1:7860`.

### 4.1. Thống kê tổng quan (OLAP Stats)
```http
GET /api/warehouse/stats
```
Trả về `total_assets`, `total_uploads`, `total_outputs`, `total_storage_mb`, `dedup_saved_mb`, `total_jobs`, `avg_duration_sec`, `by_ext`, `by_module`.

### 4.2. Tìm kiếm & lọc danh sách tài nguyên
```http
GET /api/warehouse/assets?q=ironman&role=upload&file_ext=.png&module_key=svg_vectorize&favorite=false&sort_by=newest&limit=40&offset=0
```
**Tham số hỗ trợ**:
- `q`: Từ khóa tìm kiếm (tên tệp, tag, ghi chú, SHA-256, module).
- `role`: `upload` | `output` | rỗng (tất cả).
- `file_ext`: `.png`, `.jpg`, `.svg`, `.webp`...
- `module_key`: `svg_vectorize`, `enhance`, `rmbg`, `aspect`, `manual_ingest`...
- `favorite`: `true` | `false`.
- `archived`: `true` | `false`.
- `sort_by`: `newest` | `oldest` | `largest` | `most_used`.
- `limit` (tối đa 100), `offset` (phân trang).

### 4.3. Chi tiết & Truy vết nguồn gốc (Data Lineage)
```http
GET /api/warehouse/assets/<asset_id>
```
Trả về `asset`, `upstream_jobs` (nguồn tạo ra tệp này), và `downstream_jobs` (các kết quả được tạo ra từ tệp này).

### 4.4. Cập nhật Tags / Ghi chú / Yêu thích
```http
POST /api/warehouse/assets/<asset_id>/meta
Content-Type: application/json

{
  "tags": "ironman, chibi, vector",
  "notes": "Ảnh mẫu test vector HD",
  "is_favorite": true
}
```

### 4.5. Đồng bộ ETL & Xuất dữ liệu
- Đồng bộ thư mục cũ: `POST /api/warehouse/sync`
- Xuất file: `GET /api/warehouse/export?format=csv` (hỗ trợ `csv`, `json`, `jsonl`)
- Xóa bản ghi khỏi kho: `DELETE /api/warehouse/assets/<asset_id>`

---

## 5. Cách 3: Truy Xuất Bằng Python (`data_warehouse.py`)

```python
import data_warehouse as dw

# 1. Tìm kiếm ảnh tải lên định dạng PNG
res = dw.query_assets(q='ironman', role='upload', file_ext='.png', limit=20)
for item in res['items']:
    print(item['asset_id'], item['original_filename'], item['url_path'])

# 2. Truy vết nguồn gốc của 1 asset
lineage = dw.get_asset_lineage('37d3924e0491f567')
print('Downstream jobs:', lineage['downstream_jobs'])

# 3. Gắn tag & đánh dấu yêu thích
dw.update_asset_meta('37d3924e0491f567', tags='ironman,hero', is_favorite=True)

# 4. Lấy thống kê kho & xuất CSV
stats = dw.get_warehouse_stats()
csv_text, mime, filename = dw.export_catalog('csv')
```

---

## 6. Cách 4: Truy Vấn SQL Trực Tiếp (`data/clarity_warehouse.db`)

Có thể mở `data/clarity_warehouse.db` bằng **DB Browser for SQLite**, **DBeaver**, hoặc Python `sqlite3`:

```sql
-- Top 20 ảnh tải lên kèm số lần được xử lý
SELECT a.asset_id, a.original_filename, a.width, a.height, a.file_size_kb,
       a.ingest_count, COUNT(j.job_id) AS total_jobs
FROM dim_assets a
LEFT JOIN fact_pipeline_jobs j ON a.asset_id = j.input_asset_id
WHERE a.asset_role = 'upload' AND a.is_archived = 0
GROUP BY a.asset_id
ORDER BY a.created_at DESC
LIMIT 20;

-- Thống kê số lượng job & thời gian xử lý trung bình theo module
SELECT m.module_name, COUNT(*) AS job_count,
       ROUND(AVG(j.duration_sec), 2) AS avg_sec
FROM fact_pipeline_jobs j
JOIN dim_modules m ON j.module_key = m.module_key
GROUP BY j.module_key
ORDER BY job_count DESC;
```
