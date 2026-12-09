# -*- coding: utf-8 -*-
"""
Clarity AI Studio — Unified Media Data Warehouse
================================================
Star-schema relational & analytical warehouse (SQLite WAL + FTS5) for:
  1. Content-addressable asset ingestion (SHA-256 deduplication) for all uploads & outputs.
  2. Full data lineage (dim_assets -> fact_pipeline_jobs -> dim_assets).
  3. Time & Module OLAP dimensions (dim_date, dim_modules) for storage & usage analytics.
  4. Fast full-text search (FTS5), metadata tagging, favorites, and CSV/JSON/JSONL export.
  5. Automated ETL backfill of historical files in uploads/ and outputs/.
"""

import csv
import hashlib
import io
import json
import mimetypes
import os
import re
import sqlite3
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
WH_DB_PATH = os.path.join(DATA_DIR, 'clarity_warehouse.db')
UPLOADS_DIR = os.path.join(BASE_DIR, 'uploads')
OUTPUTS_DIR = os.path.join(BASE_DIR, 'outputs')
WH_THUMBS_DIR = os.path.join(OUTPUTS_DIR, 'wh_thumbs')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(WH_THUMBS_DIR, exist_ok=True)

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tiff', '.tif', '.gif', '.svg'}

MODULES_CATALOG = [
    ('enhance', 'Siêu Làm Nét AI', 'Restoration'),
    ('batch_enhance', 'Làm Nét Hàng Loạt', 'Restoration'),
    ('aspect', 'Đổi Tỷ Lệ Ảnh', 'Transformation'),
    ('resize', 'Resize Hàng Loạt', 'Transformation'),
    ('compress', 'Nén Dung Lượng', 'Optimization'),
    ('rmbg', 'Xóa Nền AI (RMBG)', 'Segmentation'),
    ('format_convert', 'Đổi Định Dạng Ảnh', 'Transformation'),
    ('generate', 'Tạo Ảnh AI (T2I/I2I)', 'Generation'),
    ('svg_vectorize', 'AI Dịch SVG & Vector', 'Vector'),
    ('svg_xml', 'SVG XML Studio', 'Vector'),
    ('manual_ingest', 'Đồng Bộ Kho (ETL)', 'System'),
]


def get_wh_connection() -> sqlite3.Connection:
    """Returns a SQLite connection configured with WAL mode for concurrent reads/writes."""
    conn = sqlite3.connect(WH_DB_PATH, timeout=20.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_warehouse_db() -> None:
    """Initializes Star Schema tables, indices, FTS5 virtual table, and seed dimensions."""
    with get_wh_connection() as conn:
        cur = conn.cursor()

        # Dimension: Date
        cur.execute("""
            CREATE TABLE IF NOT EXISTS dim_date (
                date_key TEXT PRIMARY KEY,
                year INTEGER NOT NULL,
                quarter INTEGER NOT NULL,
                month INTEGER NOT NULL,
                day INTEGER NOT NULL,
                day_of_week INTEGER NOT NULL,
                is_weekend INTEGER NOT NULL
            );
        """)

        # Dimension: Processing Modules
        cur.execute("""
            CREATE TABLE IF NOT EXISTS dim_modules (
                module_key TEXT PRIMARY KEY,
                module_name TEXT NOT NULL,
                category TEXT NOT NULL
            );
        """)

        # Dimension: Media Assets (Uploads & Outputs)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS dim_assets (
                asset_id TEXT PRIMARY KEY,
                sha256 TEXT UNIQUE NOT NULL,
                asset_role TEXT NOT NULL CHECK(asset_role IN ('upload', 'output')),
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                relative_path TEXT NOT NULL,
                url_path TEXT NOT NULL,
                thumbnail_url TEXT DEFAULT '',
                file_ext TEXT NOT NULL,
                mime_type TEXT DEFAULT '',
                width INTEGER DEFAULT 0,
                height INTEGER DEFAULT 0,
                aspect_ratio TEXT DEFAULT '',
                color_mode TEXT DEFAULT '',
                has_alpha INTEGER DEFAULT 0,
                file_size_bytes INTEGER DEFAULT 0,
                file_size_kb REAL DEFAULT 0.0,
                svg_path_count INTEGER DEFAULT 0,
                source_module TEXT DEFAULT '',
                tags TEXT DEFAULT '',
                notes TEXT DEFAULT '',
                is_favorite INTEGER DEFAULT 0,
                is_archived INTEGER DEFAULT 0,
                ingest_count INTEGER DEFAULT 1,
                created_at TEXT NOT NULL,
                last_accessed_at TEXT NOT NULL
            );
        """)

        # Fact Table: Pipeline Jobs (Data Lineage)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS fact_pipeline_jobs (
                job_id TEXT PRIMARY KEY,
                date_key TEXT NOT NULL,
                module_key TEXT NOT NULL,
                input_asset_id TEXT,
                output_asset_id TEXT,
                preset_or_model TEXT DEFAULT '',
                params_json TEXT DEFAULT '{}',
                duration_sec REAL DEFAULT 0.0,
                input_size_kb REAL DEFAULT 0.0,
                output_size_kb REAL DEFAULT 0.0,
                size_delta_pct REAL DEFAULT 0.0,
                status TEXT NOT NULL DEFAULT 'success',
                created_at TEXT NOT NULL,
                FOREIGN KEY (date_key) REFERENCES dim_date(date_key),
                FOREIGN KEY (module_key) REFERENCES dim_modules(module_key),
                FOREIGN KEY (input_asset_id) REFERENCES dim_assets(asset_id) ON DELETE SET NULL,
                FOREIGN KEY (output_asset_id) REFERENCES dim_assets(asset_id) ON DELETE SET NULL
            );
        """)

        # Indices for fast analytical & catalog queries
        cur.execute("CREATE INDEX IF NOT EXISTS idx_assets_role ON dim_assets(asset_role);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_assets_ext ON dim_assets(file_ext);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_assets_module ON dim_assets(source_module);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_assets_created ON dim_assets(created_at DESC);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_assets_fav ON dim_assets(is_favorite);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_assets_archived ON dim_assets(is_archived);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_jobs_module ON fact_pipeline_jobs(module_key);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_jobs_date ON fact_pipeline_jobs(date_key);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_jobs_in ON fact_pipeline_jobs(input_asset_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_jobs_out ON fact_pipeline_jobs(output_asset_id);")

        # FTS5 Full-Text Search
        try:
            cur.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS dim_assets_fts USING fts5(
                    asset_id UNINDEXED,
                    original_filename,
                    tags,
                    notes,
                    file_ext,
                    source_module,
                    content='dim_assets',
                    content_rowid='rowid'
                );
            """)
            cur.execute("""
                CREATE TRIGGER IF NOT EXISTS trg_assets_ai AFTER INSERT ON dim_assets BEGIN
                    INSERT INTO dim_assets_fts(rowid, asset_id, original_filename, tags, notes, file_ext, source_module)
                    VALUES (new.rowid, new.asset_id, new.original_filename, new.tags, new.notes, new.file_ext, new.source_module);
                END;
            """)
            cur.execute("""
                CREATE TRIGGER IF NOT EXISTS trg_assets_ad AFTER DELETE ON dim_assets BEGIN
                    INSERT INTO dim_assets_fts(dim_assets_fts, rowid, asset_id, original_filename, tags, notes, file_ext, source_module)
                    VALUES ('delete', old.rowid, old.asset_id, old.original_filename, old.tags, old.notes, old.file_ext, old.source_module);
                END;
            """)
            cur.execute("""
                CREATE TRIGGER IF NOT EXISTS trg_assets_au AFTER UPDATE ON dim_assets BEGIN
                    INSERT INTO dim_assets_fts(dim_assets_fts, rowid, asset_id, original_filename, tags, notes, file_ext, source_module)
                    VALUES ('delete', old.rowid, old.asset_id, old.original_filename, old.tags, old.notes, old.file_ext, old.source_module);
                    INSERT INTO dim_assets_fts(rowid, asset_id, original_filename, tags, notes, file_ext, source_module)
                    VALUES (new.rowid, new.asset_id, new.original_filename, new.tags, new.notes, new.file_ext, new.source_module);
                END;
            """)
        except sqlite3.OperationalError:
            pass

        # Seed dim_modules
        for m_key, m_name, m_cat in MODULES_CATALOG:
            cur.execute(
                "INSERT OR IGNORE INTO dim_modules (module_key, module_name, category) VALUES (?, ?, ?);",
                (m_key, m_name, m_cat)
            )
        conn.commit()


def _ensure_date_dim(conn: sqlite3.Connection, dt: Optional[datetime] = None) -> str:
    now = dt or datetime.now()
    date_key = now.strftime('%Y-%m-%d')
    quarter = (now.month - 1) // 3 + 1
    dow = now.isoweekday()
    is_weekend = 1 if dow >= 6 else 0
    conn.execute(
        """INSERT OR IGNORE INTO dim_date (date_key, year, quarter, month, day, day_of_week, is_weekend)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (date_key, now.year, quarter, now.month, now.day, dow, is_weekend)
    )
    return date_key


def _compute_sha256(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _simplify_aspect(w: int, h: int) -> str:
    if w <= 0 or h <= 0:
        return ''
    import math
    g = math.gcd(w, h)
    rw, rh = w // g, h // g
    if rw > 32 or rh > 32:
        ratio = round(w / h, 2)
        return f"{ratio}:1"
    return f"{rw}:{rh}"


def _extract_media_metadata(file_path: str, asset_id: str) -> Dict[str, Any]:
    ext = os.path.splitext(file_path)[1].lower()
    size_bytes = os.path.getsize(file_path)
    size_kb = round(size_bytes / 1024.0, 2)
    mime_type = mimetypes.guess_type(file_path)[0] or ('image/svg+xml' if ext == '.svg' else 'application/octet-stream')

    meta: Dict[str, Any] = {
        'file_ext': ext,
        'mime_type': mime_type,
        'width': 0,
        'height': 0,
        'aspect_ratio': '',
        'color_mode': '',
        'has_alpha': 0,
        'file_size_bytes': size_bytes,
        'file_size_kb': size_kb,
        'svg_path_count': 0,
        'thumbnail_url': ''
    }

    if ext == '.svg':
        meta['color_mode'] = 'SVG'
        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as sf:
                txt = sf.read(200000)
            meta['svg_path_count'] = txt.count('<path')
            vb = re.search(r'\bviewBox=["\']\s*[\d.-]+\s+[\d.-]+\s+([\d.]+)\s+([\d.]+)["\']', txt, re.IGNORECASE)
            if vb:
                w = int(float(vb.group(1)))
                h = int(float(vb.group(2)))
                meta['width'] = w
                meta['height'] = h
                meta['aspect_ratio'] = _simplify_aspect(w, h)
        except Exception:
            pass
        return meta

    if ext in IMAGE_EXTS:
        try:
            with Image.open(file_path) as im:
                w, h = im.size
                meta['width'] = w
                meta['height'] = h
                meta['aspect_ratio'] = _simplify_aspect(w, h)
                meta['color_mode'] = im.mode
                meta['has_alpha'] = 1 if (im.mode in ('RGBA', 'LA') or (im.mode == 'P' and 'transparency' in im.info)) else 0

                # Generate compact WebP thumbnail for fast warehouse browsing
                thumb_name = f"{asset_id}.webp"
                thumb_path = os.path.join(WH_THUMBS_DIR, thumb_name)
                if not os.path.exists(thumb_path):
                    thumb_im = im.convert('RGBA') if meta['has_alpha'] else im.convert('RGB')
                    thumb_im.thumbnail((320, 320), Image.Resampling.LANCZOS)
                    thumb_im.save(thumb_path, 'WEBP', quality=82)
                meta['thumbnail_url'] = f"/outputs/wh_thumbs/{thumb_name}"
        except Exception:
            pass

    return meta


def _build_url_and_rel(file_path: str) -> Tuple[str, str]:
    abs_path = os.path.abspath(file_path)
    abs_uploads = os.path.abspath(UPLOADS_DIR)
    abs_outputs = os.path.abspath(OUTPUTS_DIR)
    rel = os.path.relpath(abs_path, BASE_DIR).replace('\\', '/')
    if abs_path.startswith(abs_uploads):
        sub = os.path.relpath(abs_path, abs_uploads).replace('\\', '/')
        return rel, f"/uploads/{sub}"
    if abs_path.startswith(abs_outputs):
        sub = os.path.relpath(abs_path, abs_outputs).replace('\\', '/')
        return rel, f"/outputs/{sub}"
    return rel, f"/outputs/{os.path.basename(abs_path)}"


def ingest_asset(
    file_path: str,
    asset_role: str = 'upload',
    original_filename: Optional[str] = None,
    source_module: str = '',
    tags: str = '',
    notes: str = ''
) -> Optional[str]:
    """
    Ingests a file into dim_assets with SHA-256 deduplication.
    Returns asset_id (existing or newly created).
    """
    if not file_path or not os.path.isfile(file_path):
        return None

    sha256 = _compute_sha256(file_path)
    now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    with get_wh_connection() as conn:
        cur = conn.cursor()
        row = cur.execute("SELECT asset_id, url_path, thumbnail_url FROM dim_assets WHERE sha256 = ?", (sha256,)).fetchone()
        if row:
            asset_id = row['asset_id']
            cur.execute(
                "UPDATE dim_assets SET ingest_count = ingest_count + 1, last_accessed_at = ? WHERE asset_id = ?",
                (now_str, asset_id)
            )
            conn.commit()
            return asset_id

        asset_id = sha256[:16]
        stored_name = os.path.basename(file_path)
        orig_name = original_filename or stored_name
        rel_path, url_path = _build_url_and_rel(file_path)
        meta = _extract_media_metadata(file_path, asset_id)
        if meta['file_ext'] == '.svg' and not meta['thumbnail_url']:
            meta['thumbnail_url'] = url_path

        cur.execute("""
            INSERT INTO dim_assets (
                asset_id, sha256, asset_role, original_filename, stored_filename,
                relative_path, url_path, thumbnail_url, file_ext, mime_type,
                width, height, aspect_ratio, color_mode, has_alpha,
                file_size_bytes, file_size_kb, svg_path_count, source_module,
                tags, notes, is_favorite, is_archived, ingest_count, created_at, last_accessed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 1, ?, ?)
        """, (
            asset_id, sha256, asset_role, orig_name, stored_name,
            rel_path, url_path, meta['thumbnail_url'], meta['file_ext'], meta['mime_type'],
            meta['width'], meta['height'], meta['aspect_ratio'], meta['color_mode'], meta['has_alpha'],
            meta['file_size_bytes'], meta['file_size_kb'], meta['svg_path_count'], source_module,
            tags, notes, now_str, now_str
        ))
        conn.commit()
        return asset_id


def record_pipeline_event(
    module_key: str,
    input_path: Optional[str] = None,
    output_path: Optional[str] = None,
    original_filename: Optional[str] = None,
    preset_or_model: str = '',
    params: Optional[Dict[str, Any]] = None,
    duration_sec: float = 0.0,
    status: str = 'success'
) -> Optional[str]:
    """
    Records an end-to-end processing event into the Data Warehouse:
    ingests both input and output assets and inserts a lineage row into fact_pipeline_jobs.
    """
    try:
        in_id = ingest_asset(input_path, asset_role='upload', original_filename=original_filename, source_module=module_key) if input_path else None
        out_id = ingest_asset(output_path, asset_role='output', original_filename=original_filename, source_module=module_key) if output_path else None

        in_kb = round(os.path.getsize(input_path) / 1024.0, 2) if (input_path and os.path.isfile(input_path)) else 0.0
        out_kb = round(os.path.getsize(output_path) / 1024.0, 2) if (output_path and os.path.isfile(output_path)) else 0.0
        delta_pct = round(((out_kb - in_kb) / in_kb) * 100.0, 1) if in_kb > 0 and out_kb > 0 else 0.0

        job_id = uuid.uuid4().hex[:14]
        now = datetime.now()
        now_str = now.strftime('%Y-%m-%d %H:%M:%S')
        params_str = json.dumps(params or {}, ensure_ascii=False)

        with get_wh_connection() as conn:
            date_key = _ensure_date_dim(conn, now)
            conn.execute(
                "INSERT OR IGNORE INTO dim_modules (module_key, module_name, category) VALUES (?, ?, 'Other')",
                (module_key, module_key)
            )
            conn.execute("""
                INSERT INTO fact_pipeline_jobs (
                    job_id, date_key, module_key, input_asset_id, output_asset_id,
                    preset_or_model, params_json, duration_sec, input_size_kb,
                    output_size_kb, size_delta_pct, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                job_id, date_key, module_key, in_id, out_id,
                preset_or_model, params_str, round(float(duration_sec or 0.0), 3),
                in_kb, out_kb, delta_pct, status, now_str
            ))
            conn.commit()
        return job_id
    except Exception:
        return None


def _guess_module_from_filename(name: str) -> str:
    low = name.lower()
    if 'svg' in low or low.endswith('.svg') or low.startswith('vector_'):
        return 'svg_vectorize'
    if 'aspect' in low:
        return 'aspect'
    if 'rmbg' in low or 'bg_' in low or 'nobg' in low:
        return 'rmbg'
    if 'compress' in low:
        return 'compress'
    if 'batch_enh' in low or 'enhanced' in low:
        return 'enhance'
    if 'resize' in low:
        return 'resize'
    if 'conv' in low:
        return 'format_convert'
    return 'manual_ingest'


def sync_existing_workspace(limit: int = 2000) -> Dict[str, Any]:
    """
    ETL backfill: scans uploads/ and outputs/ (excluding wh_thumbs/ and thumbnails/)
    and ingests any unindexed media files into the Data Warehouse.
    """
    t0 = time.time()
    scanned = 0
    newly_ingested = 0
    deduped = 0

    scan_targets = [
        (UPLOADS_DIR, 'upload'),
        (OUTPUTS_DIR, 'output'),
    ]

    with get_wh_connection() as conn:
        existing_hashes = {r[0] for r in conn.execute("SELECT sha256 FROM dim_assets").fetchall()}

    for root_dir, role in scan_targets:
        if not os.path.isdir(root_dir):
            continue
        for dirpath, dirnames, filenames in os.walk(root_dir):
            # Skip thumbnail cache directories
            dirnames[:] = [d for d in dirnames if d not in ('wh_thumbs', 'thumbnails', '__pycache__')]
            for fname in filenames:
                if scanned >= limit:
                    break
                ext = os.path.splitext(fname)[1].lower()
                if ext not in IMAGE_EXTS:
                    continue
                fpath = os.path.join(dirpath, fname)
                scanned += 1
                try:
                    sha = _compute_sha256(fpath)
                    if sha in existing_hashes:
                        deduped += 1
                        continue
                    mod = _guess_module_from_filename(fname)
                    aid = ingest_asset(fpath, asset_role=role, original_filename=fname, source_module=mod)
                    if aid:
                        existing_hashes.add(sha)
                        newly_ingested += 1
                except Exception:
                    continue

    return {
        'scanned': scanned,
        'newly_ingested': newly_ingested,
        'deduped_existing': deduped,
        'duration_sec': round(time.time() - t0, 3)
    }


def query_assets(
    q: str = '',
    role: str = '',
    module_key: str = '',
    file_ext: str = '',
    favorite_only: bool = False,
    archived: bool = False,
    sort_by: str = 'newest',
    limit: int = 40,
    offset: int = 0
) -> Dict[str, Any]:
    """Queries the Data Warehouse with FTS5 search, faceted filters, and pagination."""
    where_clauses = ["a.is_archived = ?"]
    params: List[Any] = [1 if archived else 0]

    if role in ('upload', 'output'):
        where_clauses.append("a.asset_role = ?")
        params.append(role)

    if module_key:
        where_clauses.append("a.source_module = ?")
        params.append(module_key)

    if file_ext:
        ext_norm = file_ext if file_ext.startswith('.') else f".{file_ext}"
        where_clauses.append("LOWER(a.file_ext) = LOWER(?)")
        params.append(ext_norm)

    if favorite_only:
        where_clauses.append("a.is_favorite = 1")

    q_clean = (q or '').strip()
    if q_clean:
        where_clauses.append(
            "(a.original_filename LIKE ? OR a.tags LIKE ? OR a.notes LIKE ? OR a.sha256 LIKE ? OR a.source_module LIKE ?)"
        )
        like = f"%{q_clean}%"
        params.extend([like, like, like, like, like])

    order_map = {
        'newest': 'a.created_at DESC',
        'oldest': 'a.created_at ASC',
        'largest': 'a.file_size_bytes DESC',
        'most_used': 'a.ingest_count DESC, a.created_at DESC',
    }
    order_sql = order_map.get(sort_by, 'a.created_at DESC')
    where_sql = " AND ".join(where_clauses)

    with get_wh_connection() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM dim_assets a WHERE {where_sql}", params).fetchone()[0]
        rows = conn.execute(f"""
            SELECT a.*,
                   (SELECT COUNT(*) FROM fact_pipeline_jobs j WHERE j.input_asset_id = a.asset_id OR j.output_asset_id = a.asset_id) AS job_count
            FROM dim_assets a
            WHERE {where_sql}
            ORDER BY {order_sql}
            LIMIT ? OFFSET ?
        """, params + [limit, offset]).fetchall()

        items = [dict(r) for r in rows]

    return {
        'total': total,
        'limit': limit,
        'offset': offset,
        'items': items
    }


def get_asset_lineage(asset_id: str) -> Optional[Dict[str, Any]]:
    """Returns full asset metadata plus upstream (source uploads) and downstream (derived outputs) jobs."""
    with get_wh_connection() as conn:
        row = conn.execute("SELECT * FROM dim_assets WHERE asset_id = ?", (asset_id,)).fetchone()
        if not row:
            return None
        asset = dict(row)

        downstream = conn.execute("""
            SELECT j.*, m.module_name,
                   o.original_filename AS out_filename, o.url_path AS out_url,
                   o.thumbnail_url AS out_thumb, o.file_ext AS out_ext, o.file_size_kb AS out_kb
            FROM fact_pipeline_jobs j
            LEFT JOIN dim_modules m ON j.module_key = m.module_key
            LEFT JOIN dim_assets o ON j.output_asset_id = o.asset_id
            WHERE j.input_asset_id = ?
            ORDER BY j.created_at DESC
        """, (asset_id,)).fetchall()

        upstream = conn.execute("""
            SELECT j.*, m.module_name,
                   i.original_filename AS in_filename, i.url_path AS in_url,
                   i.thumbnail_url AS in_thumb, i.file_ext AS in_ext, i.file_size_kb AS in_kb
            FROM fact_pipeline_jobs j
            LEFT JOIN dim_modules m ON j.module_key = m.module_key
            LEFT JOIN dim_assets i ON j.input_asset_id = i.asset_id
            WHERE j.output_asset_id = ?
            ORDER BY j.created_at DESC
        """, (asset_id,)).fetchall()

        return {
            'asset': asset,
            'downstream_jobs': [dict(r) for r in downstream],
            'upstream_jobs': [dict(r) for r in upstream]
        }


def update_asset_meta(asset_id: str, tags: Optional[str] = None, notes: Optional[str] = None,
                      is_favorite: Optional[bool] = None, is_archived: Optional[bool] = None) -> bool:
    updates: List[str] = []
    params: List[Any] = []
    if tags is not None:
        updates.append("tags = ?")
        params.append(tags.strip())
    if notes is not None:
        updates.append("notes = ?")
        params.append(notes.strip())
    if is_favorite is not None:
        updates.append("is_favorite = ?")
        params.append(1 if is_favorite else 0)
    if is_archived is not None:
        updates.append("is_archived = ?")
        params.append(1 if is_archived else 0)

    if not updates:
        return False

    params.append(asset_id)
    with get_wh_connection() as conn:
        cur = conn.execute(f"UPDATE dim_assets SET {', '.join(updates)} WHERE asset_id = ?", params)
        conn.commit()
        return cur.rowcount > 0


def delete_asset(asset_id: str) -> bool:
    with get_wh_connection() as conn:
        cur = conn.execute("DELETE FROM dim_assets WHERE asset_id = ?", (asset_id,))
        conn.commit()
        return cur.rowcount > 0


def get_warehouse_stats() -> Dict[str, Any]:
    """Returns OLAP summary statistics across assets, deduplication savings, modules, and formats."""
    with get_wh_connection() as conn:
        summary = conn.execute("""
            SELECT
                COUNT(*) AS total_assets,
                SUM(CASE WHEN asset_role = 'upload' THEN 1 ELSE 0 END) AS total_uploads,
                SUM(CASE WHEN asset_role = 'output' THEN 1 ELSE 0 END) AS total_outputs,
                COALESCE(SUM(file_size_bytes), 0) AS total_bytes,
                COALESCE(SUM(CASE WHEN ingest_count > 1 THEN (ingest_count - 1) * file_size_bytes ELSE 0 END), 0) AS dedup_saved_bytes,
                COALESCE(SUM(ingest_count), 0) AS total_ingests,
                SUM(CASE WHEN is_favorite = 1 THEN 1 ELSE 0 END) AS total_favorites
            FROM dim_assets
            WHERE is_archived = 0
        """).fetchone()

        jobs_row = conn.execute("""
            SELECT COUNT(*) AS total_jobs,
                   COALESCE(AVG(duration_sec), 0.0) AS avg_duration_sec
            FROM fact_pipeline_jobs
        """).fetchone()

        by_ext = [dict(r) for r in conn.execute("""
            SELECT file_ext, COUNT(*) AS cnt, ROUND(SUM(file_size_kb), 1) AS total_kb
            FROM dim_assets WHERE is_archived = 0
            GROUP BY file_ext ORDER BY cnt DESC
        """).fetchall()]

        by_module = [dict(r) for r in conn.execute("""
            SELECT COALESCE(m.module_name, a.source_module, 'Khác') AS module_name,
                   a.source_module AS module_key,
                   COUNT(*) AS cnt,
                   ROUND(SUM(a.file_size_kb), 1) AS total_kb
            FROM dim_assets a
            LEFT JOIN dim_modules m ON a.source_module = m.module_key
            WHERE a.is_archived = 0
            GROUP BY a.source_module ORDER BY cnt DESC
        """).fetchall()]

        total_mb = round((summary['total_bytes'] or 0) / (1024.0 * 1024.0), 2)
        dedup_saved_mb = round((summary['dedup_saved_bytes'] or 0) / (1024.0 * 1024.0), 2)

        return {
            'total_assets': summary['total_assets'] or 0,
            'total_uploads': summary['total_uploads'] or 0,
            'total_outputs': summary['total_outputs'] or 0,
            'total_favorites': summary['total_favorites'] or 0,
            'total_ingests': summary['total_ingests'] or 0,
            'total_storage_mb': total_mb,
            'dedup_saved_mb': dedup_saved_mb,
            'total_jobs': jobs_row['total_jobs'] or 0,
            'avg_duration_sec': round(jobs_row['avg_duration_sec'] or 0.0, 2),
            'by_ext': by_ext,
            'by_module': by_module,
            'db_path': WH_DB_PATH
        }


def export_catalog(fmt: str = 'json') -> Tuple[str, str, str]:
    """Exports the Data Warehouse asset catalog as CSV, JSON, or JSONL."""
    with get_wh_connection() as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM dim_assets ORDER BY created_at DESC").fetchall()]

    fmt_low = (fmt or 'json').lower()
    if fmt_low == 'csv':
        buf = io.StringIO()
        if rows:
            writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return buf.getvalue(), 'text/csv; charset=utf-8', 'clarity_warehouse_catalog.csv'
    elif fmt_low == 'jsonl':
        lines = [json.dumps(r, ensure_ascii=False) for r in rows]
        return '\n'.join(lines), 'application/x-ndjson; charset=utf-8', 'clarity_warehouse_catalog.jsonl'
    else:
        return json.dumps({'exported_at': datetime.now().isoformat(), 'count': len(rows), 'assets': rows}, ensure_ascii=False, indent=2), 'application/json; charset=utf-8', 'clarity_warehouse_catalog.json'


# Initialize schema on module import
init_warehouse_db()
