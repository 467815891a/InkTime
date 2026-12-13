#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from pathlib import Path
from flask import Flask, abort, send_file, Response, request, redirect
from urllib.parse import quote, unquote
import mimetypes
import hashlib
import sqlite3
import json
import html
import config as cfg
from io import BytesIO

ROOT_DIR = Path(__file__).resolve().parent

# --- config ---
DOWNLOAD_KEY = str(getattr(cfg, "DOWNLOAD_KEY", "") or "").strip()
if not DOWNLOAD_KEY:
    raise SystemExit("config.py 里没有配置 DOWNLOAD_KEY")

DB_PATH = Path(str(getattr(cfg, "DB_PATH", "./photos.db") or "./photos.db")).expanduser()
if not DB_PATH.is_absolute():
    DB_PATH = (ROOT_DIR / DB_PATH).resolve()

IMAGE_DIR_CONFIG = getattr(cfg, "IMAGE_DIR", "")
if isinstance(IMAGE_DIR_CONFIG, (list, tuple)):
    IMAGE_DIRS = []
    for d in IMAGE_DIR_CONFIG:
        p = Path(str(d)).expanduser()
        if not p.is_absolute():
            p = (ROOT_DIR / p).resolve()
        IMAGE_DIRS.append(p)
else:
    IMAGE_DIRS = [Path(str(IMAGE_DIR_CONFIG)).expanduser()]
    if not IMAGE_DIRS[0].is_absolute():
        IMAGE_DIRS[0] = (ROOT_DIR / IMAGE_DIRS[0]).resolve()

BIN_OUTPUT_DIR = Path(str(getattr(cfg, "BIN_OUTPUT_DIR", "./output") or "./output")).expanduser()
if not BIN_OUTPUT_DIR.is_absolute():
    BIN_OUTPUT_DIR = (ROOT_DIR / BIN_OUTPUT_DIR).resolve()
BIN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FLASK_HOST = str(getattr(cfg, "FLASK_HOST", "0.0.0.0") or "0.0.0.0")
FLASK_PORT = int(getattr(cfg, "FLASK_PORT", 8765) or 8765)

# 是否开启照片库 WebUI（跑通后建议关闭，只保留 ESP32 下载接口）
ENABLE_REVIEW_WEBUI = bool(getattr(cfg, "ENABLE_REVIEW_WEBUI", True))

DAILY_PHOTO_QUANTITY = int(getattr(cfg, "DAILY_PHOTO_QUANTITY", 5) or 5)
if DAILY_PHOTO_QUANTITY < 1:
    DAILY_PHOTO_QUANTITY = 1


# review 分页：每页 100 张
REVIEW_PAGE_SIZE = 100

# /review 日期筛选的可用 MM-DD 列表缓存（避免每次都扫全库）
_MD_CACHE: dict[str, object] = {"md_list": [], "built_at": 0.0}
_MD_CACHE_TTL_SEC = 300.0  # 5 分钟

# /review 类型筛选的可用类型列表缓存
_TYPE_CACHE: dict[str, object] = {"type_list": [], "built_at": 0.0}

# favorite 列是否已经补齐（老库自动升级）
_FAV_COLUMN_READY = False

def _load_all_md_list() -> list[str]:
    """从全库提取所有存在的 MM-DD（去重、排序）。用于前端“随机一天”。"""
    if not DB_PATH.exists():
        return []

    # 简单 TTL 缓存
    import time
    now = time.time()
    try:
        built_at = float(_MD_CACHE.get("built_at") or 0.0)
    except Exception:
        built_at = 0.0
    if (now - built_at) < _MD_CACHE_TTL_SEC:
        cached = _MD_CACHE.get("md_list")
        if isinstance(cached, list):
            return [str(x) for x in cached]

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    rows = c.execute("SELECT exif_json FROM photo_scores").fetchall()
    conn.close()

    s: set[str] = set()
    for (exif_json,) in rows:
        d = extract_date_from_exif(exif_json)
        if d and len(d) >= 10:
            md = d[5:10]
            if len(md) == 5 and md[2] == "-":
                s.add(md)

    md_list = sorted(s)
    _MD_CACHE["md_list"] = md_list
    _MD_CACHE["built_at"] = now
    return md_list


def _ensure_favorite_column() -> None:
    """老库补齐 favorite 列（0/1）。列已存在或库还没有时都不阻塞流程。"""
    global _FAV_COLUMN_READY
    if _FAV_COLUMN_READY or not DB_PATH.exists():
        return
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("ALTER TABLE photo_scores ADD COLUMN favorite INTEGER DEFAULT 0")
        conn.commit()
    except sqlite3.OperationalError:
        # duplicate column（已存在）或 photo_scores 表尚未创建
        pass
    except Exception:
        pass
    finally:
        conn.close()
    _FAV_COLUMN_READY = True


def parse_type_tags(ptype_val) -> list[str]:
    """把 DB 的 type 字段解析成 tag 数组。
    兼容三种常见存储：
    - JSON 数组：   ["人物","日常"]
    - 伪数组文本：  [人物, 日常] / [人物，日常]
    - 普通字符串：  人物,日常 / 人物/日常 / 人物、日常
    注意：这里是容错解析，目的是不让页面因坏数据 500。
    """
    if ptype_val is None:
        return []
    s = str(ptype_val).strip()
    if not s:
        return []

    # 1) 先尝试严格 JSON
    if s.startswith("[") and s.endswith("]"):
        try:
            arr = json.loads(s)
            if isinstance(arr, list):
                return [t for t in (str(x).strip() for x in arr) if t]
        except Exception:
            # JSON 不合法：继续走容错
            pass

    # 2) 容错：去掉最外层 [] 以及引号，然后按逗号/顿号/斜杠/空格切
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    s = s.replace('"', '').replace("'", "")

    for sep in ("，", "、", "/", " ", ","):
        s = s.replace(sep, "\x00")
    return [p for p in (x.strip() for x in s.split("\x00")) if p]


def _type_norm_sql_expr(col: str = "type") -> str:
    """把 type 字段在 SQL 里归一化成 ",a,b,c," 形式，便于按类型精确匹配单个 tag。"""
    expr = f"COALESCE({col}, '')"
    for src in ("、", "，", "/", ",", " "):
        expr = f"replace({expr}, '{src}', ',')"
    return f"(',' || {expr} || ',')"


def _load_all_type_list() -> list[dict]:
    """从全库统计每个类型 tag 的照片数量（按数量降序）。用于 /review 类型筛选。"""
    if not DB_PATH.exists():
        return []

    import time
    now = time.time()
    try:
        built_at = float(_TYPE_CACHE.get("built_at") or 0.0)
    except Exception:
        built_at = 0.0
    if (now - built_at) < _MD_CACHE_TTL_SEC:
        cached = _TYPE_CACHE.get("type_list")
        if isinstance(cached, list):
            return list(cached)

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    rows = c.execute("SELECT type FROM photo_scores").fetchall()
    conn.close()

    counter: dict[str, int] = {}
    for (ptype,) in rows:
        for t in set(parse_type_tags(ptype)):
            counter[t] = counter.get(t, 0) + 1

    type_list = [{"type": k, "count": v} for k, v in counter.items()]
    type_list.sort(key=lambda x: (-x["count"], x["type"]))

    _TYPE_CACHE["type_list"] = type_list
    _TYPE_CACHE["built_at"] = now
    return type_list

def refresh_photo_list() -> None:
    """启动时把磁盘上的照片同步为数据库记录。

    两步动作：
    1. 迁移失效路径：照片被移动/目录改名后，按文件名把旧记录接到新路径上，
       并合并同文件的重复记录（保留已分析的那一条，合并喜欢标记）。
    2. 对磁盘上还没入库的照片，插入只有 path 的占位记录（caption / 分数 /
       exif 均为 NULL），这样即使还没跑过分析，也能在 /review 预览、标记喜欢；
       后续 analyze_photos 会把 caption/side_caption 为空的记录当作“缺字段”重新完整分析。

    NAS 不可用或扫描出错时仅告警，不阻塞服务启动。
    """
    # 必须与 analyze_photos.list_images 的白名单一致，否则一边插、一边删，每次重启都来回拉锯
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"}

    def _is_screenshot(p: Path) -> bool:
        return "screenshot" in str(p).lower()

    try:
        conn = sqlite3.connect(DB_PATH)
        # 首次启动、库还不存在时建一个最小可用表；analyze_photos 的
        # ensure_table 会在后续补齐其余列。
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS photo_scores (
                path          TEXT PRIMARY KEY,
                caption       TEXT,
                type          TEXT,
                memory_score  REAL,
                beauty_score  REAL,
                reason        TEXT,
                width         INTEGER,
                height        INTEGER,
                orientation   TEXT,
                used_at       TEXT,
                exif_json     TEXT,
                raw_json      TEXT,
                side_caption  TEXT,
                favorite      INTEGER DEFAULT 0
            )
            """
        )
        try:
            conn.execute("ALTER TABLE photo_scores ADD COLUMN favorite INTEGER DEFAULT 0")
        except sqlite3.OperationalError:
            pass

        existing = {str(r[0]) for r in conn.execute("SELECT path FROM photo_scores").fetchall()}

        def _norm(s: str) -> str:
            """归一化路径分隔符：Windows 下 / 与 \\ 等价，不归一会把同一文件当成两条记录。"""
            return str(s).replace("/", "\\").rstrip("\\")

        def _fname(s: str) -> str:
            return _norm(s).rsplit("\\", 1)[-1].lower()

        # 当前已入库记录的 norm -> 原始路径
        raw_of_norm = {_norm(p): p for p in existing}

        # 1）先扫磁盘
        disk_paths: list[str] = []
        by_name: dict[str, str] = {}
        scanned = 0
        for base_dir in IMAGE_DIRS:
            if not base_dir.exists():
                print(f"[SYNC] 目录不存在，跳过：{base_dir}")
                continue
            print(f"[SYNC] 扫描目录：{base_dir}")
            for p in base_dir.rglob("*"):
                scanned += 1
                if scanned % 2000 == 0:
                    print(f"[SYNC] 已扫描 {scanned} 个文件……")
                try:
                    if not p.is_file():
                        continue
                except OSError:
                    continue
                if p.suffix.lower() not in exts:
                    continue
                if _is_screenshot(p):
                    continue
                sp = str(p)
                disk_paths.append(sp)
                key = _fname(sp)
                if key not in by_name:
                    by_name[key] = sp
                elif _norm(by_name[key]) != _norm(sp):
                    by_name[key] = ""  # 重名：无法判定是哪一张，不做迁移

        disk_norm = {_norm(sp) for sp in disk_paths}

        # 2）迁移失效路径：照片被移动或目录改名后，按文件名把旧记录接到新位置。
        #    否则既会在页面上凭空少掉一批照片（路径映射不到就无法出图），
        #    又会被当成新照片重复插一条未分析的占位记录。
        migrated = merged = dropped = 0
        for old in [p for p in existing if _norm(p) not in disk_norm]:
            new = by_name.get(_fname(old))
            if not new:
                continue  # 磁盘上确实没有了：保留记录，不删用户数据
            old_fav = conn.execute(
                "SELECT COALESCE(favorite, 0), (caption IS NOT NULL OR side_caption IS NOT NULL OR memory_score IS NOT NULL)"
                " FROM photo_scores WHERE path = ?", (old,)
            ).fetchone()
            src_fav = int(old_fav[0] or 0) if old_fav else 0
            src_analyzed = bool(old_fav[1]) if old_fav else False

            dup_raw = raw_of_norm.get(_norm(new))
            if dup_raw is not None:
                # 新路径上已经有一条记录：保留“有分析结果”的那一条，合并喜欢标记
                dup = conn.execute(
                    "SELECT COALESCE(favorite, 0), (caption IS NOT NULL OR side_caption IS NOT NULL OR memory_score IS NOT NULL)"
                    " FROM photo_scores WHERE path = ?", (dup_raw,)
                ).fetchone()
                dup_fav = int(dup[0] or 0) if dup else 0
                dup_analyzed = bool(dup[1]) if dup else False
                if dup_analyzed and not src_analyzed:
                    conn.execute("UPDATE photo_scores SET favorite = MAX(COALESCE(favorite,0), ?) WHERE path = ?",
                                 (src_fav, dup_raw))
                    conn.execute("DELETE FROM photo_scores WHERE path = ?", (old,))
                    existing.discard(old)
                    raw_of_norm.pop(_norm(old), None)
                    dropped += 1
                    continue
                conn.execute("DELETE FROM photo_scores WHERE path = ?", (dup_raw,))
                src_fav = max(src_fav, dup_fav)
                existing.discard(dup_raw)
                raw_of_norm.pop(_norm(dup_raw), None)
                merged += 1

            conn.execute("UPDATE photo_scores SET path = ?, favorite = ? WHERE path = ?", (new, src_fav, old))
            existing.discard(old)
            existing.add(new)
            raw_of_norm.pop(_norm(old), None)
            raw_of_norm[_norm(new)] = new
            migrated += 1

        # 3）磁盘上还没入库的照片才补占位记录
        added = 0
        for sp in disk_paths:
            if _norm(sp) in raw_of_norm:
                continue
            conn.execute("INSERT OR IGNORE INTO photo_scores (path) VALUES (?)", (sp,))
            existing.add(sp)
            raw_of_norm[_norm(sp)] = sp
            added += 1

        conn.commit()
        total = conn.execute("SELECT COUNT(1) FROM photo_scores").fetchone()[0]
        conn.close()
        global _FAV_COLUMN_READY
        _FAV_COLUMN_READY = True
        print(
            f"[SYNC] 照片列表同步完成：迁移失效路径 {migrated} 条，合并重复 {merged} 条，"
            f"丢弃冗余占位 {dropped} 条，新增 {added} 张占位记录，数据库共 {total} 张。"
        )
    except Exception as e:
        print(f"[WARN] 启动同步照片列表失败（已忽略，不影响服务）：{e}")


app = Flask(__name__)
def _require_webui_enabled() -> None:
    if not ENABLE_REVIEW_WEBUI:
        abort(404)


def _safe_join(base: Path, rel: str) -> Path:
    """防目录穿越：只允许 base 下的相对路径"""
    p = (base / rel).resolve()
    if not str(p).startswith(str(base.resolve())):
        raise ValueError("path traversal blocked")
    return p


# 浏览器普遍不放 HEIC/HEIF，预览前转成 JPEG
_HEIF_EXTS = {".heic", ".heif"}
_HEIF_CACHE_DIR = BIN_OUTPUT_DIR / "heic_cache"


def _heic_preview_file(p: Path) -> Path:
    """把 HEIC/HEIF 转成一份磁盘缓存的 JPEG，供 review 页预览。"""
    from PIL import Image, ImageOps

    _HEIF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    st = p.stat()
    key = hashlib.md5(f"{p}|{st.st_mtime_ns}|{st.st_size}".encode("utf-8")).hexdigest()[:16]
    out = _HEIF_CACHE_DIR / f"{key}.jpg"
    if out.exists() and out.stat().st_size > 0:
        return out
    tmp = out.with_suffix(".part")
    with Image.open(p) as im:
        ImageOps.exif_transpose(im).convert("RGB").save(tmp, "JPEG", quality=88, optimize=True)
    tmp.replace(out)
    _prune_heic_cache()
    return out


def _prune_heic_cache(keep: int = 2000) -> None:
    """给缓存封顶：超出后删最旧的，避免 output/heic_cache 只涨不消。"""
    try:
        files = sorted(
            _HEIF_CACHE_DIR.glob("*.jpg"),
            key=lambda f: f.stat().st_mtime,
            reverse=True,
        )
        for stale in files[keep:]:
            stale.unlink(missing_ok=True)
    except Exception:
        pass


def _send_static_file(p: Path) -> Response:
    if not p.exists() or not p.is_file():
        abort(404)

    if p.suffix.lower() == ".bin":
        return send_file(p, mimetype="application/octet-stream", as_attachment=False)

    mt, _ = mimetypes.guess_type(str(p))
    if mt:
        return send_file(p, mimetype=mt, as_attachment=False)
    return send_file(p, as_attachment=False)


def _make_image_url(path_str: str) -> str:
    """
    把数据库里的本地图片路径转换成 HTTP 可访问的 /images/... 路径。
    要求图片在 IMAGE_DIRS 任一目录下；不在则返回空，避免 file:// 污染与 canvas 跨域。
    """
    try:
        p = Path(path_str).expanduser().resolve()
        for base_dir in IMAGE_DIRS:
            try:
                rel = p.relative_to(base_dir.resolve())
                return "/images/" + str(rel).replace("\\", "/")
            except Exception:
                continue
        return ""
    except Exception:
        return ""


# --------------------------
# DB helpers
# --------------------------


def load_rows(page: int = 1, page_size: int = REVIEW_PAGE_SIZE, md: str = "", sort: str = "memory", ptype: str = "", fav_only: bool = False, todo_only: bool = False):
    """分页读取 review 数据。支持按 MM-DD / 类型 / 只看喜欢 / 只看未分析 过滤与排序。返回 (rows, total_count)."""
    _ensure_favorite_column()
    if not DB_PATH.exists():
        raise SystemExit(f"找不到数据库文件: {DB_PATH}")

    if page < 1:
        page = 1
    if page_size < 1:
        page_size = REVIEW_PAGE_SIZE

    offset = (page - 1) * page_size

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # 从 exif_json 里提取 datetime，再拼 MM-DD
    # 期望格式："YYYY:MM:DD HH:MM:SS"（extract_date_from_exif 也按这个假设）
    dt_expr = "json_extract(exif_json, '$.datetime')"
    md_expr = f"(substr({dt_expr}, 6, 2) || '-' || substr({dt_expr}, 9, 2))"

    where_sql = ""
    where_parts: list[str] = []
    params: list[object] = []

    # 只看未分析：server 启动时同步进来的占位记录（还没生成文案/评分）。
    # 这类记录没有 exif 与 type，再叠加日期/类型筛选只会得到空集，故忽略这两项。
    todo_only = bool(todo_only)
    if todo_only:
        where_parts.append("(caption IS NULL OR side_caption IS NULL)")

    md = (md or "").strip()
    if not todo_only and md and len(md) == 5 and md[2] == "-":
        params.append(md)
        where_parts.append(f"{dt_expr} IS NOT NULL AND {md_expr} = ?")

    # 类型筛选：把 "人物, 日常" 这类多 tag 字段归一化后按单个 tag 匹配
    ptype = (ptype or "").strip()
    if not todo_only and ptype and "," not in ptype and "、" not in ptype:
        params.append(ptype)
        where_parts.append(f"{_type_norm_sql_expr()} LIKE ('%,' || ? || ',%')")

    # 只看喜欢
    if fav_only:
        where_parts.append("COALESCE(favorite, 0) = 1")

    if where_parts:
        where_sql = "WHERE " + " AND ".join(where_parts)

    # total_count 也要跟随过滤
    if where_sql:
        total_count = c.execute(f"SELECT COUNT(1) FROM photo_scores {where_sql}", params).fetchone()[0]
    else:
        total_count = c.execute("SELECT COUNT(1) FROM photo_scores").fetchone()[0]

    # 排序
    sort = (sort or "memory").strip()
    if sort == "beauty":
        order_sql = "ORDER BY COALESCE(beauty_score, -1) DESC, COALESCE(memory_score, -1) DESC, path"
    elif sort == "time_new":
        # 直接按 datetime 字符串排序（固定格式下可按字典序比较）；NULL 放最后
        order_sql = f"ORDER BY ({dt_expr} IS NULL) ASC, {dt_expr} DESC, path"
    elif sort == "time_old":
        order_sql = f"ORDER BY ({dt_expr} IS NULL) ASC, {dt_expr} ASC, path"
    elif sort == "favorite":
        # 喜欢的优先，其次按回忆度/美观度
        order_sql = (
            "ORDER BY COALESCE(favorite, 0) DESC, COALESCE(memory_score, -1) DESC, "
            "COALESCE(beauty_score, -1) DESC, path"
        )
    else:
        # 默认 memory
        order_sql = "ORDER BY COALESCE(memory_score, -1) DESC, COALESCE(beauty_score, -1) DESC, path"

    base_sql = f"""
        SELECT path,
               caption,
               type,
               memory_score,
               beauty_score,
               reason,
               exif_json,
               width,
               height,
               orientation,
               used_at,
               side_caption,
               COALESCE(favorite, 0)
        FROM photo_scores
        {where_sql}
        {order_sql}
        LIMIT ? OFFSET ?
    """

    q_params = list(params) + [page_size, offset]
    rows = c.execute(base_sql, q_params).fetchall()

    conn.close()
    return rows, int(total_count)


def count_pending_photos() -> int:
    """未分析（占位）照片数量，用于页面提示。库不存在或查询异常时返回 0。"""
    if not DB_PATH.exists():
        return 0
    try:
        conn = sqlite3.connect(DB_PATH)
        try:
            return int(conn.execute(
                "SELECT COUNT(1) FROM photo_scores WHERE caption IS NULL OR side_caption IS NULL"
            ).fetchone()[0])
        finally:
            conn.close()
    except Exception:
        return 0


def load_sim_rows():
    if not DB_PATH.exists():
        raise SystemExit(f"找不到数据库文件: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    rows = c.execute(
        """
        SELECT path,
               caption,
               type,
               memory_score,
               beauty_score,
               reason,
               side_caption,
               exif_json,
               width,
               height,
               orientation,
               used_at,
               exif_gps_lat,
               exif_gps_lon,
               exif_city
        FROM photo_scores
        """
    ).fetchall()

    conn.close()
    return rows


# 新增：只加载指定日期集合的照片，加速 /sim
def load_sim_rows_for_dates(dates: list[str]):
    """只加载指定日期（YYYY-MM-DD）集合内的照片，用于 /sim 加速。"""
    if not dates:
        return []
    if not DB_PATH.exists():
        raise SystemExit(f"找不到数据库文件: {DB_PATH}")

    # 过滤掉不合法日期字符串，避免 SQL 注入（虽然我们用参数化，但也别喂垃圾）
    safe_dates = []
    for d in dates:
        d = (d or "").strip()
        if len(d) == 10 and d[4] == "-" and d[7] == "-":
            safe_dates.append(d)
    if not safe_dates:
        return []

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    dt_expr = "json_extract(exif_json, '$.datetime')"
    # exif datetime 形如 YYYY:MM:DD HH:MM:SS，取前 10 位并把 : 替换成 - -> YYYY-MM-DD
    date_expr = f"replace(substr({dt_expr}, 1, 10), ':', '-')"

    placeholders = ",".join(["?"] * len(safe_dates))
    sql = f"""
        SELECT path,
               caption,
               type,
               memory_score,
               beauty_score,
               reason,
               side_caption,
               exif_json,
               width,
               height,
               orientation,
               used_at,
               exif_gps_lat,
               exif_gps_lon,
               exif_city
        FROM photo_scores
        WHERE {dt_expr} IS NOT NULL
          AND {date_expr} IN ({placeholders})
    """

    rows = c.execute(sql, tuple(safe_dates)).fetchall()
    conn.close()
    return rows

def get_photo_meta_by_path(abs_path: str):
    """
    从 DB 找到渲染需要的字段：date/side/lat/lon/city。
    abs_path 必须是数据库里 photo_scores.path 的原值（通常是绝对路径）。
    """
    if not DB_PATH.exists():
        return None

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    row = c.execute(
        """
        SELECT path,
               exif_json,
               side_caption,
               memory_score,
               exif_gps_lat,
               exif_gps_lon,
               exif_city
        FROM photo_scores
        WHERE path = ?
        LIMIT 1
        """,
        (abs_path,),
    ).fetchone()
    conn.close()

    if not row:
        return None

    path, exif_json, side_caption, memory_score, gps_lat, gps_lon, exif_city = row
    date_str = extract_date_from_exif(exif_json)
    if not date_str:
        return None

    return {
        "path": str(path),
        "date": date_str,
        "side": side_caption or "",
        "memory": float(memory_score) if memory_score is not None else None,
        "lat": gps_lat,
        "lon": gps_lon,
        "city": exif_city or "",
    }

def summarize_exif(exif_json: str | None) -> str:
    if not exif_json:
        return ""

    try:
        data = json.loads(exif_json)
    except Exception:
        return ""

    dtv = data.get("datetime")
    make = data.get("make")
    model = data.get("model")
    iso = data.get("iso")
    exp = data.get("exposure_time")
    fnum = data.get("f_number")
    fl = data.get("focal_length")
    lat = data.get("gps_lat")
    lon = data.get("gps_lon")

    parts = []
    if dtv:
        parts.append(f"时间: {dtv}")
    if make or model:
        cam = f"{make or ''} {model or ''}".strip()
        if cam:
            parts.append(f"设备: {cam}")
    exp_parts = []
    if iso:
        exp_parts.append(f"ISO {iso}")
    if exp:
        exp_parts.append(f"快门 {exp}")
    if fnum:
        exp_parts.append(f"光圈 {fnum}")
    if fl:
        exp_parts.append(f"焦距 {fl}")
    if exp_parts:
        parts.append(" / ".join(exp_parts))
    if lat is not None and lon is not None:
        try:
            parts.append(f"GPS: {float(lat):.5f}, {float(lon):.5f}")
        except Exception:
            parts.append(f"GPS: {lat}, {lon}")

    return "；".join(str(p) for p in parts if p)


def extract_date_from_exif(exif_json: str | None) -> str:
    if not exif_json:
        return ""
    try:
        data = json.loads(exif_json)
    except Exception:
        return ""
    dtv = data.get("datetime")
    if not dtv:
        return ""
    try:
        date_part = str(dtv).split()[0]  # "2018:03:18"
        parts = date_part.replace(":", "-").split("-")
        if len(parts) >= 3:
            return f"{parts[0]}-{parts[1]}-{parts[2]}"
    except Exception:
        return ""
    return ""


# --------------------------
# HTML builders
# --------------------------

def build_html(rows, page: int, page_size: int, total_count: int, type_options: list[dict] | None = None, pending_count: int = 0):
    items_html = []
    type_options = type_options or []

    for path, caption, ptype, m_score, b_score, reason, exif_json, width, height, orientation, used_at, side_caption, favorite in rows:
        safe_caption = html.escape(caption or "").replace("\n", "<br>")
        safe_side = html.escape(side_caption or "").replace("\n", "<br>")
        safe_type = html.escape(ptype or "")
        safe_reason = html.escape(reason or "")
        exif_summary = summarize_exif(exif_json)
        safe_exif = html.escape(exif_summary or "")

        date_str = extract_date_from_exif(exif_json)
        safe_date = html.escape(date_str or "")

        md_str = ""
        if date_str and len(date_str) >= 10:
            md_str = date_str[5:10]
        safe_md = html.escape(md_str or "")

        res_str = ""
        if width and height:
            try:
                res_str = f"{int(width)} x {int(height)}"
            except Exception:
                res_str = f"{width} x {height}"
        orient_str = orientation or ""
        used_str = used_at or ""

        img_uri = _make_image_url(str(path))
        if not img_uri:
            continue

        score_html = ""
        if m_score is not None or b_score is not None:
            parts = []
            if m_score is not None:
                parts.append(f"回忆度: {m_score:.1f}")
            if b_score is not None:
                parts.append(f"美观度: {b_score:.1f}")
            score_line = " / ".join(parts)
            score_html = f'<div class="score">{score_line}</div>'

        type_html = f'<div class="type">类型: {safe_type}</div>' if safe_type else ""
        # 未分析（占位）照片给出显式标识，免得被当成加载失败
        pending_html = "" if (caption and side_caption) else '<div class="type"><span class="pending-badge">未分析</span></div>'
        exif_html = f'<div class="exif">{safe_exif}</div>' if safe_exif else ""
        reason_html = f'<div class="reason">理由: {safe_reason}</div>' if safe_reason else ""

        is_fav = bool(favorite)
        fav_class = "fav-btn active" if is_fav else "fav-btn"
        fav_char = "&#9829;" if is_fav else "&#9825;"

        items_html.append(f"""
        <div class="item"
             data-date="{safe_date}"
             data-md="{safe_md}"
             data-memory="{m_score if m_score is not None else ''}"
             data-beauty="{b_score if b_score is not None else ''}"
             data-favorite="{1 if is_fav else 0}"
             data-path="{html.escape(str(path))}">
            <div class="checkbox-overlay" title="点击选中/取消选中">
                <input type="checkbox" class="item-checkbox" data-path="{html.escape(str(path))}">
            </div>
            <button type="button" class="{fav_class}" data-path="{html.escape(str(path))}" title="标记喜欢：analyze_photos 会优先处理">{fav_char}</button>
            <div class="img-wrap">
                <div class="img-spinner" aria-hidden="true"></div>
                <a class="img-link" href="/sim?img={quote(img_uri)}" title="打开该照片的模拟器" onclick="window.stop();">
                    <img src="{img_uri}" loading="lazy" data-full="{img_uri}" onload="this.closest('.img-wrap').classList.add('loaded')" onerror="this.closest('.img-wrap').classList.add('loaded','error')">
                </a>
            </div>
            <div class="side-under">
                <textarea class="side-caption-input" data-path="{html.escape(str(path))}" placeholder="添加/修改一句话文案...">{html.escape(side_caption or "")}</textarea>
                <button class="apply-btn" data-path="{html.escape(str(path))}">应用</button>
            </div>
            <div class="meta" onclick="toggleCheckbox(event, this)">
                <div class="path">{html.escape(str(path))}</div>
                {pending_html}
                {type_html}
                {score_html}
                {reason_html}
                {exif_html}
                <div class="extra">
                    {f"拍摄日期: {safe_date}" if safe_date else ""}
                    {(" · 分辨率: " + html.escape(res_str)) if res_str else ""}
                    {(" · 方向: " + html.escape(orient_str)) if orient_str else ""}
                    {(" · 已上屏: " + html.escape(used_str)) if used_str else ""}
                </div>
                <div class="caption">{safe_caption}</div>
            </div>
        </div>
        """)

    items_str = "\n".join(items_html)
    # 行数据多于实际卡片 = 有照片路径映射不到图片目录，显式告知免得误认为加载失败
    skip_hint = f" · {len(rows) - len(items_html)} 张不在图片目录内未展示" if len(rows) > len(items_html) else ""
    if not items_html:
        items_str = """<div class="empty-tip">没有命中的照片。请调整日期/类型/只看喜欢/只看未分析筛选，或先跑一轮 analyze_photos。</div>"""
    total_pages = (total_count + page_size - 1) // page_size

    # 从请求参数回填（用于显示）
    md_q = (request.args.get("md", "") or "").strip()
    sort_q = (request.args.get("sort", "") or "memory").strip() or "memory"
    type_q = (request.args.get("type", "") or "").strip()
    fav_q = (request.args.get("fav", "") or "").strip() in ("1", "true", "yes", "on")
    todo_q = (request.args.get("todo", "") or "").strip() in ("1", "true", "yes", "on")
    md_hint = f" · 筛选日期 {html.escape(md_q)}" if (md_q and len(md_q) == 5) else ""
    type_hint = f" · 筛选类型 {html.escape(type_q)}" if type_q else ""
    fav_hint = " · 只看喜欢" if fav_q else ""
    todo_hint = " · 只看未分析" if todo_q else ""
    # 不论是否开筛选，都告知还有多少张未分析，免得以为这些照片没入页
    pending_hint = f" · 未分析 {pending_count} 张可勾选“只看未分析”查看" if pending_count else ""

    type_options_html = "".join(
        f'<option value="{html.escape(t["type"])}"{" selected" if t["type"] == type_q else ""}>'
        f'{html.escape(t["type"])} ({t["count"]})</option>'
        for t in type_options
    )
    fav_checked_attr = "checked" if fav_q else ""
    todo_checked_attr = "checked" if todo_q else ""

    html_str = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <title>InkTime照片数据库</title>
  <style>
    :root{{
      --bg: #0b0c10;
      --panel: rgba(255,255,255,0.06);
      --card: rgba(255,255,255,0.10);
      --card2: rgba(255,255,255,0.08);
      --text: rgba(255,255,255,0.92);
      --muted: rgba(255,255,255,0.62);
      --muted2: rgba(255,255,255,0.48);
      --line: rgba(255,255,255,0.14);
      --accent: #8ab4ff;
      --accent2:#9cffd6;
      --shadow: 0 18px 60px rgba(0,0,0,0.45);
      --shadow2: 0 10px 28px rgba(0,0,0,0.35);
      --radius: 14px;
    }}
    body{{
      margin:0;
      padding:0;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif;
      background: radial-gradient(1200px 800px at 20% 0%, rgba(138,180,255,0.18), transparent 45%),
                  radial-gradient(900px 700px at 90% 20%, rgba(156,255,214,0.14), transparent 55%),
                  linear-gradient(180deg, #07080b 0%, #0b0c10 40%, #0b0c10 100%);
      color: var(--text);
    }}
    .container{{
      max-width: 1320px;
      margin: 26px auto 60px;
      padding: 0 18px;
    }}
    h1{{
      font-size: 22px;
      margin: 0 0 8px;
      letter-spacing: 0.2px;
    }}
    .subtitle{{
      font-size: 13px;
      color: var(--muted);
      margin: 0 0 14px;
      line-height: 1.35;
    }}

    .controls{{
      display:flex;
      flex-wrap:wrap;
      gap: 10px;
      align-items:center;
      margin: 12px 0 14px;
      font-size: 13px;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 10px 12px;
      box-shadow: var(--shadow2);
      backdrop-filter: blur(10px);
    }}
    .controls label{{
      display:inline-flex;
      align-items:center;
      gap: 8px;
      color: var(--muted);
      white-space: nowrap;
    }}
    .controls select{{
      padding: 7px 10px;
      font-size: 13px;
      color: var(--text);
      background: rgba(30,30,35,0.95);
      border: 1px solid rgba(255,255,255,0.16);
      border-radius: 10px;
      outline: none;
      cursor: pointer;
    }}
    .controls select option{{
      background: #1a1a1f;
      color: rgba(255,255,255,0.92);
      padding: 8px;
    }}
    .controls select:focus{{
      border-color: rgba(138,180,255,0.7);
      box-shadow: 0 0 0 3px rgba(138,180,255,0.16);
    }}
    .controls button{{
      padding: 7px 12px;
      font-size: 13px;
      cursor: pointer;
      color: var(--text);
      background: rgba(255,255,255,0.10);
      border: 1px solid rgba(255,255,255,0.16);
      border-radius: 10px;
      transition: transform .08s ease, background .15s ease, border-color .15s ease, opacity .15s ease;
    }}
    .controls button:hover{{
      background: rgba(255,255,255,0.14);
      border-color: rgba(255,255,255,0.26);
    }}
    .controls button:active{{
      transform: translateY(1px);
    }}
    .controls button:disabled{{
      opacity: 0.45;
      cursor: not-allowed;
    }}
    .controls.pager{{
      background: rgba(255,255,255,0.05);
    }}

    .status{{
      font-size: 12px;
      color: var(--muted);
      margin: 8px 0 12px;
    }}

    .grid{{
      display:grid;
      grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
      gap: 16px;
    }}
    .item{{
      background: linear-gradient(180deg, var(--card) 0%, var(--card2) 100%);
      border: 1px solid rgba(255,255,255,0.14);
      border-radius: var(--radius);
      overflow: hidden;
      box-shadow: var(--shadow2);
      display:flex;
      flex-direction:column;
      transition: transform .12s ease, border-color .15s ease, box-shadow .15s ease;
      position: relative;
    }}
    .item:hover{{
      transform: translateY(-2px);
      border-color: rgba(138,180,255,0.38);
      box-shadow: var(--shadow);
    }}
    .item.selected{{
      border-color: #4CAF50;
      box-shadow: 0 0 12px rgba(76, 175, 80, 0.5);
    }}
    .checkbox-overlay{{
      position: absolute;
      top: 8px;
      left: 8px;
      z-index: 10;
    }}
    .item-checkbox{{
      width: 24px;
      height: 24px;
      cursor: pointer;
      accent-color: #4CAF50;
    }}
    .fav-btn{{
      position: absolute;
      top: 8px;
      right: 8px;
      z-index: 10;
      width: 34px;
      height: 34px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 19px;
      line-height: 1;
      cursor: pointer;
      color: rgba(255,255,255,0.75);
      background: rgba(0,0,0,0.45);
      border: 1px solid rgba(255,255,255,0.22);
      border-radius: 999px;
      transition: transform .08s ease, color .15s ease, background .15s ease, border-color .15s ease;
    }}
    .fav-btn:hover{{
      color: #ff8fab;
      border-color: rgba(255,143,171,0.6);
    }}
    .fav-btn:active{{
      transform: translateY(1px) scale(0.96);
    }}
    .fav-btn.active{{
      color: #ff5c8a;
      background: rgba(255,92,138,0.20);
      border-color: rgba(255,92,138,0.55);
    }}
    .item.favorited{{
      border-color: rgba(255,92,138,0.45);
    }}
    .controls input[type="checkbox"]{{
      width: 16px;
      height: 16px;
      cursor: pointer;
      accent-color: #ff5c8a;
    }}
    .empty-tip{{
      grid-column: 1 / -1;
      padding: 26px 16px;
      text-align: center;
      font-size: 13px;
      color: var(--muted);
      background: var(--panel);
      border: 1px dashed var(--line);
      border-radius: var(--radius);
    }}

    .img-wrap{{
      width:100%;
      position: relative;
      background: rgba(0,0,0,0.55);
      display:flex;
      align-items:center;
      justify-content:center;
      max-height: 260px;
      overflow:hidden;
    }}
    .img-wrap img{{
      width:100%;
      height:auto;
      display:block;
      object-fit: cover;
      filter: saturate(1.04) contrast(1.02);
    }}
    .img-spinner{{
      position:absolute;
      inset:0;
      z-index:5;
      display:flex;
      align-items:center;
      justify-content:center;
      background: rgba(0,0,0,0.35);
      transition: opacity .25s ease, visibility .25s ease;
    }}
    .img-spinner::before{{
      content:"";
      width:26px;
      height:26px;
      border:3px solid rgba(255,255,255,0.22);
      border-top-color: var(--accent);
      border-radius:50%;
      animation: inkspin .8s linear infinite;
    }}
    .img-wrap.loaded .img-spinner{{
      opacity:0;
      visibility:hidden;
    }}
    @keyframes inkspin{{ to{{ transform: rotate(360deg); }} }}

    #hoverPreview{{
      position:fixed;
      z-index:9999;
      display:none;
      pointer-events:none;
      padding:6px;
      background: rgba(10,12,16,0.92);
      border:1px solid var(--line);
      border-radius:12px;
      box-shadow: var(--shadow);
    }}
    #hoverPreview.show{{ display:block; }}
    #hoverPreview img{{
      display:block;
      max-width:46vw;
      max-height:82vh;
      border-radius:8px;
    }}
    .img-link{{ display:block; width:100%; }}
    .img-link:link, .img-link:visited{{ text-decoration:none; }}

    .side-under{{
      padding: 10px 12px 0;
      font-size: 12px;
      color: var(--text);
      line-height: 1.45;
      word-break: break-word;
      opacity: 0.92;
    }}
    .side-under textarea{{
      width: 100%;
      min-height: 44px;
      padding: 6px 8px;
      font-size: 12px;
      line-height: 1.45;
      color: var(--text);
      background: rgba(0,0,0,0.25);
      border: 1px solid rgba(255,255,255,0.14);
      border-radius: 8px;
      resize: vertical;
      outline: none;
      box-sizing: border-box;
    }}
    .side-under textarea:focus{{
      border-color: rgba(138,180,255,0.7);
      box-shadow: 0 0 0 3px rgba(138,180,255,0.16);
    }}
    .side-under .apply-btn{{
      margin-top: 6px;
      padding: 4px 10px;
      font-size: 11px;
      cursor: pointer;
      color: var(--text);
      background: rgba(76,175,80,0.25);
      border: 1px solid rgba(76,175,80,0.5);
      border-radius: 6px;
      transition: all .12s ease;
    }}
    .side-under .apply-btn:hover{{
      background: rgba(76,175,80,0.35);
      border-color: rgba(76,175,80,0.7);
    }}
    .side-under .apply-btn:active{{
      transform: translateY(1px);
    }}
    .side-under .apply-btn:disabled{{
      opacity: 0.5;
      cursor: not-allowed;
    }}

    .meta{{
      padding: 10px 12px 12px;
      font-size: 13px;
      color: var(--text);
    }}
    .path{{
      font-size: 11px;
      color: var(--muted2);
      margin-bottom: 6px;
      word-break: break-all;
    }}
    .type{{
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 4px;
    }}
    .pending-badge{{
      display: inline-block;
      font-size: 11px;
      font-weight: 650;
      color: var(--accent);
      background: rgba(138,180,255,0.14);
      border: 1px solid rgba(138,180,255,0.34);
      border-radius: 999px;
      padding: 1px 8px;
    }}
    .score{{
      font-size: 13px;
      font-weight: 650;
      margin-bottom: 6px;
      color: var(--accent2);
    }}
    .reason{{
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 6px;
      line-height: 1.45;
    }}
    .exif{{
      font-size: 11px;
      color: var(--muted2);
      margin-bottom: 8px;
      line-height: 1.45;
    }}
    .extra{{
      font-size: 11px;
      color: var(--muted2);
      margin-bottom: 8px;
      line-height: 1.45;
    }}
    .caption{{
      margin-top: 6px;
      font-size: 13px;
      line-height: 1.55;
      color: var(--text);
    }}

    @media (max-width: 560px){{
      .container{{ padding: 0 14px; }}
      .grid{{ grid-template-columns: 1fr; }}
      .controls{{ gap: 8px; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <h1>InkTime照片数据库</h1>
    <div class="subtitle">
      数据库：{html.escape(str(DB_PATH))}{md_hint}{type_hint}{fav_hint}{todo_hint}{pending_hint}{skip_hint} · 当前页 {page} · 本页 {len(rows)} 张 · 筛选结果 {total_count} 张（每页 {page_size} 张）
    </div>

    <div class="controls">
      <label>
        月份：
        <select id="monthFilter">
          <option value="">全部</option>
          <option value="01">1 月</option><option value="02">2 月</option><option value="03">3 月</option>
          <option value="04">4 月</option><option value="05">5 月</option><option value="06">6 月</option>
          <option value="07">7 月</option><option value="08">8 月</option><option value="09">9 月</option>
          <option value="10">10 月</option><option value="11">11 月</option><option value="12">12 月</option>
        </select>
      </label>
      <label>
        日期：
        <select id="dayFilter">
          <option value="">全部</option>
          {''.join([f'<option value="{i:02d}">{i} 日</option>' for i in range(1, 32)])}
        </select>
      </label>
      <label>
        类型：
        <select id="typeFilter">
          <option value="">全部</option>
          {type_options_html}
        </select>
      </label>
      <label>
        排序：
        <select id="sortBy">
          <option value="memory">按回忆度</option>
          <option value="beauty">按美观度</option>
          <option value="favorite">喜欢的优先</option>
          <option value="time_new">按时间（新→旧）</option>
          <option value="time_old">按时间（旧→新）</option>
        </select>
      </label>
      <label>
        <input type="checkbox" id="favFilter" {fav_checked_attr}>
        只看喜欢
      </label>
      <label>
        <input type="checkbox" id="todoFilter" {todo_checked_attr}>
        只看未分析
      </label>
      <button type="button" id="randomDateBtn">随机一天</button>
      <button type="button" id="homeBtn">回到首页</button>
      <button type="button" id="clearCaptionBtn" style="margin-left: 10px; background: rgba(255,82,82,0.2); border-color: rgba(255,82,82,0.4);">清除文案</button>
      <button type="button" id="batchFavBtn" style="background: rgba(255,92,138,0.2); border-color: rgba(255,92,138,0.4);">收藏选中</button>
      <button type="button" id="renderImageBtn" style="background: rgba(76,175,80,0.2); border-color: rgba(76,175,80,0.4);">渲染图片</button>
    </div>

    <div class="controls pager" style="justify-content: space-between;">
      <div>
        <button type="button" id="prevPageBtn">上一页</button>
        <button type="button" id="nextPageBtn">下一页</button>
      </div>
      <div class="subtitle" style="margin:0;">第 <span id="pageNum">{page}</span> 页 / 共 <span id="pageTotal">{total_pages}</span> 页</div>
    </div>

    <div class="status" id="statusLine"></div>

    <div class="grid">
      {items_str}
    </div>

    <div class="controls pager" style="justify-content: space-between; margin-top: 18px;">
      <div>
        <button type="button" id="prevPageBtnBottom">上一页</button>
        <button type="button" id="nextPageBtnBottom">下一页</button>
      </div>
      <div class="subtitle" style="margin:0;">第 <span>{page}</span> 页 / 共 <span>{total_pages}</span> 页</div>
    </div>
  </div>

  <div id="hoverPreview"><img alt=""></div>

  <script>
    document.addEventListener('DOMContentLoaded', function () {{
      const monthSelect = document.getElementById('monthFilter');
      const daySelect = document.getElementById('dayFilter');
      const typeSelect = document.getElementById('typeFilter');
      const favFilterBox = document.getElementById('favFilter');
      const todoFilterBox = document.getElementById('todoFilter');
      const sortSelect = document.getElementById('sortBy');
      const statusLine = document.getElementById('statusLine');
      const randomBtn = document.getElementById('randomDateBtn');
      const homeBtn = document.getElementById('homeBtn');
      const clearCaptionBtn = document.getElementById('clearCaptionBtn');
      const batchFavBtn = document.getElementById('batchFavBtn');
      const renderImageBtn = document.getElementById('renderImageBtn');

      const currentPage = {page};
      const totalPages = {total_pages};
      const prevBtn = document.getElementById('prevPageBtn');
      const nextBtn = document.getElementById('nextPageBtn');
      const prevBtnBottom = document.getElementById('prevPageBtnBottom');
      const nextBtnBottom = document.getElementById('nextPageBtnBottom');

      function toggleCheckbox(event, metaDiv) {{
        const itemDiv = metaDiv.closest('.item');
        if (!itemDiv) return;
        const checkbox = itemDiv.querySelector('.item-checkbox');
        if (checkbox && event.target !== checkbox) {{
          checkbox.checked = !checkbox.checked;
          itemDiv.classList.toggle('selected', checkbox.checked);
        }}
      }}

      function getSelectedPaths() {{
        const selected = [];
        document.querySelectorAll('.item-checkbox:checked').forEach(cb => {{
          selected.push(cb.dataset.path);
        }});
        return selected;
      }}

      async function clearCaptions() {{
        const paths = getSelectedPaths();
        if (!paths.length) {{
          statusLine.textContent = '请先选择要清除文案的照片';
          return;
        }}
        if (!confirm(`确定要清除 ${{paths.length}} 张照片的文案吗？`)) return;
        try {{
          const resp = await fetch('/api/clear_captions', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify({{ paths }})
          }});
          const result = await resp.json();
          if (result.success) {{
            statusLine.textContent = `已清除 ${{result.count}} 张照片的文案`;
            setTimeout(() => window.location.reload(), 1500);
          }} else {{
            statusLine.textContent = '清除失败: ' + (result.error || '未知错误');
          }}
        }} catch (e) {{
          statusLine.textContent = '请求失败: ' + e;
        }}
      }}

      async function renderImages() {{
        const paths = getSelectedPaths();
        if (!paths.length) {{
          statusLine.textContent = '请先选择要渲染的照片';
          return;
        }}
        if (!confirm(`确定要渲染 ${{paths.length}} 张照片吗？`)) return;
        try {{
          const resp = await fetch('/api/render_images', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify({{ paths }})
          }});
          const result = await resp.json();
          if (result.success) {{
            statusLine.textContent = `已渲染 ${{result.count}} 张照片`;
          }} else {{
            statusLine.textContent = '渲染失败: ' + (result.error || '未知错误');
          }}
        }} catch (e) {{
          statusLine.textContent = '请求失败: ' + e;
        }}
      }}

      // 单张标记/取消喜欢（不刷新页面，就地更新）
      function paintFavButton(btn, isFav) {{
        btn.classList.toggle('active', isFav);
        btn.innerHTML = isFav ? '&#9829;' : '&#9825;';
        const itemDiv = btn.closest('.item');
        if (itemDiv) {{
          itemDiv.dataset.favorite = isFav ? '1' : '0';
          itemDiv.classList.toggle('favorited', isFav);
        }}
      }}

      async function toggleFavorite(btn) {{
        const isFav = !btn.classList.contains('active');
        btn.disabled = true;
        try {{
          const resp = await fetch('/api/set_favorite', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify({{ paths: [btn.dataset.path], favorite: isFav ? 1 : 0 }})
          }});
          const result = await resp.json();
          if (result.success) {{
            paintFavButton(btn, isFav);
            statusLine.textContent = isFav ? '已标记喜欢（分析时会优先处理）' : '已取消喜欢';
          }} else {{
            statusLine.textContent = '标记失败: ' + (result.error || '未知错误');
          }}
        }} catch (e) {{
          statusLine.textContent = '请求失败: ' + e;
        }} finally {{
          btn.disabled = false;
        }}
      }}

      // 批量收藏选中照片
      async function batchFavorite() {{
        const paths = getSelectedPaths();
        if (!paths.length) {{
          statusLine.textContent = '请先勾选要收藏的照片';
          return;
        }}
        try {{
          const resp = await fetch('/api/set_favorite', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify({{ paths, favorite: 1 }})
          }});
          const result = await resp.json();
          if (result.success) {{
            statusLine.textContent = `已收藏 ${{result.count}} 张照片`;
            setTimeout(() => window.location.reload(), 800);
          }} else {{
            statusLine.textContent = '收藏失败: ' + (result.error || '未知错误');
          }}
        }} catch (e) {{
          statusLine.textContent = '请求失败: ' + e;
        }}
      }}

      async function updateSideCaption(path, sideCaption, btn) {{
        const originalText = btn.textContent;
        btn.disabled = true;
        btn.textContent = '保存中...';
        try {{
          const resp = await fetch('/api/update_side_caption', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify({{ path, side_caption: sideCaption }})
          }});
          const result = await resp.json();
          if (result.success) {{
            statusLine.textContent = `已保存side_caption`;
            btn.textContent = '已保存';
            setTimeout(() => {{
              btn.textContent = '应用';
            }}, 1500);
          }} else {{
            statusLine.textContent = '保存失败: ' + (result.error || '未知错误');
            btn.textContent = originalText;
          }}
        }} catch (e) {{
          statusLine.textContent = '请求失败: ' + e;
          btn.textContent = originalText;
        }} finally {{
          btn.disabled = false;
        }}
      }}

      if (clearCaptionBtn) clearCaptionBtn.addEventListener('click', clearCaptions);
      if (batchFavBtn) batchFavBtn.addEventListener('click', batchFavorite);
      if (renderImageBtn) renderImageBtn.addEventListener('click', renderImages);

      // 心形按钮：阻止冒泡（不要触发卡片选中）
      document.querySelectorAll('.fav-btn').forEach(btn => {{
        btn.addEventListener('click', function (ev) {{
          ev.preventDefault();
          ev.stopPropagation();
          toggleFavorite(this);
        }});
      }});

      // 已喜欢卡片初始描边
      document.querySelectorAll('.item[data-favorite="1"]').forEach(el => el.classList.add('favorited'));

      // 为所有应用按钮添加点击事件
      document.querySelectorAll('.apply-btn').forEach(btn => {{
        btn.addEventListener('click', function() {{
          const path = this.dataset.path;
          const textarea = document.querySelector(`textarea.side-caption-input[data-path="${{CSS.escape(path)}}"]`);
          if (textarea) {{
            updateSideCaption(path, textarea.value, this);
          }}
        }});
      }});

      // 任何跳转前先中断当前页面的图片/资源加载，避免请求排队导致“点击无响应”
      function navigateTo(urlStr) {{
        try {{
          window.stop();
        }} catch (e) {{
          // ignore
        }}
        window.location.href = urlStr;
      }}

      function getParams() {{
        const url = new URL(window.location.href);
        const md = (url.searchParams.get('md') || '').trim();
        const sort = (url.searchParams.get('sort') || '').trim() || 'memory';
        const type = (url.searchParams.get('type') || '').trim();
        const fav = (url.searchParams.get('fav') || '').trim() === '1';
        const todo = (url.searchParams.get('todo') || '').trim() === '1';
        const page = parseInt(url.searchParams.get('page') || '1', 10) || 1;
        return {{ url, md, sort, type, fav, todo, page }};
      }}

      function setSelectsFromUrl() {{
        const p = getParams();
        // sort
        if (sortSelect) sortSelect.value = p.sort;
        // type
        if (typeSelect) typeSelect.value = p.type;
        // fav
        if (favFilterBox) favFilterBox.checked = p.fav;
        // todo（只看未分析）
        if (todoFilterBox) todoFilterBox.checked = p.todo;
        // md -> month/day
        if (p.md && p.md.length === 5 && p.md.indexOf('-') === 2) {{
          const parts = p.md.split('-');
          if (parts.length === 2) {{
            if (monthSelect) monthSelect.value = parts[0];
            if (daySelect) daySelect.value = parts[1];
          }}
          if (statusLine) statusLine.textContent = '当前筛选：' + p.md + '（全库）';
        }} else {{
          if (monthSelect) monthSelect.value = '';
          if (daySelect) daySelect.value = '';
          if (statusLine) statusLine.textContent = '';
        }}
      }}

      function buildReviewUrl(md, sort, page, type, fav, todo) {{
        const url = new URL(window.location.href);
        url.pathname = '/review';
        if (md && md.length === 5 && md.indexOf('-') === 2) url.searchParams.set('md', md);
        else url.searchParams.delete('md');
        if (type) url.searchParams.set('type', type);
        else url.searchParams.delete('type');
        if (fav) url.searchParams.set('fav', '1');
        else url.searchParams.delete('fav');
        if (todo) url.searchParams.set('todo', '1');
        else url.searchParams.delete('todo');
        if (sort) url.searchParams.set('sort', sort);
        else url.searchParams.delete('sort');
        url.searchParams.set('page', String(page || 1));
        return url.toString();
      }}

      function currentFilters() {{
        const p = getParams();
        return {{
          md: p.md,
          sort: (sortSelect && sortSelect.value) ? sortSelect.value : p.sort,
          type: (typeSelect && typeSelect.value) ? typeSelect.value : '',
          fav: !!(favFilterBox && favFilterBox.checked),
          todo: !!(todoFilterBox && todoFilterBox.checked)
        }};
      }}

      function goPage(p) {{
        const f = currentFilters();
        navigateTo(buildReviewUrl(f.md, f.sort, p, f.type, f.fav, f.todo));
      }}

      function goHome() {{
        const f = currentFilters();
        navigateTo(buildReviewUrl('', f.sort || 'memory', 1, f.type, f.fav, f.todo));
      }}

      async function pickRandomDate() {{
        // 从后端拿“真实存在的日期集合”，前端随机一个，然后让后端按 md 过滤
        try {{
          // 先停止当前页面的图片加载，释放连接
          try {{ window.stop(); }} catch (e) {{}}
          const resp = await fetch('/api/md_list');
          if (!resp.ok) throw new Error('HTTP ' + resp.status);
          const data = await resp.json();
          const arr = Array.isArray(data) ? data : (Array.isArray(data.md_list) ? data.md_list : []);
          if (!arr.length) {{
            if (statusLine) statusLine.textContent = '全库没有任何可用日期（exif datetime 缺失）。';
            return;
          }}
          const idx = Math.floor(Math.random() * arr.length);
          const md = String(arr[idx] || '').trim();
          const f = currentFilters();
          navigateTo(buildReviewUrl(md, f.sort || 'memory', 1, f.type, f.fav, f.todo));
        }} catch (e) {{
          if (statusLine) statusLine.textContent = '随机失败：' + e;
        }}
      }}

      function onMonthDayChange() {{
        const mVal = (monthSelect && monthSelect.value) ? monthSelect.value : '';
        const dVal = (daySelect && daySelect.value) ? daySelect.value : '';
        const f = currentFilters();

        if (!mVal && !dVal) {{
          navigateTo(buildReviewUrl('', f.sort, 1, f.type, f.fav, f.todo));
          return;
        }}
        if (mVal && dVal) {{
          const md = mVal + '-' + dVal;
          navigateTo(buildReviewUrl(md, f.sort, 1, f.type, f.fav, f.todo));
          return;
        }}
        // 只选了一个，不跳转，避免生成无意义的 md
      }}

      function onSortChange() {{
        const f = currentFilters();
        navigateTo(buildReviewUrl(f.md, f.sort, 1, f.type, f.fav, f.todo));
      }}

      function onTypeChange() {{
        const f = currentFilters();
        navigateTo(buildReviewUrl(f.md, f.sort, 1, f.type, f.fav, f.todo));
      }}

      function onFavFilterChange() {{
        const f = currentFilters();
        navigateTo(buildReviewUrl(f.md, f.sort, 1, f.type, f.fav, f.todo));
      }}

      function onTodoFilterChange() {{
        const f = currentFilters();
        // 未分析照片不参与日期/类型筛选，勾上时顺手清掉，避免 UI 与结果不一致
        navigateTo(buildReviewUrl('', f.sort, 1, f.todo ? '' : f.type, f.fav, f.todo));
      }}

      // 分页按钮
      if (prevBtn) {{
        prevBtn.disabled = currentPage <= 1;
        prevBtn.addEventListener('click', () => goPage(Math.max(1, currentPage - 1)));
      }}
      if (nextBtn) {{
        nextBtn.disabled = currentPage >= totalPages;
        nextBtn.addEventListener('click', () => goPage(Math.min(totalPages, currentPage + 1)));
      }}
      if (prevBtnBottom) {{
        prevBtnBottom.disabled = currentPage <= 1;
        prevBtnBottom.addEventListener('click', () => goPage(Math.max(1, currentPage - 1)));
      }}
      if (nextBtnBottom) {{
        nextBtnBottom.disabled = currentPage >= totalPages;
        nextBtnBottom.addEventListener('click', () => goPage(Math.min(totalPages, currentPage + 1)));
      }}

      if (monthSelect) monthSelect.addEventListener('change', onMonthDayChange);
      if (daySelect) daySelect.addEventListener('change', onMonthDayChange);
      if (typeSelect) typeSelect.addEventListener('change', onTypeChange);
      if (favFilterBox) favFilterBox.addEventListener('change', onFavFilterChange);
      if (todoFilterBox) todoFilterBox.addEventListener('change', onTodoFilterChange);
      if (sortSelect) sortSelect.addEventListener('change', onSortChange);
      if (randomBtn) randomBtn.addEventListener('click', pickRandomDate);
      if (homeBtn) homeBtn.addEventListener('click', goHome);

      // 兜底：用户在图片疯狂加载时点击任何链接/按钮，先 stop()，避免导航请求排队
      document.addEventListener('click', function (ev) {{
        const t = ev.target;
        if (!t) return;
        const a = t.closest ? t.closest('a') : null;
        const btn = t.closest ? t.closest('button') : null;
        // 只要是链接或按钮点击，就先中断当前加载
        if (a || btn) {{
          try {{ window.stop(); }} catch (e) {{}}
        }}
      }}, true);

      // 鼠标悬停大图预览（复用卡片里的原图 URL，浏览器已有缓存）
      (function setupHoverPreview() {{
        const preview = document.getElementById('hoverPreview');
        if (!preview) return;
        const previewImg = preview.querySelector('img');
        let hideTimer = null;

        function position(x, y) {{
          const pad = 16;
          const vw = window.innerWidth;
          const vh = window.innerHeight;
          // 先量一下尺寸（可能为 0，下一帧再定位）
          const w = preview.offsetWidth || 320;
          const h = preview.offsetHeight || 240;
          let left = x + pad;
          let top = y + pad;
          if (left + w > vw - 8) left = Math.max(8, x - w - pad);
          if (top + h > vh - 8) top = Math.max(8, y - h - pad);
          preview.style.left = left + 'px';
          preview.style.top = top + 'px';
        }}

        function show(item, x, y) {{
          const img = item.querySelector('.img-wrap img');
          if (!img) return;
          const src = img.getAttribute('data-full') || img.getAttribute('src');
          if (!src) return;
          if (hideTimer) {{ clearTimeout(hideTimer); hideTimer = null; }}
          if (previewImg.getAttribute('src') !== src) previewImg.setAttribute('src', src);
          preview.classList.add('show');
          position(x, y);
        }}

        function hide() {{
          // 小延迟，避免在卡片间移动时闪烁
          if (hideTimer) clearTimeout(hideTimer);
          hideTimer = setTimeout(() => preview.classList.remove('show'), 120);
        }}

        document.querySelectorAll('.item').forEach(item => {{
          item.addEventListener('mouseenter', (ev) => show(item, ev.clientX, ev.clientY));
          item.addEventListener('mousemove', (ev) => {{
            if (preview.classList.contains('show')) position(ev.clientX, ev.clientY);
          }});
          item.addEventListener('mouseleave', hide);
        }});
        window.addEventListener('scroll', () => preview.classList.remove('show'), {{ passive: true }});
      }})();

      setSelectsFromUrl();
    }});
  </script>
</body>
</html>
"""
    return html_str


def build_simulator_html(sim_rows, selected_img: str = "", manual_items=None):
    print(f"[DEBUG] build_simulator_html - 开始")
    print(f"[DEBUG] build_simulator_html - sim_rows 类型: {type(sim_rows)}, 数量: {len(sim_rows) if sim_rows else 0}")
    print(f"[DEBUG] build_simulator_html - manual_items 是否存在: {manual_items is not None}")
    if manual_items is not None:
        print(f"[DEBUG] build_simulator_html - manual_items 数量: {len(manual_items)}")
        for i, item in enumerate(manual_items):
            print(f"[DEBUG] build_simulator_html - manual_items[{i}]: {item}")
    
    # 构建 items 列表
    if manual_items is not None:
        items = manual_items
    else:
        if not sim_rows:
            sim_rows = []
        items = []

    def _parse_tags(ptype_val) -> list[str]:
        # 统一走模块级容错解析（/review 类型筛选用的是同一套切分规则）
        return parse_type_tags(ptype_val)

    if manual_items is None:
        for (
            path,
            caption,
            ptype,
            memory_score,
            beauty_score,
            reason,
            side_caption,
            exif_json,
            width,
            height,
            orientation,
            used_at,
            gps_lat,
            gps_lon,
            exif_city,
        ) in sim_rows:
            date_str = extract_date_from_exif(exif_json)
            if not date_str:
                continue
            img_uri = _make_image_url(str(path))
            if not img_uri:
                continue

            # tags: 保证为数组，优先解析 JSON/容错
            type_value = _parse_tags(ptype)

            items.append({
                "path": img_uri,
                "date": date_str,
                "memory": float(memory_score) if memory_score is not None else None,
                "beauty": float(beauty_score) if beauty_score is not None else None,
                "city": exif_city or "",
                "lat": gps_lat,
                "lon": gps_lon,
                "side": side_caption or "",
                "caption": caption or "",
                "type": type_value,
                "reason": reason or "",
                "exif_json": exif_json or "",
                "exif_summary": summarize_exif(exif_json) if exif_json else "",
                "width": width if width is not None else "",
                "height": height if height is not None else "",
                "orientation": orientation or "",
                "used_at": used_at or "",
            })

    data_json = json.dumps(items, ensure_ascii=False).replace("</", "<\\/") if items else "[]"
    selected_json = json.dumps(selected_img or "", ensure_ascii=False).replace("</", "<\\/")
    
    print(f"[DEBUG] build_simulator_html - items 数量: {len(items)}")
    print(f"[DEBUG] build_simulator_html - selected_img: {repr(selected_img)}")
    print(f"[DEBUG] build_simulator_html - items 中的路径: {[item['path'] for item in items]}")
    for i, item in enumerate(items):
        print(f"[DEBUG] build_simulator_html - 完整 item[{i}]:")
        for key, value in item.items():
            print(f"[DEBUG] build_simulator_html -   {key}: {repr(value)}")

    html_str = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <title>墨水屏渲染效果预览</title>
  <style>
    :root {{
      --bg: #0b0c10;
      --panel: rgba(255,255,255,0.06);
      --line: rgba(255,255,255,0.14);
      --text: rgba(255,255,255,0.92);
      --muted: rgba(255,255,255,0.62);
      --muted2: rgba(255,255,255,0.48);
      --accent: #8ab4ff;
      --accent2: #9cffd6;
      --shadow: 0 18px 60px rgba(0,0,0,0.45);
      --shadow2: 0 10px 28px rgba(0,0,0,0.35);
      --radius: 14px;
    }}
    body {{
      margin:0; padding:0;
      font-family:-apple-system,BlinkMacSystemFont,system-ui,sans-serif;
      background: radial-gradient(1200px 800px at 20% 0%, rgba(138,180,255,0.18), transparent 45%),
                  radial-gradient(900px 700px at 90% 20%, rgba(156,255,214,0.14), transparent 55%),
                  linear-gradient(180deg, #07080b 0%, #0b0c10 40%, #0b0c10 100%);
      color: var(--text);
    }}
    .container {{
      max-width: 1120px;
      margin: 22px auto 42px;
      padding: 0 16px;
    }}
    a.back {{
      display:inline-block;
      margin-bottom: 10px;
      color: var(--accent);
      text-decoration: none;
    }}
    h1 {{
      font-size: 22px;
      margin: 0 0 8px;
      letter-spacing: 0.2px;
    }}
    .subtitle {{
      font-size: 13px;
      color: var(--muted);
      margin-bottom: 14px;
      line-height: 1.45;
    }}
    .controls {{
      display:flex;
      align-items:center;
      gap: 10px;
      margin-bottom: 14px;
      font-size: 13px;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 10px 12px;
      box-shadow: var(--shadow2);
      backdrop-filter: blur(10px);
    }}
    .controls button {{
      padding: 7px 12px;
      font-size: 13px;
      cursor: pointer;
      color: var(--text);
      background: rgba(255,255,255,0.10);
      border: 1px solid rgba(255,255,255,0.16);
      border-radius: 10px;
      transition: transform .08s ease, background .15s ease, border-color .15s ease, opacity .15s ease;
    }}
    .controls button:hover {{
      background: rgba(255,255,255,0.14);
      border-color: rgba(255,255,255,0.26);
    }}
    .controls button:active {{
      transform: translateY(1px);
    }}

    .status {{
      font-size: 12px;
      color: var(--muted);
      margin: 6px 0 10px;
      min-height: 16px;
    }}

    .preview-wrap {{
      display:flex;
      flex-wrap:wrap;
      gap: 16px;
      align-items: flex-start;
    }}
    .canvas-box {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 10px;
      box-shadow: var(--shadow2);
      backdrop-filter: blur(10px);
    }}
    .canvas-box h2 {{
      font-size: 13px;
      margin: 0 0 8px;
      color: rgba(255,255,255,0.78);
    }}
    #previewCanvas {{
      display:block;
      background:#fff;
      border: 1px solid rgba(255,255,255,0.18);
      border-radius: 10px;
    }}

    .meta-box {{
      flex: 1;
      min-width: 320px;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 12px;
      box-shadow: var(--shadow2);
      backdrop-filter: blur(10px);
      font-size: 16px;
      line-height: 1.75;
    }}
    .meta-title {{
      font-size: 13px;
      color: rgba(255,255,255,0.78);
      margin: 0 0 10px;
    }}
    .kpi {{
      display:grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-bottom: 12px;
      padding-bottom: 10px;
      border-bottom: 1px solid rgba(255,255,255,0.10);
    }}
    .kpi .cell {{
      background: rgba(255,255,255,0.06);
      border: 1px solid rgba(255,255,255,0.10);
      border-radius: 12px;
      padding: 10px;
    }}
    .kpi .label {{
      font-size: 11px;
      color: var(--muted2);
      margin-bottom: 4px;
    }}
    .kpi .value {{
      font-size: 16px;
      font-weight: 700;
      color: var(--text);
      line-height: 1.2;
      word-break: break-word;
    }}
    .kpi .value.accent {{
      color: var(--accent2);
    }}

    .field {{
      display:flex;
      gap: 10px;
      margin-bottom: 8px;
      line-height: 1.45;
      font-size: 12px;
    }}
    .field .label {{
      width: 92px;
      flex: 0 0 92px;
      color: var(--muted2);
    }}
    .field .value {{
      flex: 1;
      color: var(--text);
      word-break: break-word;
    }}
    .mono {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
      font-size: 11px;
      color: rgba(255,255,255,0.80);
      white-space: pre-wrap;
      word-break: break-word;
      background: rgba(0,0,0,0.22);
      border: 1px solid rgba(255,255,255,0.10);
      border-radius: 12px;
      padding: 10px;
    }}

    .section {{
      padding-top: 10px;
      margin-top: 10px;
      border-top: 1px solid rgba(255,255,255,0.10);
    }}
    .section:first-of-type {{
      padding-top: 0;
      margin-top: 0;
      border-top: none;
    }}
    .section-title {{
      display:flex;
      align-items:center;
      justify-content: space-between;
      gap: 10px;
      font-size: 12px;
      color: rgba(255,255,255,0.78);
      margin: 0 0 8px;
      letter-spacing: .2px;
    }}

    .chips {{
      display:flex;
      flex-wrap:wrap;
      gap: 8px;
      margin: 12px 0 14px;
    }}
    .chip {{
      display:inline-flex;
      align-items:center;
      gap: 6px;
      padding: 6px 10px;
      border-radius: 999px;
      font-size: 12px;
      line-height: 1;
      border: 1px solid rgba(255,255,255,0.18);
      background: rgba(255,255,255,0.07);
      color: rgba(255,255,255,0.92);
      user-select: none;
    }}
    .chip-dot {{
      width: 8px;
      height: 8px;
      border-radius: 999px;
      background: rgba(255,255,255,0.7);
      flex: 0 0 8px;
    }}

    .big-text {{
      font-size: 13px;
      line-height: 1.55;
      color: rgba(255,255,255,0.92);
      padding: 10px 12px;
      background: rgba(255,255,255,0.06);
      border: 1px solid rgba(255,255,255,0.10);
      border-radius: 12px;
      word-break: break-word;
      white-space: pre-wrap;
    }}

    details.fold {{
      background: rgba(255,255,255,0.04);
      border: 1px solid rgba(255,255,255,0.10);
      border-radius: 12px;
      padding: 10px 12px;
      margin-top: 18px;
      font-size: 14px;
    }}
    details.fold > summary {{
      cursor: pointer;
      list-style: none;
      outline: none;
      color: rgba(255,255,255,0.86);
      font-size: 12px;
      display:flex;
      align-items:center;
      justify-content: space-between;
      gap: 10px;
    }}
    details.fold > summary::-webkit-details-marker {{ display: none; }}
    .fold-hint {{
      color: rgba(255,255,255,0.55);
      font-size: 11px;
    }}

    .kv-grid {{
      display:grid;
      grid-template-columns: 92px 1fr;
      gap: 8px 10px;
      margin-top: 10px;
      font-size: 12px;
      line-height: 1.45;
    }}
    .kv-k {{
      color: rgba(255,255,255,0.52);
    }}
    .kv-v {{
      color: rgba(255,255,255,0.92);
      word-break: break-word;
    }}

    .hero-text {{
      font-size: 26px;
      line-height: 1.7;
      font-weight: 650;
      margin-bottom: 18px;
      color: rgba(255,255,255,0.98);
      word-break: break-word;
      white-space: pre-wrap;
    }}

    .sub-text {{
      font-size: 17px;
      line-height: 1.8;
      color: rgba(255,255,255,0.90);
      margin: 14px 0 18px;
      word-break: break-word;
      white-space: pre-wrap;
    }}

    .score-bars {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 10px;
      margin: 18px 0 20px;
    }}

    .score-row {{
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 14px;
      color: rgba(255,255,255,0.75);
    }}

    .score-track {{
      position: relative;
      flex: 1;
      height: 10px;
      background: rgba(255,255,255,0.12);
      border-radius: 999px;
      overflow: hidden;
    }}

    .score-fill {{
      position: absolute;
      left: 0; top: 0; bottom: 0;
      width: 0%;
      border-radius: 999px;
    }}

    .score-fill.memory {{ background: linear-gradient(90deg, #6fd6ff, #9cffd6); }}
    .score-fill.beauty {{ background: linear-gradient(90deg, #ffd36f, #ff9f6f); }}

    .score-num {{
      width: 44px;
      text-align: right;
      font-variant-numeric: tabular-nums;
      color: rgba(255,255,255,0.9);
    }}

    #fieldReason {{
      font-size: 16px;
      line-height: 1.8;
      margin-top: 6px;
    }}

    @media (max-width: 560px) {{
      .kpi {{ grid-template-columns: 1fr; }}
      .meta-box {{ min-width: 0; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <a class="back" href="/review">← 返回 Review</a>
    <h1>墨水屏渲染效果预览</h1>
    <div class="subtitle">
      屏幕尺寸：480 x 800&nbsp;&nbsp;
      <span style="display:inline-flex; gap:6px; vertical-align:middle;">
        <span style="width:10px;height:10px;box-sizing:border-box;border-radius:50%;background:#000;border:1px solid rgba(255,255,255,0.70);"></span>
        <span style="width:10px;height:10px;box-sizing:border-box;border-radius:50%;background:#fff;border:1px solid rgba(255,255,255,0.45);"></span>
        <span style="width:10px;height:10px;box-sizing:border-box;border-radius:50%;background:#c80000;border:1px solid rgba(255,255,255,0.18);"></span>
        <span style="width:10px;height:10px;box-sizing:border-box;border-radius:50%;background:#e0b400;border:1px solid rgba(255,255,255,0.18);"></span>
      </span>
    </div>

    <div class="controls">
      <button type="button" id="rerollBtn">同一天换一张</button>
    </div>

    <div class="status" id="statusLine"></div>

    <div class="preview-wrap">
      <div class="canvas-box">
        <canvas id="previewCanvas" width="480" height="800"></canvas>
      </div>

      <div class="meta-box">
        <div class="hero-text" id="kpiSide"></div>

        <div class="chips" id="fieldType"></div>

        <div class="sub-text" id="fieldCaption"></div>

        <div class="score-bars">
          <div class="score-row">
            <div>回忆度</div>
            <div class="score-track">
              <div class="score-fill memory" id="barMemory"></div>
            </div>
            <div class="score-num" id="numMemory"></div>
          </div>
          <div class="score-row">
            <div>美观度</div>
            <div class="score-track">
              <div class="score-fill beauty" id="barBeauty"></div>
            </div>
            <div class="score-num" id="numBeauty"></div>
          </div>
        </div>

        <div class="sub-text" id="fieldReason"></div>

        <details class="fold">
          <summary>
            <span>更多信息</span>
            <span class="fold-hint">EXIF / 路径 / 调试</span>
          </summary>

          <div class="kv-grid">
            <div class="kv-k">日期</div><div class="kv-v" id="kpiDate"></div>
            <div class="kv-k">地点</div><div class="kv-v" id="kpiLocation"></div>
            <div class="kv-k">图片URL</div><div class="kv-v" id="fieldPath"></div>
            <div class="kv-k">原始路径</div><div class="kv-v" id="fieldOrigPath"></div>
            <div class="kv-k">分辨率</div><div class="kv-v" id="fieldRes"></div>
            <div class="kv-k">方向</div><div class="kv-v" id="fieldOrientation"></div>
            <div class="kv-k">已上屏</div><div class="kv-v" id="fieldUsedAt"></div>
            <div class="kv-k">EXIF摘要</div><div class="kv-v" id="fieldExifSummary"></div>
          </div>

          <details class="fold" style="margin-top:10px;">
            <summary>
              <span>EXIF JSON</span>
              <span class="fold-hint">调试</span>
            </summary>
            <div class="mono" id="fieldExifJson"></div>
          </details>
        </details>
      </div>
    </div>
  </div>

  <script>
    const PHOTOS = {data_json};
    const SELECTED_IMG = {selected_json};

    const byDate = new Map();
    for (const p of PHOTOS) {{
      if (!p.date) continue;
      if (!byDate.has(p.date)) byDate.set(p.date, []);
      byDate.get(p.date).push(p);
    }}
    for (const [d, arr] of byDate.entries()) {{
      arr.sort((a, b) => ((b.memory ?? -1) - (a.memory ?? -1)));
    }}

    const canvas = document.getElementById('previewCanvas');
    const ctx = canvas.getContext('2d');
    const statusLine = document.getElementById('statusLine');

    const kpiDate = document.getElementById('kpiDate');
    const kpiLocation = document.getElementById('kpiLocation');
    const kpiSide = document.getElementById('kpiSide');

    const fieldPath = document.getElementById('fieldPath');
    const fieldOrigPath = document.getElementById('fieldOrigPath');
    const fieldType = document.getElementById('fieldType');
    const fieldCaption = document.getElementById('fieldCaption');
    const fieldReason = document.getElementById('fieldReason');
    const fieldRes = document.getElementById('fieldRes');
    const fieldOrientation = document.getElementById('fieldOrientation');
    const fieldUsedAt = document.getElementById('fieldUsedAt');
    const fieldExifSummary = document.getElementById('fieldExifSummary');
    const fieldExifJson = document.getElementById('fieldExifJson');

    // 评分条
    const barMemory = document.getElementById('barMemory');
    const barBeauty = document.getElementById('barBeauty');
    const numMemory = document.getElementById('numMemory');
    const numBeauty = document.getElementById('numBeauty');

    let currentDate = null;
    let currentPhoto = null;

    function formatLocation(lat, lon, city) {{
      const c = (city || '').trim();
      if (c.length > 0) return c;
      if (lat == null || lon == null) return '';
      try {{
        return Number(lat).toFixed(5) + ', ' + Number(lon).toFixed(5);
      }} catch (e) {{
        return String(lat) + ', ' + String(lon);
      }}
    }}

    function formatDateDisplay(dateStr) {{
      if (!dateStr) return '';
      const parts = dateStr.split('-');
      if (parts.length < 3) return dateStr;
      const y = parts[0];
      const m = String(parseInt(parts[1], 10));
      const d = String(parseInt(parts[2], 10));
      return y + '.' + m + '.' + d;
    }}

    function escapeHtml(s) {{
      return String(s)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
    }}

    function hashToHue(str) {{
      // 简单稳定 hash -> 0..359
      let h = 0;
      const s = String(str || '');
      for (let i = 0; i < s.length; i++) {{
        h = (h * 31 + s.charCodeAt(i)) >>> 0;
      }}
      return h % 360;
    }}

    function renderTags(tags) {{
      if (!Array.isArray(tags) || tags.length === 0) return '';
      let htmlOut = '';
      for (const t of tags) {{
        if (!t) continue;
        const hue = hashToHue(t);
        const bg = 'hsla(' + hue + ', 90%, 55%, 0.14)';
        const bd = 'hsla(' + hue + ', 90%, 55%, 0.30)';
        const dot = 'hsl(' + hue + ', 90%, 62%)';
        htmlOut += '<span class="chip" style="background:' + bg + '; border-color:' + bd + ';">'
          + '<span class="chip-dot" style="background:' + dot + ';"></span>'
          + escapeHtml(t)
          + '</span>';
      }}
      return htmlOut;
    }}

    function safeText(v) {{
      if (v === null || v === undefined) return '';
      return String(v);
    }}

    function wrapText(ctx, text, x, y, maxWidth, lineHeight, maxLines) {{
      if (!text) return;
      const words = text.split(/\\s+/);
      let line = '';
      let lineCount = 0;
      for (let n = 0; n < words.length; n++) {{
        const testLine = line ? (line + ' ' + words[n]) : words[n];
        const metrics = ctx.measureText(testLine);
        if (metrics.width > maxWidth && n > 0) {{
          ctx.fillText(line, x, y);
          line = words[n];
          y += lineHeight;
          lineCount++;
          if (lineCount >= maxLines) break;
        }} else {{
          line = testLine;
        }}
      }}
      if (line && lineCount < maxLines) ctx.fillText(line, x, y);
    }}

    function applyFourColorDither() {{
      const w = canvas.width, h = canvas.height;
      let imgData;
      try {{
        imgData = ctx.getImageData(0, 0, w, h);
      }} catch (e) {{
        statusLine.textContent = '无法从画布读取像素（跨域或图片未走 /images）：' + e;
        return;
      }}
      const data = imgData.data;

      const palette = [
        {{ r: 0, g: 0, b: 0 }},
        {{ r: 255, g: 255, b: 255 }},
        {{ r: 200, g: 0, b: 0 }},
        {{ r: 220, g: 180, b: 0 }}
      ];

      const errR = new Float32Array(w);
      const errG = new Float32Array(w);
      const errB = new Float32Array(w);
      const nextErrR = new Float32Array(w);
      const nextErrG = new Float32Array(w);
      const nextErrB = new Float32Array(w);

      function nearestColor(r, g, b) {{
        let bestIndex = 0;
        let bestDist = Infinity;
        for (let i = 0; i < palette.length; i++) {{
          const pr = palette[i].r, pg = palette[i].g, pb = palette[i].b;
          const dr = r - pr, dg = g - pg, db = b - pb;
          const dist = dr*dr + dg*dg + db*db;
          if (dist < bestDist) {{ bestDist = dist; bestIndex = i; }}
        }}
        return palette[bestIndex];
      }}

      for (let y = 0; y < h; y++) {{
        for (let x = 0; x < w; x++) {{
          const idx = (y * w + x) * 4;

          let r = data[idx] + errR[x];
          let g = data[idx + 1] + errG[x];
          let b = data[idx + 2] + errB[x];

          r = r < 0 ? 0 : (r > 255 ? 255 : r);
          g = g < 0 ? 0 : (g > 255 ? 255 : g);
          b = b < 0 ? 0 : (b > 255 ? 255 : b);

          const nc = nearestColor(r, g, b);

          data[idx] = nc.r;
          data[idx + 1] = nc.g;
          data[idx + 2] = nc.b;

          const er = r - nc.r, eg = g - nc.g, eb = b - nc.b;

          if (x + 1 < w) {{
            errR[x + 1] += er * (7 / 16);
            errG[x + 1] += eg * (7 / 16);
            errB[x + 1] += eb * (7 / 16);
          }}
          if (y + 1 < h) {{
            if (x > 0) {{
              nextErrR[x - 1] += er * (3 / 16);
              nextErrG[x - 1] += eg * (3 / 16);
              nextErrB[x - 1] += eb * (3 / 16);
            }}
            nextErrR[x] += er * (5 / 16);
            nextErrG[x] += eg * (5 / 16);
            nextErrB[x] += eb * (5 / 16);
            if (x + 1 < w) {{
              nextErrR[x + 1] += er * (1 / 16);
              nextErrG[x + 1] += eg * (1 / 16);
              nextErrB[x + 1] += eb * (1 / 16);
            }}
          }}
        }}

        if (y + 1 < h) {{
          for (let i = 0; i < w; i++) {{
            errR[i] = nextErrR[i]; errG[i] = nextErrG[i]; errB[i] = nextErrB[i];
            nextErrR[i] = 0; nextErrG[i] = 0; nextErrB[i] = 0;
          }}
        }}
      }}

      ctx.putImageData(imgData, 0, 0);
    }}

    function updateMeta(photo) {{
      if (!photo) {{
        kpiDate.textContent = '';
        kpiLocation.textContent = '';
        kpiSide.textContent = '';

        fieldPath.textContent = '';
        fieldOrigPath.textContent = '';
        fieldType.innerHTML = '';
        fieldCaption.textContent = '';
        fieldReason.textContent = '';
        fieldRes.textContent = '';
        fieldOrientation.textContent = '';
        fieldUsedAt.textContent = '';
        fieldExifSummary.textContent = '';
        fieldExifJson.textContent = '';
        // 清空评分条
        barMemory.style.width = '0%';
        barBeauty.style.width = '0%';
        numMemory.textContent = '';
        numBeauty.textContent = '';
        return;
      }}

      // 填充 meta-box 新结构
      kpiSide.textContent = photo.side ? '「' + safeText(photo.side) + '」' : '';
      fieldType.innerHTML = renderTags(photo.type);
      fieldCaption.textContent = safeText(photo.caption);

      // 评分条
      const m = photo.memory != null ? Math.max(0, Math.min(100, photo.memory)) : 0;
      const b = photo.beauty != null ? Math.max(0, Math.min(100, photo.beauty)) : 0;
      barMemory.style.width = m + '%';
      barBeauty.style.width = b + '%';
      numMemory.textContent = m ? m.toFixed(1) : '';
      numBeauty.textContent = b ? b.toFixed(1) : '';

      fieldReason.textContent = photo.reason ? '评分理由：' + safeText(photo.reason) : '';

      // 更多信息区
      const loc = formatLocation(photo.lat, photo.lon, photo.city);
      kpiDate.textContent = safeText(photo.date);
      kpiLocation.textContent = safeText(loc);
      fieldPath.textContent = safeText(photo.path);
      fieldOrigPath.textContent = safeText(photo.orig_path || '');
      const res = (safeText(photo.width) || safeText(photo.height)) ? (safeText(photo.width) + ' x ' + safeText(photo.height)) : '';
      fieldRes.textContent = res;
      fieldOrientation.textContent = safeText(photo.orientation);
      fieldUsedAt.textContent = safeText(photo.used_at);
      fieldExifSummary.textContent = safeText(photo.exif_summary);
      fieldExifJson.textContent = safeText(photo.exif_json);
    }}

    function drawPreview(photo) {{
      if (!photo) {{
        statusLine.textContent = '未指定照片。请从 /review 点击某张照片进入模拟器。';
        return;
      }}

      statusLine.textContent = ''; // 正常情况不显示废话

      canvas.width = 480;
      canvas.height = 800;

      ctx.fillStyle = '#FFFFFF';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      const img = new Image();
      img.onload = function() {{
          canvas.width = 480;
          canvas.height = 800;
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          ctx.drawImage(img, 0, 0, 480, 800);
        }};
      img.onerror = function() {{
        statusLine.textContent = '图片加载失败：' + photo.path;
      }};
      img.src = '/sim_render?img=' + encodeURIComponent(photo.path);
    }}

    function pickPhotoFromDate(date) {{
      const arr = byDate.get(date) || [];
      if (!arr.length) return null;

      const THRESHOLD = {float(getattr(cfg, "MEMORY_THRESHOLD", 70.0) or 70.0)};
      const candidates = arr.filter(p => p.memory != null && p.memory > THRESHOLD);
      if (candidates.length > 0) {{
        const idx = Math.floor(Math.random() * candidates.length);
        return {{ photo: candidates[idx], dateUsed: date }};
      }}

      // 兜底：当天随便挑
      const idx = Math.floor(Math.random() * arr.length);
      return {{ photo: arr[idx], dateUsed: date, fallbackNoThreshold: true }};
    }}

    function getPreviousDateStr(dateStr) {{
      if (!dateStr) return null;
      const parts = dateStr.split('-');
      if (parts.length < 3) return null;
      const y = parseInt(parts[0], 10);
      const m = parseInt(parts[1], 10);
      const d = parseInt(parts[2], 10);
      if (!y || !m || !d) return null;
      const dt = new Date(y, m - 1, d);
      dt.setDate(dt.getDate() - 1);
      const yy = dt.getFullYear();
      const mm = String(dt.getMonth() + 1).padStart(2, '0');
      const dd = String(dt.getDate()).padStart(2, '0');
      return yy + '-' + mm + '-' + dd;
    }}

    function pickPhotoWithLookback(baseDate) {{
      if (!baseDate) return null;
      let date = baseDate;
      const MAX_LOOKBACK = 30;

      for (let i = 0; i < MAX_LOOKBACK; i++) {{
        const picked = pickPhotoFromDate(date);
        if (picked && picked.photo) return picked;
        const prev = getPreviousDateStr(date);
        if (!prev) break;
        date = prev;
      }}

      // 最终兜底：目标日期没找到 map，啥也不干
      return null;
    }}

    function findSelectedPhoto() {{
      console.log('[DEBUG] findSelectedPhoto() 被调用');
      console.log('[DEBUG] SELECTED_IMG =', SELECTED_IMG);
      console.log('[DEBUG] PHOTOS 数组长度 =', PHOTOS.length);
      console.log('[DEBUG] PHOTOS 数组内容:', PHOTOS);
      
      if (!SELECTED_IMG) {{
        console.log('[DEBUG] SELECTED_IMG 为空，返回 null');
        return null;
      }}
      
      for (const p of PHOTOS) {{
        if (p.path === SELECTED_IMG) {{
          console.log('[DEBUG] 直接匹配成功，找到照片:', p);
          return p;
        }}
      }}
      
      try {{
        const targetName = SELECTED_IMG.split('/').pop();
        console.log('[DEBUG] 目标文件名:', targetName);
        for (const p of PHOTOS) {{
          const pName = p.path.split('/').pop();
          if (pName === targetName) {{
            console.log('[DEBUG] 文件名匹配成功，找到照片:', p);
            return p;
          }}
        }}
      }} catch (e) {{
        console.log('[DEBUG] 文件名匹配出错:', e);
      }}
      
      if (PHOTOS.length === 1) {{
        console.log('[DEBUG] 只有一张照片，直接返回:', PHOTOS[0]);
        return PHOTOS[0];
      }}
      
      console.log('[DEBUG] 所有匹配都失败，返回 null');
      return null;
    }}

    function onRerollSameDay() {{
      if (!currentDate) {{
        statusLine.textContent = '请从 /review 点击某张照片进入模拟器。';
        return;
      }}

      const pick = pickPhotoWithLookback(currentDate);
      if (!pick || !pick.photo) {{
        statusLine.textContent = '该日期及向前 30 天内没有可用照片。';
        return;
      }}

      let tries = 0;
      let chosen = pick;
      while (tries < 6 && chosen && chosen.photo && currentPhoto && chosen.photo.path === currentPhoto.path) {{
        const again = pickPhotoWithLookback(currentDate);
        if (!again || !again.photo) break;
        chosen = again;
        tries++;
      }}

      currentPhoto = chosen.photo;
      updateMeta(currentPhoto);
      drawPreview(currentPhoto);
    }}

    document.getElementById('rerollBtn').addEventListener('click', onRerollSameDay);

    console.log('[DEBUG] 开始初始化照片选择...');
    const initPhoto = findSelectedPhoto();
    console.log('[DEBUG] findSelectedPhoto() 返回:', initPhoto);
    
    if (!initPhoto) {{
      console.log('[DEBUG] 没有找到照片，显示默认状态');
      updateMeta(null);
      drawPreview(null);
    }} else {{
      console.log('[DEBUG] 找到照片，初始化显示');
      currentDate = initPhoto.date;
      currentPhoto = initPhoto;
      updateMeta(currentPhoto);
      drawPreview(currentPhoto);
    }}
  </script>
</body>
</html>
"""
    return html_str


# --------------------------
# Routes
# --------------------------

@app.get("/")
def index():
    if ENABLE_REVIEW_WEBUI:
        return redirect("/review")
    return Response("InkTime server running. WebUI disabled.", mimetype="text/plain; charset=utf-8")


@app.get("/review")
def review():
    _require_webui_enabled()
    try:
        page = int(request.args.get("page", "1"))
    except Exception:
        page = 1

    md = (request.args.get('md', '') or '').strip()
    sort = (request.args.get('sort', '') or 'memory').strip() or 'memory'
    ptype = (request.args.get('type', '') or '').strip()
    fav_only = (request.args.get('fav', '') or '').strip() in ('1', 'true', 'yes', 'on')

    todo_only = (request.args.get('todo', '') or '').strip() in ('1', 'true', 'yes', 'on')

    rows, total_count = load_rows(page=page, page_size=REVIEW_PAGE_SIZE, md=md, sort=sort, ptype=ptype, fav_only=fav_only, todo_only=todo_only)
    has_filter = bool(md or ptype or fav_only or todo_only)
    if not rows and not has_filter:
        return Response(
            "数据库里没有可展示的数据。请先运行你的分析脚本生成评分与文案。",
            status=404,
            mimetype="text/plain; charset=utf-8",
        )

    html_str = build_html(
        rows,
        page=page,
        page_size=REVIEW_PAGE_SIZE,
        total_count=total_count,
        type_options=_load_all_type_list(),
        pending_count=count_pending_photos(),
    )
    return Response(html_str, mimetype="text/html; charset=utf-8")


# API endpoint for md list
@app.get('/api/md_list')
def api_md_list():
    _require_webui_enabled()
    md_list = _load_all_md_list()
    return Response(json.dumps(md_list, ensure_ascii=False), mimetype='application/json; charset=utf-8')


# API endpoint for type list（带数量，按数量降序）
@app.get('/api/type_list')
def api_type_list():
    _require_webui_enabled()
    type_list = _load_all_type_list()
    return Response(json.dumps(type_list, ensure_ascii=False), mimetype='application/json; charset=utf-8')


@app.post('/api/set_favorite')
def api_set_favorite():
    """标记/取消喜欢。支持单张（paths 长度 1）与批量。
    favorite 可以是 1/0，也可以传 toggle=True 做反转。
    """
    _require_webui_enabled()
    _ensure_favorite_column()
    try:
        data = request.get_json(silent=True) or {}
        paths = data.get('paths') or ([data['path']] if data.get('path') else [])
        paths = [str(p) for p in paths if p]
        if not paths:
            return json.dumps({'success': False, 'error': '没有指定照片路径'}), 400

        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()

        if data.get('toggle'):
            placeholders = ','.join(['?'] * len(paths))
            rows = c.execute(
                f"SELECT path, COALESCE(favorite, 0) FROM photo_scores WHERE path IN ({placeholders})",
                paths,
            ).fetchall()
            updates = [(0 if (row[1] or 0) else 1, row[0]) for row in rows]
        else:
            try:
                fav = 1 if int(data.get('favorite', 0) or 0) else 0
            except Exception:
                fav = 0
            updates = [(fav, p) for p in paths]

        if not updates:
            conn.close()
            return json.dumps({'success': False, 'error': '照片不在数据库里'}), 404

        cur = conn.cursor()
        changed = 0
        for fav_value, p in updates:
            cur.execute("UPDATE photo_scores SET favorite = ? WHERE path = ?", (fav_value, p))
            changed += cur.rowcount
        conn.commit()
        conn.close()

        if changed == 0:
            return json.dumps({'success': False, 'error': '照片不在数据库里'}), 404

        # 类型统计不依赖 favorite，喜欢数量只在页头实时显示，无需失效缓存
        return json.dumps({'success': True, 'count': changed}), 200
    except Exception as e:
        return json.dumps({'success': False, 'error': str(e)}), 500


@app.post('/api/clear_captions')
def api_clear_captions():
    _require_webui_enabled()
    try:
        data = request.get_json()
        paths = data.get('paths', [])
        if not paths:
            return json.dumps({'success': False, 'error': '没有指定照片路径'}), 400

        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        placeholders = ','.join(['?' for _ in paths])
        c.execute(f"UPDATE photo_scores SET side_caption = NULL WHERE path IN ({placeholders})", paths)
        count = c.rowcount
        conn.commit()
        conn.close()

        return json.dumps({'success': True, 'count': count}), 200
    except Exception as e:
        return json.dumps({'success': False, 'error': str(e)}), 500


@app.post('/api/update_side_caption')
def api_update_side_caption():
    _require_webui_enabled()
    try:
        data = request.get_json()
        path = data.get('path', '')
        side_caption = data.get('side_caption', '')
        if not path:
            return json.dumps({'success': False, 'error': '没有指定照片路径'}), 400

        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("UPDATE photo_scores SET side_caption = ? WHERE path = ?", (side_caption if side_caption else None, path))
        count = c.rowcount
        conn.commit()
        conn.close()

        return json.dumps({'success': True, 'count': count}), 200
    except Exception as e:
        return json.dumps({'success': False, 'error': str(e)}), 500


@app.post('/api/render_images')
def api_render_images():
    _require_webui_enabled()
    try:
        from render_daily_photo import load_sim_rows, extract_date_from_exif, render_image as ry_render_image
        import uuid

        data = request.get_json()
        paths = data.get('paths', [])
        if not paths:
            return json.dumps({'success': False, 'error': '没有指定照片路径'}), 400

        items = load_sim_rows()
        path_to_item = {it['path']: it for it in items}

        JPG_OUTPUT_DIR = Path(str(getattr(cfg, "JPG_OUTPUT_DIR", "output/daily") or "output/daily")).expanduser()
        if not JPG_OUTPUT_DIR.is_absolute():
            JPG_OUTPUT_DIR = (ROOT_DIR / JPG_OUTPUT_DIR).resolve()
        JPG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        success_count = 0
        for path in paths:
            item = path_to_item.get(path)
            if not item:
                continue
            try:
                img = ry_render_image(item)
                date_str = item.get('date', '')
                if date_str:
                    mmdd = date_str[5:10].replace('-', '')
                    filename = f"{mmdd}_{uuid.uuid4().hex[:8]}.jpg"
                else:
                    filename = f"{uuid.uuid4().hex}.jpg"
                img.save(JPG_OUTPUT_DIR / filename, "JPEG", quality=98, optimize=True)
                success_count += 1
            except Exception as e:
                print(f"渲染失败 {path}: {e}")
                continue

        return json.dumps({'success': True, 'count': success_count}), 200
    except Exception as e:
        return json.dumps({'success': False, 'error': str(e)}), 500


@app.get("/sim")
def sim():
    _require_webui_enabled()
    selected_img = request.args.get("img", "")
    
    print(f"[DEBUG] /sim 被调用，img 参数: {repr(selected_img)}")

    sim_rows = []
    final_selected_img = selected_img
    p = None

    if selected_img and isinstance(selected_img, str) and selected_img.startswith("/images/"):
        subpath = unquote(selected_img[len("/images/"):])
        print(f"[DEBUG] 解析的 subpath: {repr(subpath)}")
        for base_dir in IMAGE_DIRS:
            try:
                candidate_p = _safe_join(base_dir, subpath)
                print(f"[DEBUG] 检查路径: {candidate_p}")
                if candidate_p.exists() and candidate_p.is_file():
                    p = candidate_p
                    print(f"[DEBUG] 找到文件: {p}")
                    break
            except Exception as e:
                print(f"[DEBUG] 路径检查出错: {e}")
                continue

        if p is not None:
            # 先打印数据库里的所有照片路径，看看有什么
            if DB_PATH.exists():
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                all_rows = c.execute("SELECT path FROM photo_scores LIMIT 10").fetchall()
                conn.close()
                print(f"[DEBUG] 数据库里的前 10 条照片路径:")
                for r in all_rows:
                    print(f"[DEBUG]   - {r[0]}")
            
            meta = get_photo_meta_by_path(str(p))
            print(f"[DEBUG] 获取到的 meta: {meta}")
            base_date = meta.get("date") if meta else ""
            
            final_selected_img = _make_image_url(str(p))
            print(f"[DEBUG] 重新生成的 final_selected_img: {repr(final_selected_img)}")

            if base_date:
                try:
                    from datetime import datetime, timedelta
                    dt0 = datetime.strptime(base_date, "%Y-%m-%d")
                    dates = [(dt0 - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(0, 31)]
                except Exception:
                    dates = [base_date]

                sim_rows = load_sim_rows_for_dates(dates)
                print(f"[DEBUG] 加载到的 sim_rows 数量: {len(sim_rows)}")
            
            if not sim_rows:
                print(f"[DEBUG] sim_rows 为空，尝试通过文件名匹配查询这张照片")
                filename = p.name
                print(f"[DEBUG] 查询文件名: {repr(filename)}")
                if DB_PATH.exists():
                    conn = sqlite3.connect(DB_PATH)
                    c = conn.cursor()
                    # 打印数据库里的路径样本
                    all_paths = c.execute("SELECT path FROM photo_scores LIMIT 20").fetchall()
                    print(f"[DEBUG] 数据库里的路径样本:")
                    for ap in all_paths:
                        print(f"[DEBUG]   DB: {repr(ap[0])}")
                    print(f"[DEBUG] 我们要匹配的文件名: {repr(filename)}")
                    
                    # 使用文件名匹配，查找以该文件名结尾的路径
                    row = c.execute(
                        """
                        SELECT path,
                               caption,
                               type,
                               memory_score,
                               beauty_score,
                               reason,
                               side_caption,
                               exif_json,
                               width,
                               height,
                               orientation,
                               used_at,
                               exif_gps_lat,
                               exif_gps_lon,
                               exif_city
                        FROM photo_scores
                        WHERE path LIKE ?
                        LIMIT 1
                        """,
                        (f"%{filename}",),
                    ).fetchone()
                    conn.close()
                    if row:
                        print(f"[DEBUG] 通过文件名匹配查询到照片，添加到 sim_rows")
                        print(f"[DEBUG] 查询到的照片数据: {row}")
                        sim_rows = [row]
                    else:
                        print(f"[DEBUG] 通过文件名匹配也没有找到照片")

    print(f"[DEBUG] 最终传递给 build_simulator_html 的 selected_img: {repr(final_selected_img)}")
    print(f"[DEBUG] 最终传递给 build_simulator_html 的 sim_rows 数量: {len(sim_rows)}")
    
    html_str = build_simulator_html(sim_rows, selected_img=final_selected_img)
    return Response(html_str, mimetype="text/html; charset=utf-8")


@app.get("/images/<path:subpath>")
def images(subpath: str):
    _require_webui_enabled()
    for base_dir in IMAGE_DIRS:
        try:
            p = _safe_join(base_dir, subpath)
            if p.exists() and p.is_file():
                if p.suffix.lower() in _HEIF_EXTS:
                    try:
                        return send_file(_heic_preview_file(p), mimetype="image/jpeg", as_attachment=False)
                    except Exception as e:
                        print(f"[WARN] HEIC 预览转换失败 {p.name}: {e}")
                        abort(404)
                return _send_static_file(p)
        except Exception:
            continue
    abort(404)

@app.get("/sim_render")
def sim_render():
    _require_webui_enabled()

    img_uri = request.args.get("img", "")
    if not img_uri or not img_uri.startswith("/images/"):
        abort(400)

    subpath = unquote(img_uri[len("/images/"):])
    p = None
    for base_dir in IMAGE_DIRS:
        try:
            candidate_p = _safe_join(base_dir, subpath)
            if candidate_p.exists() and candidate_p.is_file():
                p = candidate_p
                break
        except Exception:
            continue

    if p is None:
        abort(404)

    meta = get_photo_meta_by_path(str(p))
    if meta is None:
        # 兜底：DB 没命中就渲染纯图（不建议长期这样）
        meta = {
            "path": str(p),
            "date": "",
            "side": "",
            "memory": None,
            "lat": None,
            "lon": None,
            "city": "",
        }

    try:
        # 直接返回原始图片，不进行墨水瓶效果渲染
        return send_file(str(p), mimetype=mimetypes.guess_type(str(p))[0] or "image/jpeg", as_attachment=False)
    except Exception:
        abort(500)

@app.get("/static/inktime/<key>/photo_<int:idx>.bin")
def esp_photo(key: str, idx: int):
    if key != DOWNLOAD_KEY:
        abort(404)
    if idx < 0 or idx >= DAILY_PHOTO_QUANTITY:
        abort(404)
    p = BIN_OUTPUT_DIR / f"photo_{idx}.bin"
    return _send_static_file(p)


@app.get("/static/inktime/<key>/latest.bin")
def esp_latest(key: str):
    if key != DOWNLOAD_KEY:
        abort(404)
    p = BIN_OUTPUT_DIR / "latest.bin"
    return _send_static_file(p)


@app.get("/static/inktime/<key>/preview.png")
def esp_preview(key: str):
    if key != DOWNLOAD_KEY:
        abort(404)
    p = BIN_OUTPUT_DIR / "preview.png"
    return _send_static_file(p)


@app.get("/files/")
@app.get("/files/<path:subpath>")
def browse(subpath: str = ""):
    _require_webui_enabled()
    try:
        p = _safe_join(BIN_OUTPUT_DIR, subpath)
    except Exception:
        abort(400)

    if p.is_file():
        return _send_static_file(p)

    if not p.exists() or not p.is_dir():
        abort(404)

    items = []
    for child in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
        name = child.name + ("/" if child.is_dir() else "")
        rel = child.relative_to(BIN_OUTPUT_DIR)
        href = "/files/" + str(rel).replace("\\", "/")
        items.append(f'<li><a href="{html.escape(href)}">{html.escape(name)}</a></li>')

    up = ""
    if p != BIN_OUTPUT_DIR:
        parent_rel = p.parent.relative_to(BIN_OUTPUT_DIR)
        up_href = "/files/" + str(parent_rel).replace("\\", "/")
        up = f'<a href="{html.escape(up_href)}">⬅ 返回上级</a><br><br>'

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>InkTime Files</title>
<style>
body {{ font-family: -apple-system,BlinkMacSystemFont,system-ui,sans-serif; padding: 24px; }}
ul {{ line-height: 1.8; }}
code {{ background:#f2f2f2; padding:2px 6px; border-radius:4px; }}
</style>
</head>
<body>
<h3>输出目录浏览</h3>
<p>当前：<code>{html.escape(str(p.relative_to(BIN_OUTPUT_DIR) if p != BIN_OUTPUT_DIR else "."))}</code></p>
{up}
<ul>
{''.join(items)}
</ul>
</body>
</html>
"""


if __name__ == "__main__":
    mimetypes.add_type("application/octet-stream", ".bin")
    print(f"[InkTime] DB: {DB_PATH}")
    print(f"[InkTime] IMAGE_DIRS: {IMAGE_DIRS}")
    print(f"[InkTime] OUT: {BIN_OUTPUT_DIR}")
    print(f"[InkTime] key: {DOWNLOAD_KEY}")
    print(f"[InkTime] listen: {FLASK_HOST}:{FLASK_PORT}")
    print(f"[InkTime] open: http://127.0.0.1:{FLASK_PORT}/  (本机)")
    # 启动时先把磁盘照片同步为数据库占位记录：
    # 即使还没分析，也能在 /review 预览、标记喜欢。
    if ENABLE_REVIEW_WEBUI:
        refresh_photo_list()
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=False)