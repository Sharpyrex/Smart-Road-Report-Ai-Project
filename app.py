import csv
import io
import json
import os
import secrets
import sqlite3
from datetime import datetime
from functools import wraps
from pathlib import Path

import cv2
import numpy as np
from flask import (Flask, Response, abort, flash, g, redirect, render_template,
                   request, url_for)
from PIL import Image, ImageOps

from detector import get_detector
from geo import haversine_m, read_exif_gps
from scoring import CLASS_INFO, NO_DAMAGE, priority_score, score_detections, level_for

BASE = Path(__file__).parent
DB_PATH = Path(os.environ.get("DB_PATH", BASE / "data" / "reports.db"))
UPLOADS = BASE / "static" / "uploads"
ANNOTATED = BASE / "static" / "annotated"
MODEL_PATH = os.environ.get("MODEL_PATH", str(BASE / "models" / "best.pt"))
MERGE_RADIUS_M = float(os.environ.get("MERGE_RADIUS_M", 30))
CONF = float(os.environ.get("CONF", 0.25))
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin")
STATUSES = ["Baru", "Diverifikasi", "Dijadwalkan", "Dikerjakan", "Selesai"]
ALLOWED = {".jpg", ".jpeg", ".png", ".webp"}
BOX_COLORS = {"D00": (255, 160, 0), "D10": (0, 200, 255), "D20": (60, 60, 255), "D40": (200, 0, 200)}  # BGR

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024
app.secret_key = os.environ.get("SECRET_KEY", secrets.token_hex(16))

SCHEMA = """
CREATE TABLE IF NOT EXISTS issues (
  id INTEGER PRIMARY KEY AUTOINCREMENT, lat REAL, lon REAL, level TEXT, max_score REAL,
  n_reports INTEGER, status TEXT, created TEXT, updated TEXT);
CREATE TABLE IF NOT EXISTS reports (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ticket TEXT UNIQUE, issue_id INTEGER, lat REAL, lon REAL,
  gps_source TEXT, photo TEXT, annotated TEXT, detections TEXT, score REAL, level TEXT,
  note TEXT, created TEXT);
"""


def db():
    if "db" not in g:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.executescript(SCHEMA)
    return g.db


@app.teardown_appcontext
def close_db(_):
    conn = g.pop("db", None)
    if conn:
        conn.close()


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def require_admin(f):
    @wraps(f)
    def wrapper(*a, **kw):
        auth = request.authorization
        if not auth or not secrets.compare_digest(auth.password or "", ADMIN_PASSWORD):
            return Response("Login petugas diperlukan", 401,
                            {"WWW-Authenticate": 'Basic realm="Petugas PU"'})
        return f(*a, **kw)
    return wrapper


def new_ticket():
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    return "JL-" + "".join(secrets.choice(alphabet) for _ in range(6))


def load_image_bgr(path, max_side=1920):
    """Load with EXIF orientation applied; the same array is used for detection and drawing."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def draw_boxes(bgr, dets):
    out = bgr.copy()
    t = max(2, out.shape[1] // 400)
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        color = BOX_COLORS.get(d["cls"], (0, 255, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, t)
        label = f'{d["cls"]} {d["conf"]:.2f}'
        scale = max(0.5, out.shape[1] / 1600)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(out, label, (x1 + 3, max(th, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def find_open_issue(lat, lon):
    """Nearest not-yet-finished issue within MERGE_RADIUS_M, else None."""
    deg = MERGE_RADIUS_M / 111000 * 1.5 + 1e-6
    rows = db().execute(
        "SELECT * FROM issues WHERE status != 'Selesai' AND lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?",
        (lat - deg, lat + deg, lon - deg * 1.5, lon + deg * 1.5)).fetchall()
    best, best_d = None, MERGE_RADIUS_M
    for r in rows:
        d = haversine_m(lat, lon, r["lat"], r["lon"])
        if d <= best_d:
            best, best_d = r, d
    return best


def attach_to_issue(lat, lon, score, level):
    issue = find_open_issue(lat, lon)
    ts = now()
    if issue is None:
        cur = db().execute(
            "INSERT INTO issues (lat, lon, level, max_score, n_reports, status, created, updated) "
            "VALUES (?,?,?,?,?,?,?,?)", (lat, lon, level, score, 1, "Baru", ts, ts))
        return cur.lastrowid, True
    n = issue["n_reports"]
    new_max = max(issue["max_score"], score)
    db().execute(
        "UPDATE issues SET lat=?, lon=?, max_score=?, level=?, n_reports=?, updated=? WHERE id=?",
        ((issue["lat"] * n + lat) / (n + 1), (issue["lon"] * n + lon) / (n + 1),
         new_max, level_for(new_max), n + 1, ts, issue["id"]))
    return issue["id"], False


def issue_dict(r):
    d = dict(r)
    d["priority"] = priority_score(r["max_score"], r["n_reports"])
    return d


@app.template_filter("classname")
def classname(code):
    return CLASS_INFO.get(code, {}).get("name", code)


# ---------------------------------------------------------------- warga
@app.get("/")
def index():
    return render_template("index.html")


@app.post("/lapor")
def submit():
    f = request.files.get("photo")
    if not f or not f.filename:
        flash("Pilih foto jalan terlebih dahulu.")
        return redirect(url_for("index"))
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED:
        flash("Format foto harus JPG, PNG, atau WEBP.")
        return redirect(url_for("index"))

    UPLOADS.mkdir(parents=True, exist_ok=True)
    ANNOTATED.mkdir(parents=True, exist_ok=True)
    stem = secrets.token_hex(8)
    photo_path = UPLOADS / f"{stem}{ext}"
    f.save(photo_path)

    try:
        bgr = load_image_bgr(photo_path)
    except Exception:
        photo_path.unlink(missing_ok=True)
        flash("Foto tidak bisa dibaca. Coba foto lain.")
        return redirect(url_for("index"))

    # Location: EXIF GPS from the photo wins (harder to fake); else the point chosen on the map.
    gps, source = read_exif_gps(photo_path), "exif"
    if gps is None:
        try:
            gps, source = (float(request.form["lat"]), float(request.form["lon"])), "manual"
            if not (-90 <= gps[0] <= 90 and -180 <= gps[1] <= 180):
                raise ValueError
        except (KeyError, ValueError):
            photo_path.unlink(missing_ok=True)
            flash("Foto tidak memiliki data lokasi. Klik titik lokasi di peta, lalu kirim lagi.")
            return redirect(url_for("index"))

    try:
        dets = get_detector(MODEL_PATH).predict(bgr, CONF)
    except FileNotFoundError as e:
        photo_path.unlink(missing_ok=True)
        flash(str(e))
        return redirect(url_for("index"))

    score, level, _ = score_detections(dets)
    cv2.imwrite(str(ANNOTATED / f"{stem}.jpg"), draw_boxes(bgr, dets), [cv2.IMWRITE_JPEG_QUALITY, 85])

    issue_id, _created = attach_to_issue(gps[0], gps[1], score, level)
    ticket = new_ticket()
    db().execute(
        "INSERT INTO reports (ticket, issue_id, lat, lon, gps_source, photo, annotated, detections, "
        "score, level, note, created) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (ticket, issue_id, gps[0], gps[1], source, f"uploads/{photo_path.name}", f"annotated/{stem}.jpg",
         json.dumps(dets), score, level, request.form.get("note", "")[:500], now()))
    db().commit()
    return redirect(url_for("report_view", ticket=ticket))


@app.get("/laporan/<ticket>")
def report_view(ticket):
    r = db().execute("SELECT * FROM reports WHERE ticket=?", (ticket.upper(),)).fetchone()
    if not r:
        abort(404)
    issue = issue_dict(db().execute("SELECT * FROM issues WHERE id=?", (r["issue_id"],)).fetchone())
    dets = json.loads(r["detections"])
    counts = {}
    for d in dets:
        counts[d["cls"]] = counts.get(d["cls"], 0) + 1
    return render_template("report.html", r=r, issue=issue, dets=dets, counts=counts,
                           statuses=STATUSES, radius=int(MERGE_RADIUS_M))


@app.get("/lacak")
def track():
    t = request.args.get("ticket", "").strip().upper()
    if t:
        return redirect(url_for("report_view", ticket=t))
    return render_template("track.html")



# ---------------------------------------------------------------- data semua laporan & ringkasan
def reports_filtered(args):
    """Semua laporan warga (digabung dengan status titiknya), dengan filter dari query string."""
    sql = ("SELECT r.*, i.status AS issue_status FROM reports r "
           "LEFT JOIN issues i ON i.id = r.issue_id WHERE 1=1")
    par = []
    if args.get("q"):
        sql += " AND r.ticket LIKE ?"; par.append("%" + args["q"].strip().upper() + "%")
    if args.get("level"):
        sql += " AND r.level = ?"; par.append(args["level"])
    if args.get("status"):
        sql += " AND i.status = ?"; par.append(args["status"])
    if args.get("source"):
        sql += " AND r.gps_source = ?"; par.append(args["source"])
    if args.get("dari"):
        sql += " AND r.created >= ?"; par.append(args["dari"] + " 00:00:00")
    if args.get("sampai"):
        sql += " AND r.created <= ?"; par.append(args["sampai"] + " 23:59:59")
    sql += " ORDER BY r.id DESC"
    out = []
    for r in db().execute(sql, par).fetchall():
        d = dict(r)
        counts = {}
        for det in json.loads(r["detections"] or "[]"):
            counts[det["cls"]] = counts.get(det["cls"], 0) + 1
        d["counts"] = counts
        d["kelas_txt"] = ", ".join(f"{k}\u00d7{v}" for k, v in sorted(counts.items())) or "-"
        out.append(d)
    if args.get("kelas"):
        out = [d for d in out if args["kelas"] in d["counts"]]
    return out


def summary_data():
    """Angka untuk grafik dan halaman cetak."""
    rows = db().execute("SELECT * FROM issues").fetchall()
    issues = sorted((issue_dict(r) for r in rows), key=lambda d: (d["status"] == "Selesai", -d["priority"]))
    reps = reports_filtered({})
    by_class = {c: 0 for c in CLASS_INFO}
    by_day = {}
    for r in reps:
        for c, n in r["counts"].items():
            by_class[c] = by_class.get(c, 0) + n
        day = (r["created"] or "")[:10]
        by_day[day] = by_day.get(day, 0) + 1
    by_level = {k: 0 for k in ("Ringan", "Sedang", "Berat", NO_DAMAGE)}
    for i in issues:
        by_level[i["level"]] = by_level.get(i["level"], 0) + 1
    by_status = {s: 0 for s in STATUSES}
    for i in issues:
        by_status[i["status"]] = by_status.get(i["status"], 0) + 1
    days = sorted(by_day)[-14:]
    return {
        "issues": issues, "n_reports": len(reps),
        "by_class": [(c, CLASS_INFO[c]["name"], n) for c, n in by_class.items()],
        "by_level": [(k, k, v) for k, v in by_level.items()], "by_status": [(k, k, v) for k, v in by_status.items()],
        "by_day": [(d, d[5:], by_day[d]) for d in days],
        "src": {"exif": sum(1 for r in reps if r["gps_source"] == "exif"),
                "manual": sum(1 for r in reps if r["gps_source"] == "manual")},
    }


# ---------------------------------------------------------------- petugas
@app.get("/admin")
@require_admin
def dashboard():
    rows = db().execute("SELECT * FROM issues").fetchall()
    issues = sorted((issue_dict(r) for r in rows), key=lambda d: (d["status"] == "Selesai", -d["priority"]))
    stats = {"total": len(issues),
             "open": sum(1 for i in issues if i["status"] != "Selesai"),
             "berat": sum(1 for i in issues if i["status"] != "Selesai" and i["level"] == "Berat"),
             "reports": sum(i["n_reports"] for i in issues)}
    return render_template("dashboard.html", issues=issues, stats=stats, statuses=STATUSES, sm=summary_data())


@app.get("/admin/laporan")
@require_admin
def all_reports():
    rows = reports_filtered(request.args)
    return render_template("reports_all.html", rows=rows, f=request.args, statuses=STATUSES,
                           classes=CLASS_INFO, levels=["Ringan", "Sedang", "Berat", NO_DAMAGE],
                           query=request.query_string.decode())


@app.get("/admin/laporan.csv")
@require_admin
def export_reports_csv():
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["tiket", "waktu", "lat", "lon", "sumber_gps", "jenis_kerusakan", "jumlah_kotak",
                "tingkat", "skor", "id_titik", "status_titik", "catatan"])
    for r in reports_filtered(request.args):
        w.writerow([r["ticket"], r["created"], f'{r["lat"]:.6f}', f'{r["lon"]:.6f}', r["gps_source"],
                    r["kelas_txt"], sum(r["counts"].values()), r["level"], r["score"],
                    r["issue_id"], r["issue_status"], (r["note"] or "").replace("\n", " ")])
    return Response("\ufeff" + buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=semua_laporan.csv"})


@app.get("/admin/cetak")
@require_admin
def print_report():
    sm = summary_data()
    top = [i for i in sm["issues"] if i["status"] != "Selesai"][:20]
    return render_template("print.html", sm=sm, top=top, now=now(), radius=int(MERGE_RADIUS_M))


@app.get("/admin/issue/<int:issue_id>")
@require_admin
def issue_view(issue_id):
    row = db().execute("SELECT * FROM issues WHERE id=?", (issue_id,)).fetchone()
    if not row:
        abort(404)
    reps = db().execute("SELECT * FROM reports WHERE issue_id=? ORDER BY id DESC", (issue_id,)).fetchall()
    return render_template("issue.html", issue=issue_dict(row), reports=reps, statuses=STATUSES)


@app.post("/admin/issue/<int:issue_id>/status")
@require_admin
def set_status(issue_id):
    status = request.form.get("status")
    if status not in STATUSES:
        abort(400)
    db().execute("UPDATE issues SET status=?, updated=? WHERE id=?", (status, now(), issue_id))
    db().commit()
    return redirect(request.form.get("next") or url_for("dashboard"))


@app.get("/admin/export.csv")
@require_admin
def export_csv():
    rows = db().execute("SELECT * FROM issues").fetchall()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "lat", "lon", "tingkat", "skor_keparahan", "jumlah_laporan", "prioritas", "status", "diperbarui"])
    for r in sorted((issue_dict(r) for r in rows), key=lambda d: -d["priority"]):
        w.writerow([r["id"], f'{r["lat"]:.6f}', f'{r["lon"]:.6f}', r["level"], r["max_score"],
                    r["n_reports"], r["priority"], r["status"], r["updated"]])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=prioritas_perbaikan.csv"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
