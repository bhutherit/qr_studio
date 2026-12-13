"""
QR Studio - styled QR code generator with scan tracking.

How tracking works:
  The QR code does NOT contain your final URL. It contains  <BASE_URL>/r/<id>.
  When someone scans it, your server logs the scan (time, device, browser, OS,
  IP, referrer) and instantly redirects to the target URL. You can change the
  target later without reprinting the QR code ("dynamic QR").

Run:
  pip install -r requirements.txt
  BASE_URL=https://your-public-domain.com python app.py
  (BASE_URL must be publicly reachable for real-world scans. For local tests
   use a tunnel such as ngrok / cloudflared and set BASE_URL to its URL.)
"""
import hashlib
import io
import json
import os
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone

from flask import (Flask, Response, abort, g, redirect, render_template_string,
                   request, send_file)
from PIL import Image, ImageDraw

import qrcode
from qrcode.constants import (ERROR_CORRECT_H, ERROR_CORRECT_L,
                              ERROR_CORRECT_M, ERROR_CORRECT_Q)
from qrcode.image.styledpil import StyledPilImage
from qrcode.image.styles.colormasks import (HorizontalGradiantColorMask,
                                            RadialGradiantColorMask,
                                            SolidFillColorMask,
                                            SquareGradiantColorMask,
                                            VerticalGradiantColorMask)
from qrcode.image.styles.moduledrawers.pil import (CircleModuleDrawer,
                                                   GappedSquareModuleDrawer,
                                                   HorizontalBarsDrawer,
                                                   RoundedModuleDrawer,
                                                   SquareModuleDrawer,
                                                   VerticalBarsDrawer)

try:  # optional: used to verify that the generated QR really decodes
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover
    cv2 = None

APP_DIR = os.path.dirname(os.path.abspath(__file__))
# DATA_DIR should point at a persistent disk in production (e.g. /var/data)
DATA_DIR = os.environ.get("DATA_DIR", APP_DIR)
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.environ.get("QR_DB", os.path.join(DATA_DIR, "qr_studio.db"))
LOGO_DIR = os.path.join(DATA_DIR, "logos")
os.makedirs(LOGO_DIR, exist_ok=True)
# BASE_URL = your public domain. Falls back to Render's auto URL.
BASE_URL = (os.environ.get("BASE_URL") or os.environ.get("RENDER_EXTERNAL_URL", "")).rstrip("/")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB logo limit

# --------------------------------------------------------------------------
# Design options
# --------------------------------------------------------------------------
SHAPES = {
    "square": SquareModuleDrawer,
    "rounded": RoundedModuleDrawer,
    "circle": CircleModuleDrawer,
    "gapped": GappedSquareModuleDrawer,
    "vbars": VerticalBarsDrawer,
    "hbars": HorizontalBarsDrawer,
}
MASKS = ["solid", "horizontal", "vertical", "radial", "square"]
EC = {"L": ERROR_CORRECT_L, "M": ERROR_CORRECT_M,
      "Q": ERROR_CORRECT_Q, "H": ERROR_CORRECT_H}

DEFAULT_STYLE = dict(shape="rounded", mask="solid", fg="#111827", fg2="#6366f1",
                     bg="#ffffff", ec="Q", box=12, border=4,
                     logo_pct=22, logo_bg=1, logo_round=1)

RESERVED = {"qr", "r", "stats", "create", "update", "delete", "export", "preview"}
HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def luminance(rgb):
    def ch(c):
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g_, b = (ch(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g_ + 0.0722 * b


def contrast(a, b):
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def parse_style(form):
    """Validate/clamp every user supplied design value."""
    s = dict(DEFAULT_STYLE)

    def color(key):
        v = (form.get(key) or s[key]).strip()
        return v if HEX.match(v) else s[key]

    def num(key, lo, hi):
        try:
            return max(lo, min(hi, int(form.get(key, s[key]))))
        except (TypeError, ValueError):
            return s[key]

    shape = form.get("shape", s["shape"])
    mask = form.get("mask", s["mask"])
    ec = form.get("ec", s["ec"])
    s.update(
        shape=shape if shape in SHAPES else s["shape"],
        mask=mask if mask in MASKS else s["mask"],
        ec=ec if ec in EC else s["ec"],
        fg=color("fg"), fg2=color("fg2"), bg=color("bg"),
        box=num("box", 6, 30), border=num("border", 1, 10),
        logo_pct=num("logo_pct", 10, 30),
        logo_bg=1 if form.get("logo_bg") else 0,
        logo_round=1 if form.get("logo_round") else 0,
    )
    return s


# --------------------------------------------------------------------------
# QR rendering
# --------------------------------------------------------------------------
def build_mask(st):
    bg, fg, fg2 = hex_rgb(st["bg"]), hex_rgb(st["fg"]), hex_rgb(st["fg2"])
    m = st["mask"]
    if m == "horizontal":
        return HorizontalGradiantColorMask(bg, fg, fg2)
    if m == "vertical":
        return VerticalGradiantColorMask(bg, fg, fg2)
    if m == "radial":
        return RadialGradiantColorMask(bg, fg, fg2)
    if m == "square":
        return SquareGradiantColorMask(bg, fg, fg2)
    return SolidFillColorMask(bg, fg)


def render_qr(data, st, logo=None):
    """Return (PIL image, warnings list, scannable True/False/None)."""
    warnings = []
    ec = st["ec"]
    if logo is not None and ec in ("L", "M", "Q"):
        ec = "H"  # a logo hides modules -> need max error correction
        warnings.append("Error correction raised to H because a logo is used.")

    qr = qrcode.QRCode(error_correction=EC[ec], box_size=st["box"],
                       border=st["border"])
    qr.add_data(data)
    qr.make(fit=True)

    img = qr.make_image(image_factory=StyledPilImage,
                        module_drawer=SHAPES[st["shape"]](),
                        color_mask=build_mask(st)).get_image().convert("RGBA")

    if logo is not None:
        side = img.width
        target = int(side * st["logo_pct"] / 100)
        lg = logo.copy().convert("RGBA")
        lg.thumbnail((target, target), Image.LANCZOS)
        pad = max(4, int(target * 0.12)) if st["logo_bg"] else 0
        bw, bh = lg.width + pad * 2, lg.height + pad * 2
        x, y = (side - bw) // 2, (side - bh) // 2
        if st["logo_bg"]:
            plate = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
            d = ImageDraw.Draw(plate)
            radius = bh // 4 if st["logo_round"] else 0
            d.rounded_rectangle((0, 0, bw - 1, bh - 1), radius=radius,
                                fill=hex_rgb(st["bg"]) + (255,))
            img.alpha_composite(plate, (x, y))
        img.alpha_composite(lg, (x + pad, y + pad))
        area = (bw * bh) / (side * side)
        if area > 0.12:
            warnings.append("Logo is large - scanning may become unreliable.")

    # ---- accuracy checks ----
    fg, bg = hex_rgb(st["fg"]), hex_rgb(st["bg"])
    ratio = contrast(fg, bg)
    if luminance(fg) > luminance(bg):
        warnings.append("Inverted colors (light on dark): many scanners fail.")
    if ratio < 4:
        warnings.append(f"Low contrast ({ratio:.1f}:1). Aim for 4:1 or more.")
    if st["mask"] != "solid" and contrast(hex_rgb(st["fg2"]), bg) < 3:
        warnings.append("Gradient end color has low contrast with background.")
    if st["border"] < 4:
        warnings.append("Quiet zone under 4 modules can hurt scanning.")

    scannable = None
    if cv2 is not None:
        rgb = np.array(img.convert("RGB"))
        decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(rgb)
        scannable = decoded == data
        if not scannable:
            warnings.append("Self-test FAILED: decoder could not read this "
                            "design. Increase contrast, reduce logo size or "
                            "use a simpler shape.")
    return img, warnings, scannable


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    buf.seek(0)
    return buf


def load_logo(file_storage):
    if not file_storage or not file_storage.filename:
        return None
    try:
        im = Image.open(file_storage.stream)
        im.load()
        im = im.convert("RGBA")
        im.thumbnail((512, 512))
        return im
    except Exception:
        return None


def saved_logo(qr_id):
    p = os.path.join(LOGO_DIR, f"{qr_id}.png")
    return Image.open(p).convert("RGBA") if os.path.exists(p) else None


# --------------------------------------------------------------------------
# Database
# --------------------------------------------------------------------------
def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_):
    d = g.pop("db", None)
    if d:
        d.close()


def init_db():
    con = sqlite3.connect(DB_PATH)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS qrcodes(
        id TEXT PRIMARY KEY, name TEXT, target TEXT, style TEXT,
        created TEXT, active INTEGER DEFAULT 1);
    CREATE TABLE IF NOT EXISTS scans(
        id INTEGER PRIMARY KEY AUTOINCREMENT, qr_id TEXT, ts TEXT,
        ip TEXT, visitor TEXT, device TEXT, os TEXT, browser TEXT,
        referrer TEXT, ua TEXT);
    CREATE INDEX IF NOT EXISTS idx_scans_qr ON scans(qr_id, ts);
    """)
    con.commit()
    con.close()


def base_url():
    return BASE_URL or request.host_url.rstrip("/")


def now():
    return datetime.now(timezone.utc)


def parse_ua(ua):
    u = ua or ""
    if re.search(r"iPad|Tablet", u):
        device = "Tablet"
    elif re.search(r"Mobi|iPhone|Android", u):
        device = "Mobile"
    else:
        device = "Desktop"
    os_ = "Other"
    for pat, name in [(r"iPhone|iPad|iOS", "iOS"), (r"Android", "Android"),
                      (r"Windows", "Windows"), (r"Mac OS X|Macintosh", "macOS"),
                      (r"Linux", "Linux")]:
        if re.search(pat, u):
            os_ = name
            break
    br = "Other"
    for pat, name in [(r"Edg/", "Edge"), (r"OPR/|Opera", "Opera"),
                      (r"SamsungBrowser", "Samsung"), (r"Chrome/", "Chrome"),
                      (r"Firefox/", "Firefox"), (r"Safari/", "Safari")]:
        if re.search(pat, u):
            br = name
            break
    return device, os_, br


def client_ip():
    xff = request.headers.get("X-Forwarded-For", "")
    return xff.split(",")[0].strip() if xff else (request.remote_addr or "")


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def index():
    rows = db().execute("""
        SELECT q.*, (SELECT COUNT(*) FROM scans s WHERE s.qr_id=q.id) AS scans
        FROM qrcodes q ORDER BY created DESC""").fetchall()
    return render_template_string(INDEX_HTML, rows=rows, st=DEFAULT_STYLE,
                                  shapes=list(SHAPES), masks=MASKS,
                                  base=base_url())


def clean_url(u):
    u = (u or "").strip()
    if not u:
        return None
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", u):
        u = "https://" + u
    if not re.match(r"^https?://", u, re.I):
        return None  # block javascript:, data: etc. (open-redirect/XSS safety)
    return u


@app.route("/preview", methods=["POST"])
def preview():
    """Live preview. Encodes a sample tracking URL of the same length."""
    st = parse_style(request.form)
    logo = load_logo(request.files.get("logo"))
    sample = f"{base_url()}/r/XXXXXXX"
    img, warns, ok = render_qr(sample, st, logo)
    resp = send_file(png_bytes(img), mimetype="image/png")
    resp.headers["X-Warnings"] = json.dumps(warns)
    resp.headers["X-Scannable"] = {True: "yes", False: "no", None: "unknown"}[ok]
    return resp


@app.route("/create", methods=["POST"])
def create():
    target = clean_url(request.form.get("url"))
    if not target:
        abort(400, "Please enter a valid http(s) URL.")
    st = parse_style(request.form)
    slug = (request.form.get("slug") or "").strip().lower()
    if slug:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,39}", slug):
            abort(400, "Custom link: 3-40 chars, letters, numbers and dashes only.")
        if slug in RESERVED or db().execute(
                "SELECT 1 FROM qrcodes WHERE id=?", (slug,)).fetchone():
            abort(400, "That custom link is already taken.")
        qr_id = slug
    else:
        qr_id = secrets.token_urlsafe(5).replace("-", "a").replace("_", "b")
    logo = load_logo(request.files.get("logo"))
    if logo is not None:
        logo.save(os.path.join(LOGO_DIR, f"{qr_id}.png"))
    db().execute("INSERT INTO qrcodes(id,name,target,style,created) VALUES(?,?,?,?,?)",
                 (qr_id, (request.form.get("name") or target)[:80], target,
                  json.dumps(st), now().isoformat()))
    db().commit()
    return redirect(f"/stats/{qr_id}")


@app.route("/qr/<qr_id>.png")
def qr_image(qr_id):
    row = db().execute("SELECT * FROM qrcodes WHERE id=?", (qr_id,)).fetchone()
    if not row:
        abort(404)
    st = json.loads(row["style"])
    img, _, _ = render_qr(f"{base_url()}/r/{qr_id}", st, saved_logo(qr_id))
    return send_file(png_bytes(img), mimetype="image/png",
                     as_attachment=request.args.get("download") == "1",
                     download_name=f"qr-{qr_id}.png")


@app.route("/r/<qr_id>")
def scan(qr_id):
    row = db().execute("SELECT * FROM qrcodes WHERE id=?", (qr_id,)).fetchone()
    if not row or not row["active"]:
        abort(404)
    ua = request.headers.get("User-Agent", "")
    # skip link-preview bots so they don't inflate scan counts
    if not re.search(r"bot|crawler|spider|preview|facebookexternalhit", ua, re.I):
        device, os_, br = parse_ua(ua)
        ip = client_ip()
        visitor = hashlib.sha256(f"{ip}|{ua}".encode()).hexdigest()[:16]
        db().execute(
            "INSERT INTO scans(qr_id,ts,ip,visitor,device,os,browser,referrer,ua)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (qr_id, now().isoformat(), ip, visitor, device, os_, br,
             request.referrer or "", ua[:300]))
        db().commit()
    return redirect(row["target"], code=302)  # 302 so the target stays editable


@app.route("/stats/<qr_id>")
def stats(qr_id):
    d = db()
    row = d.execute("SELECT * FROM qrcodes WHERE id=?", (qr_id,)).fetchone()
    if not row:
        abort(404)
    total = d.execute("SELECT COUNT(*) FROM scans WHERE qr_id=?", (qr_id,)).fetchone()[0]
    unique = d.execute("SELECT COUNT(DISTINCT visitor) FROM scans WHERE qr_id=?",
                       (qr_id,)).fetchone()[0]

    def breakdown(col):
        return d.execute(f"SELECT {col} k, COUNT(*) c FROM scans WHERE qr_id=? "
                         f"GROUP BY {col} ORDER BY c DESC", (qr_id,)).fetchall()

    # last 14 days
    since = (now() - timedelta(days=13)).date()
    counts = {}
    for r in d.execute("SELECT substr(ts,1,10) day, COUNT(*) c FROM scans "
                       "WHERE qr_id=? AND substr(ts,1,10)>=? GROUP BY day",
                       (qr_id, since.isoformat())):
        counts[r["day"]] = r["c"]
    days = [((since + timedelta(days=i)).isoformat()) for i in range(14)]
    series = [(x[5:], counts.get(x, 0)) for x in days]
    peak = max([c for _, c in series] + [1])
    recent = d.execute("SELECT * FROM scans WHERE qr_id=? ORDER BY id DESC LIMIT 25",
                       (qr_id,)).fetchall()
    return render_template_string(
        STATS_HTML, q=row, total=total, unique=unique, series=series, peak=peak,
        devices=breakdown("device"), oses=breakdown("os"),
        browsers=breakdown("browser"), recent=recent,
        track_url=f"{base_url()}/r/{qr_id}")


@app.route("/update/<qr_id>", methods=["POST"])
def update(qr_id):
    target = clean_url(request.form.get("url"))
    if not target:
        abort(400, "Invalid URL")
    db().execute("UPDATE qrcodes SET target=?, name=?, active=? WHERE id=?",
                 (target, (request.form.get("name") or target)[:80],
                  1 if request.form.get("active") else 0, qr_id))
    db().commit()
    return redirect(f"/stats/{qr_id}")


@app.route("/delete/<qr_id>", methods=["POST"])
def delete(qr_id):
    db().execute("DELETE FROM qrcodes WHERE id=?", (qr_id,))
    db().execute("DELETE FROM scans WHERE qr_id=?", (qr_id,))
    db().commit()
    p = os.path.join(LOGO_DIR, f"{qr_id}.png")
    if os.path.exists(p):
        os.remove(p)
    return redirect("/")


@app.route("/export/<qr_id>.csv")
def export(qr_id):
    rows = db().execute("SELECT ts,ip,device,os,browser,referrer FROM scans "
                        "WHERE qr_id=? ORDER BY id", (qr_id,)).fetchall()
    out = ["timestamp,ip,device,os,browser,referrer"]
    for r in rows:
        out.append(",".join('"%s"' % str(v).replace('"', '""') for v in tuple(r)))
    return Response("\n".join(out), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=scans-{qr_id}.csv"})


# --------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------
CSS = """
<style>
:root{--bg:#f6f7fb;--card:#fff;--tx:#111827;--mut:#6b7280;--bd:#e5e7eb;--ac:#4f46e5}
@media(prefers-color-scheme:dark){:root{--bg:#0f1115;--card:#181b22;--tx:#e8eaf0;--mut:#9aa3b2;--bd:#2a2f3a;--ac:#818cf8}}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--tx)}
a{color:var(--ac)}.wrap{max-width:1080px;margin:0 auto;padding:24px 16px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:16px;margin:0 0 12px}
.card{background:var(--card);border:1px solid var(--bd);border-radius:14px;padding:18px;margin-bottom:16px}
.grid{display:grid;gap:16px;grid-template-columns:1fr 340px}@media(max-width:820px){.grid{grid-template-columns:1fr}}
label{display:block;font-size:13px;color:var(--mut);margin:10px 0 4px}
input[type=text],input[type=url],select,input[type=file]{width:100%;padding:9px 10px;border:1px solid var(--bd);border-radius:8px;background:var(--bg);color:var(--tx)}
input[type=color]{width:100%;height:38px;border:1px solid var(--bd);border-radius:8px;background:var(--bg);padding:2px}
input[type=range]{width:100%}.row{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:10px}
button,.btn{background:var(--ac);color:#fff;border:0;border-radius:8px;padding:10px 16px;font-size:14px;cursor:pointer;text-decoration:none;display:inline-block}
.btn.sec{background:transparent;color:var(--ac);border:1px solid var(--bd)}.btn.red{background:#dc2626}
.prev{position:sticky;top:16px;text-align:center}.prev img{width:100%;max-width:300px;border-radius:8px;border:1px solid var(--bd);background:#fff}
.badge{display:inline-block;padding:3px 10px;border-radius:99px;font-size:12px;margin:8px 0}
.ok{background:#dcfce7;color:#166534}.bad{background:#fee2e2;color:#991b1b}.unk{background:#e5e7eb;color:#374151}
.warn{font-size:12px;color:#b45309;text-align:left;margin:4px 0}
table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:7px 8px;border-bottom:1px solid var(--bd);text-align:left}
.stat{display:flex;gap:16px;flex-wrap:wrap}.stat div{flex:1;min-width:120px}.stat b{font-size:28px;display:block}
.bars{display:flex;align-items:flex-end;gap:4px;height:120px}.bars div{flex:1;background:var(--ac);border-radius:4px 4px 0 0;min-height:2px;position:relative}
.bars span{position:absolute;top:-16px;font-size:10px;left:0;right:0;text-align:center;color:var(--mut)}
.lbl{display:flex;gap:4px;font-size:10px;color:var(--mut)}.lbl span{flex:1;text-align:center}
.mut{color:var(--mut);font-size:13px}.hide{display:none}
</style>"""

INDEX_HTML = """<!doctype html><html><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>QR Studio</title>""" + CSS + """</head><body><div class=wrap>
<h1>QR Studio</h1><p class=mut>Design a QR code, track every scan, change the destination any time.</p>
<form id=f method=post action=/create enctype=multipart/form-data>
<div class=grid><div>
 <div class=card><h2>1. Destination</h2>
  <label>Name (for your list)</label><input type=text name=name placeholder="Summer menu poster">
  <label>Target URL</label><input type=url name=url placeholder="https://example.com" required>
  <label>Custom link (optional)</label>
  <div style="display:flex;align-items:center;gap:6px"><span class=mut style="white-space:nowrap">{{base}}/r/</span>
  <input type=text name=slug pattern="[a-zA-Z0-9][a-zA-Z0-9-]{2,39}" placeholder="summer-menu"></div></div>
 <div class=card><h2>2. Design</h2>
  <div class=row2>
   <div><label>Module shape</label><select name=shape>{% for s in shapes %}<option {{'selected' if s==st.shape}}>{{s}}</option>{% endfor %}</select></div>
   <div><label>Color style</label><select name=mask id=mask>{% for m in masks %}<option {{'selected' if m==st.mask}}>{{m}}</option>{% endfor %}</select></div></div>
  <div class=row>
   <div><label>Foreground</label><input type=color name=fg value="{{st.fg}}"></div>
   <div id=fg2box class=hide><label>Gradient end</label><input type=color name=fg2 value="{{st.fg2}}"></div>
   <div><label>Background</label><input type=color name=bg value="{{st.bg}}"></div></div>
  <div class=row>
   <div><label>Accuracy (error correction)</label><select name=ec>
     <option value=L>L - 7%</option><option value=M>M - 15%</option><option value=Q selected>Q - 25%</option><option value=H>H - 30%</option></select></div>
   <div><label>Module size</label><input type=range name=box min=6 max=30 value="{{st.box}}"></div>
   <div><label>Quiet zone</label><input type=range name=border min=1 max=10 value="{{st.border}}"></div></div></div>
 <div class=card><h2>3. Logo (optional)</h2>
  <input type=file name=logo accept="image/*">
  <label>Logo size (% of QR width)</label><input type=range name=logo_pct min=10 max=30 value="{{st.logo_pct}}">
  <label><input type=checkbox name=logo_bg checked> Background plate behind logo</label>
  <label><input type=checkbox name=logo_round checked> Rounded plate corners</label></div>
 <button type=submit>Create &amp; start tracking</button>
</div>
<div><div class="card prev"><h2>Live preview</h2><img id=pv alt="preview"><div id=badge class="badge unk">checking...</div><div id=warns></div>
 <p class=mut>Preview encodes a sample tracking link. Self-test decodes the image like a phone would.</p></div></div></div></form>

<div class=card><h2>Your QR codes</h2>
{% if rows %}<table><tr><th>Name</th><th>Target</th><th>Scans</th><th></th></tr>
{% for r in rows %}<tr><td>{{r.name}}</td><td class=mut>{{r.target[:50]}}</td><td>{{r.scans}}</td>
<td><a href="/stats/{{r.id}}">Stats</a> · <a href="/qr/{{r.id}}.png?download=1">PNG</a></td></tr>{% endfor %}</table>
{% else %}<p class=mut>Nothing yet - create your first one above.</p>{% endif %}</div>

<script>
const f=document.getElementById('f'),pv=document.getElementById('pv'),bd=document.getElementById('badge'),wr=document.getElementById('warns');
function toggle(){document.getElementById('fg2box').classList.toggle('hide',f.mask.value==='solid')}
let t;async function refresh(){toggle();const r=await fetch('/preview',{method:'POST',body:new FormData(f)});
 const s=r.headers.get('X-Scannable'),w=JSON.parse(r.headers.get('X-Warnings')||'[]');
 pv.src=URL.createObjectURL(await r.blob());
 bd.className='badge '+(s==='yes'?'ok':s==='no'?'bad':'unk');
 bd.textContent=s==='yes'?'Scan test passed':s==='no'?'Scan test FAILED':'Scan test unavailable';
 wr.innerHTML=w.map(x=>'<div class=warn>⚠ '+x.replace(/</g,'&lt;')+'</div>').join('')}
f.addEventListener('input',()=>{clearTimeout(t);t=setTimeout(refresh,250)});refresh();
</script></div></body></html>"""

STATS_HTML = """<!doctype html><html><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>{{q.name}} - stats</title>""" + CSS + """</head><body><div class=wrap>
<p><a href="/">&larr; All QR codes</a></p><h1>{{q.name}}</h1>
<p class=mut>Tracking link: <code>{{track_url}}</code> &rarr; {{q.target}}</p>
<div class=grid><div>
 <div class="card stat"><div><b>{{total}}</b>total scans</div><div><b>{{unique}}</b>unique visitors</div></div>
 <div class=card><h2>Last 14 days</h2><div class=bars>{% for d,c in series %}<div style="height:{{ (c/peak*100)|round }}%"><span>{{c if c else ''}}</span></div>{% endfor %}</div>
  <div class=lbl>{% for d,c in series %}<span>{{d[3:]}}</span>{% endfor %}</div></div>
 <div class=card><div class=row>
  <div><h2>Device</h2>{% for r in devices %}<div>{{r.k}} <b>{{r.c}}</b></div>{% else %}<span class=mut>-</span>{% endfor %}</div>
  <div><h2>OS</h2>{% for r in oses %}<div>{{r.k}} <b>{{r.c}}</b></div>{% else %}<span class=mut>-</span>{% endfor %}</div>
  <div><h2>Browser</h2>{% for r in browsers %}<div>{{r.k}} <b>{{r.c}}</b></div>{% else %}<span class=mut>-</span>{% endfor %}</div></div></div>
 <div class=card><h2>Recent scans</h2><table><tr><th>Time (UTC)</th><th>Device</th><th>OS</th><th>Browser</th><th>IP</th></tr>
 {% for s in recent %}<tr><td>{{s.ts[:19].replace('T',' ')}}</td><td>{{s.device}}</td><td>{{s.os}}</td><td>{{s.browser}}</td><td>{{s.ip}}</td></tr>
 {% else %}<tr><td colspan=5 class=mut>No scans yet. Scan the code to test.</td></tr>{% endfor %}</table>
 <p><a href="/export/{{q.id}}.csv">Export CSV</a></p></div></div>
<div><div class="card prev"><img src="/qr/{{q.id}}.png" alt=QR><p><a class=btn href="/qr/{{q.id}}.png?download=1">Download PNG</a></p></div>
 <div class=card><h2>Edit destination</h2><form method=post action="/update/{{q.id}}">
  <label>Name</label><input type=text name=name value="{{q.name}}">
  <label>Target URL</label><input type=url name=url value="{{q.target}}" required>
  <label><input type=checkbox name=active {{'checked' if q.active}}> Active (off = scans return 404)</label>
  <p><button type=submit>Save</button></p></form>
  <form method=post action="/delete/{{q.id}}" onsubmit="return confirm('Delete this QR and its scan history?')"><button class="btn red">Delete</button></form></div></div></div>
</div></body></html>"""

init_db()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
