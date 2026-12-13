import io
import json
import logging
import os
import re
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from typing import List, Literal, Optional

import resvg_py
from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, File, function
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import Field

HEX = r"^#[0-9A-Fa-f]{6}$"
RENDER_PX = 2048
SS = 4  # supersampling for masks

WHITE = {"white", "#fff", "#ffffff", "rgb(255,255,255)", "none", "transparent", "inherit"}

Platform = Literal["web", "pwa", "ios", "android", "macos", "windows", "social"]
ALL_PLATFORMS = ["web", "pwa", "ios", "android", "macos", "windows", "social"]


class AppInput(BaseAppInput):
    mark: File = Field(description="SVG of the square-ish brand symbol.")
    lockup: Optional[File] = Field(default=None, description="Optional SVG of mark + wordmark, used on og/social images and the Play feature graphic.")
    name: str = Field(min_length=1, max_length=100, description="Brand name, written into the manifests.")
    tagline: Optional[str] = Field(default=None, max_length=120, description="One line under the lockup on og and social images.")
    color: str = Field(default="#2F0D47", pattern=HEX, description="Logo colour (#RRGGBB). Every non-white fill/stroke is recoloured to it.")
    background: str = Field(default="#F3EEE6", pattern=HEX, description="Tile and og background (#RRGGBB).")
    dark_background: Optional[str] = Field(default=None, pattern=HEX, description="When set, also output dark variants: logo in the background colour on this (#RRGGBB).")
    platforms: List[Platform] = Field(default_factory=lambda: ["web"], min_length=1, max_length=7, description="Which icon sets to build into the zip: web, pwa, ios, android, macos, windows, social.")
    padding: Optional[float] = Field(default=None, ge=0.0, le=0.4, description="Padding per side as a fraction of the icon (0-0.4). Overrides each icon's default; safe-zone icons (maskable, adaptive, iOS dark/tinted) keep their safe zone.")
    corner_radius: Optional[Literal["none", "ios", "android-squircle", "circle"]] = Field(default=None, description="Shape of tile icons (PWA any-purpose icons, Android legacy launcher, Windows tiles). Unset keeps each platform's default.")
    icon_background: Optional[str] = Field(default=None, pattern=HEX, description="Background of tile icons (#RRGGBB). Defaults to background.")


class AppOutput(BaseAppOutput):
    favicon_ico: File = Field(description="favicon.ico with 16, 32 and 48 px")
    favicon_16: File = Field(description="favicon-16.png, transparent")
    favicon_32: File = Field(description="favicon-32.png, transparent")
    favicon_svg: File = Field(description="favicon.svg with a prefers-color-scheme dark style")
    apple_touch_icon: File = Field(description="apple-touch-icon.png 180x180 on background")
    icon_192: File = Field(description="icon-192.png, transparent")
    icon_512: File = Field(description="icon-512.png, transparent")
    icon_maskable_512: File = Field(description="icon-maskable-512.png, mark in the 80% safe zone on background")
    og_image: File = Field(description="og-image.png 1200x630")
    og_image_dark: Optional[File] = Field(default=None, description="og-image-dark.png (only with dark_background)")
    apple_touch_icon_dark: Optional[File] = Field(default=None, description="apple-touch-icon-dark.png (only with dark_background)")
    icon_maskable_512_dark: Optional[File] = Field(default=None, description="icon-maskable-512-dark.png (only with dark_background)")
    webmanifest: File = Field(description="site.webmanifest")
    twitter_image: Optional[File] = Field(default=None, description="twitter-image.png 1200x600")
    twitter_image_dark: Optional[File] = Field(default=None, description="twitter-image-dark.png (only with dark_background)")
    zip: File = Field(description="brand-assets.zip: one folder per platform (web/, pwa/, ios/, android/, macos/, windows/, social/) and README.txt")
    file_count: int = Field(default=0, description="Number of files in the zip")


# ---------------------------------------------------------------- rendering

def _norm(v: str) -> str:
    return re.sub(r"\s+", "", v.strip().lower())


def recolor_svg(svg: str, color: str) -> str:
    """Recolour every non-white fill/stroke (attributes and inline styles); white stays (mask fills)."""
    def attr(m):
        return m.group(0) if _norm(m.group(3)) in WHITE or m.group(3).startswith("url(") else '%s=%s%s%s' % (m.group(1), m.group(2), color, m.group(2))

    svg = re.sub(r'\b(fill|stroke|stop-color)=(["\'])(.*?)\2', lambda m: attr(m), svg)

    def style_prop(m):
        v = m.group(2)
        return m.group(0) if _norm(v) in WHITE or v.strip().startswith("url(") else "%s:%s" % (m.group(1), color)

    def style(m):
        body = re.sub(r'(fill|stroke|stop-color)\s*:\s*([^;"\']+)', style_prop, m.group(2))
        return 'style=%s%s%s' % (m.group(1), body, m.group(1))

    svg = re.sub(r'style=(["\'])(.*?)\1', style, svg)
    svg = re.sub(r'(<style[^>]*>)(.*?)(</style>)', lambda m: m.group(1) + re.sub(r'(fill|stroke|stop-color)\s*:\s*([^;}]+)', style_prop, m.group(2)) + m.group(3), svg, flags=re.S)
    return svg


def render(svg: str, px: int = RENDER_PX) -> Image.Image:
    """Render the SVG with its longer side at px, cropped to the painted pixels."""
    m = re.search(r'viewBox=["\']\s*([-\d.eE]+)[\s,]+([-\d.eE]+)[\s,]+([-\d.eE]+)[\s,]+([-\d.eE]+)', svg)
    w = h = None
    if m:
        w, h = float(m.group(3)), float(m.group(4))
    kw = {"width": px} if (not w or w >= h) else {"height": px}
    data = resvg_py.svg_to_bytes(svg_string=svg, **kw)
    img = Image.open(io.BytesIO(bytes(data))).convert("RGBA")
    bbox = img.getchannel("A").getbbox()
    if not bbox:
        raise ValueError("The SVG renders to an empty image")
    return img.crop(bbox)


def place(art: Image.Image, size, bg=None, padding: float = 0.0, box=None) -> Image.Image:
    """Fit art into size (w,h) with padding fraction per side, or into box (x,y,w,h); centred."""
    W, H = size
    canvas = Image.new("RGBA", (W, H), bg or (0, 0, 0, 0))
    if box is None:
        box = (W * padding, H * padding, W * (1 - 2 * padding), H * (1 - 2 * padding))
    bx, by, bw, bh = box
    s = min(bw / art.width, bh / art.height)
    nw, nh = max(1, round(art.width * s)), max(1, round(art.height * s))
    a = art.resize((nw, nh), Image.LANCZOS)
    canvas.alpha_composite(a, (round(bx + (bw - nw) / 2), round(by + (bh - nh) / 2)))
    return canvas


def place_in_circle(art: Image.Image, size: int, diameter_frac: float, bg=None) -> Image.Image:
    """Scale art so its bounding box fits inside a centred circle of diameter_frac * size (adaptive/maskable safe zones)."""
    d = size * diameter_frac
    s = d / (art.width ** 2 + art.height ** 2) ** 0.5
    w, h = art.width * s, art.height * s
    return place(art, (size, size), bg=bg, box=((size - w) / 2, (size - h) / 2, w, h))


def shape_mask(size, shape: str, inset: float = 0.0) -> Image.Image:
    """L mask of a tile shape; inset is the margin fraction per side (macOS uses 100/1024)."""
    W, H = size
    big = Image.new("L", (W * SS, H * SS), 0)
    d = ImageDraw.Draw(big)
    x0, y0 = W * SS * inset, H * SS * inset
    x1, y1 = W * SS * (1 - inset) - 1, H * SS * (1 - inset) - 1
    side = min(x1 - x0, y1 - y0)
    if shape == "circle":
        d.ellipse((x0, y0, x1, y1), fill=255)
    elif shape == "ios":
        d.rounded_rectangle((x0, y0, x1, y1), radius=side * 0.2237, fill=255)
    elif shape == "macos":
        d.rounded_rectangle((x0, y0, x1, y1), radius=side * 0.225, fill=255)
    elif shape == "android-squircle":
        cx, cy, rx, ry, n = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2, 4.0
        import math
        pts = []
        for i in range(720):
            t = 2 * math.pi * i / 720
            c, s = math.cos(t), math.sin(t)
            pts.append((cx + rx * (abs(c) ** (2 / n)) * (1 if c >= 0 else -1), cy + ry * (abs(s) ** (2 / n)) * (1 if s >= 0 else -1)))
        d.polygon(pts, fill=255)
    else:
        d.rectangle((x0, y0, x1, y1), fill=255)
    return big.resize((W, H), Image.LANCZOS)


def tile(art, size, bg, shape, padding, inset=0.0):
    """Mark on a shaped background tile; transparent outside the shape."""
    W, H = size
    fill = Image.new("RGBA", (W, H), bg)
    inner = (W * (1 - 2 * inset), H * (1 - 2 * inset))
    pw, ph = inner[0] * padding, inner[1] * padding
    fill = place(art, (W, H), bg=bg, box=(W * inset + pw, H * inset + ph, inner[0] - 2 * pw, inner[1] - 2 * ph))
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    out.paste(fill, (0, 0), shape_mask(size, shape, inset))
    return out


def banner(art: Image.Image, tagline: Optional[str], size, bg: str, fg: str, safe=None) -> Image.Image:
    """Lockup + optional tagline centred on bg; safe=(w,h) restricts content to a centred area (YouTube)."""
    W, H = size
    SW, SH = safe or (W, H)
    canvas = Image.new("RGBA", (W, H), bg)
    fs = max(14, round(SH * 0.057))
    font = ImageFont.load_default(size=fs)
    text_h, gap = 0, 0
    if tagline:
        while font.getlength(tagline) > SW * 0.84 and font.size > 12:
            font = ImageFont.load_default(size=font.size - 2)
        l, t, r, b = font.getbbox(tagline)
        text_h, gap = b - t, round(SH * 0.076)
    wide = SW / SH > 2.5
    max_w = SW * (0.5 if wide else 0.6)
    max_h = SH * (0.42 if tagline and wide else 0.36 if tagline else 0.5)
    s = min(max_w / art.width, max_h / art.height)
    nw, nh = round(art.width * s), round(art.height * s)
    a = art.resize((nw, nh), Image.LANCZOS)
    top = round((H - (nh + gap + text_h)) / 2)
    canvas.alpha_composite(a, (round((W - nw) / 2), top))
    if tagline:
        d = ImageDraw.Draw(canvas)
        l, t, r, b = font.getbbox(tagline)
        d.text((round((W - (r - l)) / 2) - l, top + nh + gap - t), tagline, font=font, fill=fg)
    return canvas.convert("RGB")


def og_image(art, tagline, bg, fg):
    return banner(art, tagline, (1200, 630), bg, fg)


# ---------------------------------------------------------------- iOS / Android tables

IOS_ICONS = [  # (idiom, size pt, scale)
    ("iphone", 20, 2), ("iphone", 20, 3), ("iphone", 29, 2), ("iphone", 29, 3),
    ("iphone", 40, 2), ("iphone", 40, 3), ("iphone", 60, 2), ("iphone", 60, 3),
    ("ipad", 20, 1), ("ipad", 20, 2), ("ipad", 29, 1), ("ipad", 29, 2),
    ("ipad", 40, 1), ("ipad", 40, 2), ("ipad", 76, 1), ("ipad", 76, 2), ("ipad", 83.5, 2),
]
ANDROID_DENSITIES = [("mdpi", 1.0), ("hdpi", 1.5), ("xhdpi", 2.0), ("xxhdpi", 3.0), ("xxxhdpi", 4.0)]
MACOS_SIZES = [16, 32, 128, 256, 512]

README = """Brand assets for {name}
Generated by inference.sh infsh/brand-assets. Folders present: {folders}

web/        Copy to your site root. Link from <head>:
              <link rel="icon" href="/favicon.ico" sizes="48x48">
              <link rel="icon" href="/favicon.svg" type="image/svg+xml">
              <link rel="apple-touch-icon" href="/apple-touch-icon.png">
              <link rel="manifest" href="/site.webmanifest">
              <meta property="og:image" content="/og-image.png">
              <meta name="twitter:image" content="/twitter-image.png">
pwa/        icons/ and manifest.webmanifest for an installable PWA: icon-48..512 (purpose any),
            icon-maskable-192/512 (purpose maskable, mark in the 80% safe zone),
            icon-monochrome-512 (purpose monochrome, Android themed icon). Serve icons/ at /icons/.
ios/        AppIcon.appiconset: drag into Assets.xcassets in Xcode (replace the existing AppIcon).
            1024 marketing icon (opaque, no alpha), every iPhone/iPad size, and iOS 18 dark
            (transparent background) and tinted (grayscale) variants.
android/    res/: merge into app/src/main/res. mipmap-*/ic_launcher(.png, _round, _foreground,
            _monochrome), mipmap-anydpi-v26/ic_launcher.xml and ic_launcher_round.xml (adaptive icon),
            values/ic_launcher_background.xml (background colour).
            play-store/: icon-512.png (hi-res icon, 32-bit PNG) and feature-graphic-1024x500.png.
macos/      AppIcon.icns (macOS rounded-square shape with the standard margin) and AppIcon.iconset/
            PNGs 16..1024. Use the .icns for a bundle, or the iconset in an Xcode asset catalog.
windows/    mstile-70x70/150x150/310x150/310x310.png and browserconfig.xml; serve at the site root
            and add <meta name="msapplication-config" content="/browserconfig.xml">.
social/     og 1200x630, twitter 1200x600, square post 1080x1080, LinkedIn banner 1584x396,
            X header 1500x500, YouTube banner 2560x1440 (content inside the 1546x423 safe area).
            *-dark.png variants when a dark background was given.
"""


def validate_contents_json(path_dir: str):
    data = json.load(open(os.path.join(path_dir, "Contents.json")))
    assert data["info"]["version"] == 1, "Contents.json info.version"
    for e in data["images"]:
        fn = e.get("filename")
        assert fn, "entry without filename: %s" % e
        img = Image.open(os.path.join(path_dir, fn))
        pt = float(e["size"].split("x")[0])
        scale = int(e.get("scale", "1x").rstrip("x"))
        want = round(pt * scale)
        assert img.size == (want, want), "%s is %s, Contents.json wants %d" % (fn, img.size, want)
        if e["idiom"] == "ios-marketing" or (e["idiom"] == "universal" and not e.get("appearances")):
            assert img.mode == "RGB", "%s must have no alpha (mode %s)" % (fn, img.mode)
    return len(data["images"])


def validate_android_xml(res: str):
    A = "{http://schemas.android.com/apk/res/android}"
    n = 0
    for name in ("ic_launcher.xml", "ic_launcher_round.xml"):
        root = ET.parse(os.path.join(res, "mipmap-anydpi-v26", name)).getroot()
        assert root.tag == "adaptive-icon", root.tag
        refs = {c.tag: c.get(A + "drawable") for c in root}
        assert set(refs) == {"background", "foreground", "monochrome"}, refs
        for tag, ref in refs.items():
            kind, rname = ref.lstrip("@").split("/")
            if kind == "color":
                col = ET.parse(os.path.join(res, "values", "ic_launcher_background.xml")).getroot()
                assert any(c.get("name") == rname and re.match(HEX, c.text or "") for c in col), "missing colour " + rname
            else:
                for dens, _ in ANDROID_DENSITIES:
                    assert os.path.exists(os.path.join(res, "%s-%s" % (kind, dens), rname + ".png")), "missing %s %s" % (dens, rname)
        n += 1
    return n


# ---------------------------------------------------------------- app

class App(BaseApp):
    async def setup(self, config=None):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def _read_svg(self, f: File, field: str) -> str:
        ref = (f.filename or f.path or f.uri or "").lower().split("?")[0]
        data = open(f.path, "rb").read()
        text = data.decode("utf-8", errors="replace")
        if "<svg" not in text[:4096].lower():
            raise ValueError("%s must be an SVG file (got %s)" % (field, ref or "unknown"))
        return text

    @function(annotations={"title": "Generate brand asset set", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False})
    async def run(self, input_data: AppInput) -> AppOutput:
        """Render an SVG logo into icon sets for web, PWA, iOS, Android, macOS, Windows and social images, plus a zip with one folder per platform."""
        color, bg, dark = input_data.color.upper(), input_data.background.upper(), input_data.dark_background
        dark = dark.upper() if dark else None
        tile_bg = (input_data.icon_background or bg).upper()
        platforms = [p for p in ALL_PLATFORMS if p in set(input_data.platforms)]
        pad = lambda default: default if input_data.padding is None else input_data.padding
        shape_override = input_data.corner_radius

        mark_src = self._read_svg(input_data.mark, "mark")
        lock_src = self._read_svg(input_data.lockup, "lockup") if input_data.lockup else None
        mark_svg = recolor_svg(mark_src, color)
        mark = render(mark_svg)
        mark_light = render(recolor_svg(mark_src, bg))
        mark_white = render(recolor_svg(mark_src, "#FEFEFE"))  # near-white for monochrome/tinted art (recolor keeps pure white fills untouched)
        hero_src = lock_src or mark_src
        hero = render(recolor_svg(hero_src, color))
        hero_light = render(recolor_svg(hero_src, bg)) if dark else None
        self.logger.info("platforms=%s rendered mark %sx%s, hero %sx%s (lockup=%s)", platforms, mark.width, mark.height, hero.width, hero.height, bool(lock_src))

        out = tempfile.mkdtemp(prefix="brand-assets-")
        files = {}  # zip path -> local path

        def save(img, name, **kw):
            p = os.path.join(out, name)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            img.save(p, **kw)
            files[name] = p
            return p

        def write(name, text):
            p = os.path.join(out, name)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w", encoding="utf-8").write(text)
            files[name] = p
            return p

        # ---- web (always built: its files are the top-level outputs; zipped only when selected)
        top = {}
        wdir = os.path.join(out, "_web")
        os.makedirs(wdir, exist_ok=True)

        def wsave(img, name, **kw):
            p = os.path.join(wdir, name)
            img.save(p, **kw)
            top[name] = p

        fav = {s: place(mark, (s, s), padding=pad(0.06)) for s in (16, 32)}
        wsave(fav[16], "favicon-16.png")
        wsave(fav[32], "favicon-32.png")
        wsave(place(mark, (256, 256), padding=pad(0.06)), "favicon.ico", format="ICO", sizes=[(16, 16), (32, 32), (48, 48)])
        svg_fav = re.sub(r"(<svg\b[^>]*>)", lambda m: m.group(1) + "<style>@media (prefers-color-scheme: dark){[fill=\"%s\"]{fill:%s}[stroke=\"%s\"]{stroke:%s}}</style>" % (color, bg, color, bg), mark_svg, count=1)
        open(os.path.join(wdir, "favicon.svg"), "w", encoding="utf-8").write(svg_fav)
        top["favicon.svg"] = os.path.join(wdir, "favicon.svg")
        wsave(place(mark, (180, 180), bg=tile_bg, padding=pad(0.18)).convert("RGB"), "apple-touch-icon.png")
        wsave(place(mark, (192, 192), padding=pad(0.06)), "icon-192.png")
        wsave(place(mark, (512, 512), padding=pad(0.06)), "icon-512.png")
        safe = 512 * 0.8 / (2 ** 0.5)
        sbox = ((512 - safe) / 2, (512 - safe) / 2, safe, safe)
        wsave(place(mark, (512, 512), bg=tile_bg, box=sbox).convert("RGB"), "icon-maskable-512.png")
        wsave(og_image(hero, input_data.tagline, bg, color), "og-image.png")
        wsave(banner(hero, input_data.tagline, (1200, 600), bg, color), "twitter-image.png")
        if dark:
            wsave(og_image(hero_light, input_data.tagline, dark, bg), "og-image-dark.png")
            wsave(banner(hero_light, input_data.tagline, (1200, 600), dark, bg), "twitter-image-dark.png")
            wsave(place(mark_light, (180, 180), bg=dark, padding=pad(0.18)).convert("RGB"), "apple-touch-icon-dark.png")
            wsave(place(mark_light, (512, 512), bg=dark, box=sbox).convert("RGB"), "icon-maskable-512-dark.png")
        manifest = {
            "name": input_data.name,
            "short_name": input_data.name[:12],
            "icons": [
                {"src": "/favicon-16.png", "sizes": "16x16", "type": "image/png"},
                {"src": "/favicon-32.png", "sizes": "32x32", "type": "image/png"},
                {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png"},
                {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png"},
                {"src": "/icon-maskable-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"},
            ],
            "theme_color": color,
            "background_color": bg,
            "display": "standalone",
        }
        open(os.path.join(wdir, "site.webmanifest"), "w", encoding="utf-8").write(json.dumps(manifest, indent=2) + "\n")
        top["site.webmanifest"] = os.path.join(wdir, "site.webmanifest")
        if "web" in platforms:
            for n, p in top.items():
                files["web/" + n] = p

        # ---- pwa
        if "pwa" in platforms:
            pwa_shape = shape_override or "none"
            icons = []
            for s in (48, 72, 96, 128, 144, 152, 192, 256, 384, 512):
                if pwa_shape == "none":
                    img = place(mark, (s, s), padding=pad(0.06))
                else:
                    img = tile(mark, (s, s), tile_bg, pwa_shape, pad(0.18))
                save(img, "pwa/icons/icon-%d.png" % s)
                icons.append({"src": "/icons/icon-%d.png" % s, "sizes": "%dx%d" % (s, s), "type": "image/png", "purpose": "any"})
            for s in (192, 512):
                save(place_in_circle(mark, s, 0.8, bg=tile_bg).convert("RGB"), "pwa/icons/icon-maskable-%d.png" % s)
                icons.append({"src": "/icons/icon-maskable-%d.png" % s, "sizes": "%dx%d" % (s, s), "type": "image/png", "purpose": "maskable"})
            save(place_in_circle(mark, 512, 0.8), "pwa/icons/icon-monochrome-512.png")
            icons.append({"src": "/icons/icon-monochrome-512.png", "sizes": "512x512", "type": "image/png", "purpose": "monochrome"})
            write("pwa/manifest.webmanifest", json.dumps({
                "name": input_data.name, "short_name": input_data.name[:12], "start_url": "/", "scope": "/",
                "display": "standalone", "theme_color": color, "background_color": bg, "icons": icons,
            }, indent=2) + "\n")

        # ---- ios
        if "ios" in platforms:
            d = "ios/AppIcon.appiconset/"
            ipad = pad(0.18)
            entries = []
            master = place(mark, (1024, 1024), bg=tile_bg, padding=ipad).convert("RGB")
            save(master, d + "AppIcon-1024.png")
            # iOS 18 appearances: dark = light mark on transparent; tinted = grayscale mark on black.
            save(place(mark_light, (1024, 1024), padding=max(ipad, 0.18)), d + "AppIcon-1024-dark.png")
            gray = ImageOps.grayscale(place(mark_white, (1024, 1024), bg="#000000", padding=max(ipad, 0.18)).convert("RGB"))
            save(gray, d + "AppIcon-1024-tinted.png")
            entries.append({"filename": "AppIcon-1024.png", "idiom": "universal", "platform": "ios", "size": "1024x1024"})
            entries.append({"appearances": [{"appearance": "luminosity", "value": "dark"}], "filename": "AppIcon-1024-dark.png", "idiom": "universal", "platform": "ios", "size": "1024x1024"})
            entries.append({"appearances": [{"appearance": "luminosity", "value": "tinted"}], "filename": "AppIcon-1024-tinted.png", "idiom": "universal", "platform": "ios", "size": "1024x1024"})
            for idiom, pt, sc in IOS_ICONS:
                px = round(pt * sc)
                ptl = ("%g" % pt)
                fn = "AppIcon-%s@%dx.png" % (ptl, sc) if idiom == "iphone" else "AppIcon-%s@%dx~ipad.png" % (ptl, sc)
                save(master.resize((px, px), Image.LANCZOS), d + fn)
                entries.append({"filename": fn, "idiom": idiom, "scale": "%dx" % sc, "size": "%sx%s" % (ptl, ptl)})
            save(master, d + "AppIcon-marketing-1024.png")
            entries.append({"filename": "AppIcon-marketing-1024.png", "idiom": "ios-marketing", "scale": "1x", "size": "1024x1024"})
            write(d + "Contents.json", json.dumps({"images": entries, "info": {"author": "xcode", "version": 1}}, indent=2) + "\n")
            n = validate_contents_json(os.path.join(out, d))
            self.logger.info("ios Contents.json valid: %d entries", n)

        # ---- android
        if "android" in platforms:
            r = "android/res/"
            leg_shape = shape_override or "android-squircle"
            for dens, k in ANDROID_DENSITIES:
                s, fg = round(48 * k), round(108 * k)
                legacy = tile(mark, (s, s), tile_bg, leg_shape if leg_shape != "none" else "none", pad(0.2))
                save(legacy, r + "mipmap-%s/ic_launcher.png" % dens)
                save(tile(mark, (s, s), tile_bg, "circle", max(pad(0.2), 0.2)), r + "mipmap-%s/ic_launcher_round.png" % dens)
                save(place_in_circle(mark, fg, 66 / 108), r + "mipmap-%s/ic_launcher_foreground.png" % dens)
                save(place_in_circle(mark_white, fg, 66 / 108), r + "mipmap-%s/ic_launcher_monochrome.png" % dens)
            ns = 'xmlns:android="http://schemas.android.com/apk/res/android"'
            adaptive = ('<?xml version="1.0" encoding="utf-8"?>\n<adaptive-icon %s>\n'
                        '    <background android:drawable="@color/ic_launcher_background" />\n'
                        '    <foreground android:drawable="@mipmap/ic_launcher_foreground" />\n'
                        '    <monochrome android:drawable="@mipmap/ic_launcher_monochrome" />\n'
                        '</adaptive-icon>\n') % ns
            write(r + "mipmap-anydpi-v26/ic_launcher.xml", adaptive)
            write(r + "mipmap-anydpi-v26/ic_launcher_round.xml", adaptive)
            write(r + "values/ic_launcher_background.xml", '<?xml version="1.0" encoding="utf-8"?>\n<resources>\n    <color name="ic_launcher_background">%s</color>\n</resources>\n' % tile_bg)
            n = validate_android_xml(os.path.join(out, r))
            self.logger.info("android adaptive icon XML valid: %d files", n)
            save(place(mark, (512, 512), bg=tile_bg, padding=pad(0.2)), "android/play-store/icon-512.png")  # RGBA = 32-bit PNG
            save(banner(hero, None, (1024, 500), bg, color), "android/play-store/feature-graphic-1024x500.png")

        # ---- macos
        if "macos" in platforms:
            inset = 100 / 1024
            master = tile(mark, (1024, 1024), tile_bg, "macos", pad(0.18), inset=inset)
            for s in MACOS_SIZES:
                save(master.resize((s, s), Image.LANCZOS), "macos/AppIcon.iconset/icon_%dx%d.png" % (s, s))
                save(master.resize((s * 2, s * 2), Image.LANCZOS), "macos/AppIcon.iconset/icon_%dx%d@2x.png" % (s, s))
            save(master, "macos/AppIcon.icns", format="ICNS")

        # ---- windows
        if "windows" in platforms:
            wshape = shape_override or "none"
            for (w, h) in ((70, 70), (150, 150), (310, 150), (310, 310)):
                p = pad(0.22 if w == h else 0.18)
                if wshape == "none":
                    img = place(mark, (w, h), box=(w * p, h * p, w * (1 - 2 * p), h * (1 - 2 * p)))
                else:
                    img = tile(mark, (w, h), tile_bg, wshape, p)
                save(img, "windows/mstile-%dx%d.png" % (w, h))
            write("windows/browserconfig.xml", '<?xml version="1.0" encoding="utf-8"?>\n<browserconfig>\n  <msapplication>\n    <tile>\n'
                  '      <square70x70logo src="/mstile-70x70.png"/>\n      <square150x150logo src="/mstile-150x150.png"/>\n'
                  '      <wide310x150logo src="/mstile-310x150.png"/>\n      <square310x310logo src="/mstile-310x310.png"/>\n'
                  '      <TileColor>%s</TileColor>\n    </tile>\n  </msapplication>\n</browserconfig>\n' % tile_bg)
            ET.parse(os.path.join(out, "windows/browserconfig.xml"))

        # ---- social
        if "social" in platforms:
            specs = [("og-1200x630", (1200, 630), None), ("twitter-1200x600", (1200, 600), None),
                     ("square-1080x1080", (1080, 1080), None), ("linkedin-banner-1584x396", (1584, 396), None),
                     ("x-header-1500x500", (1500, 500), None), ("youtube-banner-2560x1440", (2560, 1440), (1546, 423))]
            for name, size, sa in specs:
                save(banner(hero, input_data.tagline, size, bg, color, safe=sa), "social/%s.png" % name)
                if dark:
                    save(banner(hero_light, input_data.tagline, size, dark, bg, safe=sa), "social/%s-dark.png" % name)

        write("README.txt", README.format(name=input_data.name, folders=", ".join(p + "/" for p in platforms)))

        zp = os.path.join(out, "brand-assets.zip")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for n, fp in sorted(files.items()):
                z.write(fp, n)
        self.logger.info("zip: %d files across %s", len(files), ", ".join(platforms))

        f = lambda n: File(path=top[n]) if n in top else None
        return AppOutput(
            favicon_ico=f("favicon.ico"), favicon_16=f("favicon-16.png"), favicon_32=f("favicon-32.png"),
            favicon_svg=f("favicon.svg"), apple_touch_icon=f("apple-touch-icon.png"),
            icon_192=f("icon-192.png"), icon_512=f("icon-512.png"), icon_maskable_512=f("icon-maskable-512.png"),
            og_image=f("og-image.png"), og_image_dark=f("og-image-dark.png"),
            apple_touch_icon_dark=f("apple-touch-icon-dark.png"), icon_maskable_512_dark=f("icon-maskable-512-dark.png"),
            webmanifest=f("site.webmanifest"), twitter_image=f("twitter-image.png"), twitter_image_dark=f("twitter-image-dark.png"),
            zip=File(path=zp), file_count=len(files),
        )
