import io
import json
import logging
import os
import re
import tempfile
import zipfile
from typing import Optional

import resvg_py
from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, File, function
from PIL import Image, ImageDraw, ImageFont
from pydantic import Field

HEX = r"^#[0-9A-Fa-f]{6}$"
RENDER_PX = 2048

WHITE = {"white", "#fff", "#ffffff", "rgb(255,255,255)", "none", "transparent", "inherit"}


class AppInput(BaseAppInput):
    mark: File = Field(description="SVG of the square-ish brand symbol.")
    lockup: Optional[File] = Field(default=None, description="Optional SVG of mark + wordmark, used on the og image.")
    name: str = Field(min_length=1, max_length=100, description="Brand name, written into site.webmanifest.")
    tagline: Optional[str] = Field(default=None, max_length=120, description="One line under the lockup on the og image.")
    color: str = Field(default="#2F0D47", pattern=HEX, description="Logo colour (#RRGGBB). Every non-white fill/stroke is recoloured to it.")
    background: str = Field(default="#F3EEE6", pattern=HEX, description="Tile and og background (#RRGGBB).")
    dark_background: Optional[str] = Field(default=None, pattern=HEX, description="When set, also output dark variants: logo in the background colour on this (#RRGGBB).")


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
    zip: File = Field(description="brand-assets.zip with every file above")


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


def og_image(art: Image.Image, tagline: Optional[str], bg: str, fg: str) -> Image.Image:
    W, H = 1200, 630
    canvas = Image.new("RGBA", (W, H), bg)
    font = ImageFont.load_default(size=36)
    text_h, gap = 0, 0
    if tagline:
        while font.getlength(tagline) > W * 0.84 and font.size > 18:
            font = ImageFont.load_default(size=font.size - 2)
        l, t, r, b = font.getbbox(tagline)
        text_h, gap = b - t, 48
    max_w, max_h = W * 0.6, H * 0.36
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
        """Render an SVG logo into favicons, app icons, an og image and a web manifest, plus a zip of all of them."""
        color, bg, dark = input_data.color.upper(), input_data.background.upper(), input_data.dark_background
        mark_src = self._read_svg(input_data.mark, "mark")
        lock_src = self._read_svg(input_data.lockup, "lockup") if input_data.lockup else None

        mark_svg = recolor_svg(mark_src, color)
        mark = render(mark_svg)
        mark_light = render(recolor_svg(mark_src, bg))
        hero_src = lock_src or mark_src
        hero = render(recolor_svg(hero_src, color))
        self.logger.info("rendered mark %sx%s, hero %sx%s (lockup=%s)", mark.width, mark.height, hero.width, hero.height, bool(lock_src))

        out = tempfile.mkdtemp(prefix="brand-assets-")
        files = {}

        def save(img, name, **kw):
            p = os.path.join(out, name)
            img.save(p, **kw)
            files[name] = p
            return p

        fav = {s: place(mark, (s, s), padding=0.06) for s in (16, 32, 48)}
        save(fav[16], "favicon-16.png")
        save(fav[32], "favicon-32.png")
        big = place(mark, (256, 256), padding=0.06)
        save(big, "favicon.ico", format="ICO", sizes=[(16, 16), (32, 32), (48, 48)])

        svg_fav = re.sub(r"(<svg\b[^>]*>)", lambda m: m.group(1) + "<style>@media (prefers-color-scheme: dark){[fill=\"%s\"]{fill:%s}[stroke=\"%s\"]{stroke:%s}}</style>" % (color, bg, color, bg), mark_svg, count=1)
        p = os.path.join(out, "favicon.svg")
        open(p, "w", encoding="utf-8").write(svg_fav)
        files["favicon.svg"] = p

        save(place(mark, (180, 180), bg=bg, padding=0.18).convert("RGB"), "apple-touch-icon.png")
        save(place(mark, (192, 192), padding=0.06), "icon-192.png")
        save(place(mark, (512, 512), padding=0.06), "icon-512.png")
        # Maskable safe zone: circle of radius 40% of the size; a square inscribed in it is 0.8/sqrt(2) wide.
        safe = 512 * 0.8 / (2 ** 0.5)
        sbox = ((512 - safe) / 2, (512 - safe) / 2, safe, safe)
        save(place(mark, (512, 512), bg=bg, box=sbox).convert("RGB"), "icon-maskable-512.png")
        save(og_image(hero, input_data.tagline, bg, color), "og-image.png")

        if dark:
            hero_light = render(recolor_svg(hero_src, bg))
            save(og_image(hero_light, input_data.tagline, dark, bg), "og-image-dark.png")
            save(place(mark_light, (180, 180), bg=dark, padding=0.18).convert("RGB"), "apple-touch-icon-dark.png")
            save(place(mark_light, (512, 512), bg=dark, box=sbox).convert("RGB"), "icon-maskable-512-dark.png")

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
        p = os.path.join(out, "site.webmanifest")
        open(p, "w", encoding="utf-8").write(json.dumps(manifest, indent=2) + "\n")
        files["site.webmanifest"] = p

        zp = os.path.join(out, "brand-assets.zip")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for n, fp in files.items():
                z.write(fp, n)
        self.logger.info("wrote %d files: %s", len(files), ", ".join(files))

        f = lambda n: File(path=files[n]) if n in files else None
        return AppOutput(
            favicon_ico=f("favicon.ico"), favicon_16=f("favicon-16.png"), favicon_32=f("favicon-32.png"),
            favicon_svg=f("favicon.svg"), apple_touch_icon=f("apple-touch-icon.png"),
            icon_192=f("icon-192.png"), icon_512=f("icon-512.png"), icon_maskable_512=f("icon-maskable-512.png"),
            og_image=f("og-image.png"), og_image_dark=f("og-image-dark.png"),
            apple_touch_icon_dark=f("apple-touch-icon-dark.png"), icon_maskable_512_dark=f("icon-maskable-512-dark.png"),
            webmanifest=f("site.webmanifest"), zip=File(path=zp),
        )
