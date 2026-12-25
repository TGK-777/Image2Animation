"""A tiny slide-deck builder: one description of the slides, two outputs.

  - a .pptx (python-pptx), the file that is presented, and
  - a .pdf (the same boxes drawn as HTML and printed by Edge or Chrome), because this PC has no PowerPoint.

Positions are in inches on a 13.333 x 7.5 slide. The HTML pass also reports any text that does not fit its box.
"""
import html
import pathlib
import shutil
import subprocess
import tempfile
import time

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from lxml import etree

INK, ACCENT, MUTED = "151B2C", "2563EB", "556072"
SOFT, HEAD, RULE = "F1F5FB", "1E3A8A", "FFFFFF"
W, H = 13.333, 7.5
FOOT = "Image2Animation  |  Deep Generative Models, HIT  |  interim"


def P(text, lead=None, size=None, color=None, bold=None, bullet=False, align=None):
    """One paragraph. `lead` is a bold opening phrase."""
    return {"t": text, "lead": lead, "size": size, "color": color, "bold": bold, "bullet": bullet, "align": align}


def _paras(body, size, color, bold):
    out = []
    for item in body if isinstance(body, list) else [body]:
        p = dict(item) if isinstance(item, dict) else P(item)
        if p["t"].startswith("- "):
            p["t"], p["bullet"] = p["t"][2:], True
        p["size"] = p["size"] or size
        p["color"] = p["color"] or color
        p["bold"] = bold if p["bold"] is None else p["bold"]
        out.append(p)
    return out


def _rgb(hexcode):
    return RGBColor.from_string(hexcode)


def _run_browser(args, out, timeout=180):
    """Edge on Windows returns before it has written the file, so delete the old file and wait for the new one."""
    out = pathlib.Path(out)
    out.unlink(missing_ok=True)
    subprocess.run(args, check=True, capture_output=True, timeout=timeout)
    start, last = time.time(), -1
    while time.time() - start < timeout:
        if out.exists():
            size = out.stat().st_size
            if size > 0 and size == last:
                return
            last = size
        time.sleep(0.8)
    raise RuntimeError(f"the browser did not write {out}")


class Deck:
    def __init__(self):
        self.slides = []

    def slide(self, title, kicker="", notes="", big=False):
        s = {"title": title, "kicker": kicker, "notes": notes, "big": big, "shapes": []}
        self.slides.append(s)
        return s

    # ---- primitives (shared by both outputs) ----
    def text(self, s, body, x, y, w, h, size=16, color=INK, bold=False, fill=None, anchor="top", align="left",
             pad=(0.1, 0.05)):
        s["shapes"].append(("text", dict(paras=_paras(body, size, color, bold), x=x, y=y, w=w, h=h, fill=fill,
                                         anchor=anchor, align=align, pad=pad)))

    def card(self, s, big, small, x, y, w, h, color=ACCENT):
        """A big number with one or more caption lines under it."""
        lines = small if isinstance(small, list) else [small]
        self.text(s, [P(big, size=38, color=color, bold=True, align="center")] +
                  [P(t, size=14, color=INK, align="center") for t in lines], x, y, w, h, fill=SOFT,
                  anchor="middle", pad=(0.15, 0.08))

    def table(self, s, rows, x, y, w, widths=None, size=14, row=0.4, header=True, first_bold=False):
        s["shapes"].append(("table", dict(rows=[[str(c) for c in r] for r in rows], x=x, y=y, w=w, widths=widths,
                                          size=size, row=row, header=header, first_bold=first_bold)))

    def picture(self, s, path, x, y, w, h):
        iw, ih = Image.open(path).size
        k = min(w / iw, h / ih)
        s["shapes"].append(("pic", dict(path=pathlib.Path(path), x=x + (w - iw * k) / 2, y=y, w=iw * k, h=ih * k)))

    # ---- pptx ----
    def save_pptx(self, path):
        prs = Presentation()
        prs.slide_width, prs.slide_height = Inches(W), Inches(H)
        for n, sd in enumerate(self.slides, 1):
            s = prs.slides.add_slide(prs.slide_layouts[6])
            self._chrome(sd, n, lambda *a, **k: self._pptx_text(s, **self._text_args(*a, **k)))
            for kind, a in sd["shapes"]:
                if kind == "text":
                    self._pptx_text(s, **a)
                elif kind == "table":
                    self._pptx_table(s, **a)
                else:
                    s.shapes.add_picture(str(a["path"]), Inches(a["x"]), Inches(a["y"]), Inches(a["w"]), Inches(a["h"]))
            if sd["notes"]:
                s.notes_slide.notes_text_frame.text = sd["notes"]
        props = prs.core_properties
        props.title = "Image2Animation: interim"
        props.author = props.last_modified_by = "Image2Animation team"
        prs.save(path)

    @staticmethod
    def _text_args(body, x, y, w, h, size=16, color=INK, bold=False):
        return dict(paras=_paras(body, size, color, bold), x=x, y=y, w=w, h=h, fill=None, anchor="top",
                    align="left", pad=(0.1, 0.05))

    def _chrome(self, sd, n, put):
        """Kicker, title and footer, drawn the same way on every slide."""
        if sd["big"]:
            put(sd["kicker"].upper(), 0.6, 0.3, 12, 0.35, 14, ACCENT, True)
            put(sd["title"], 0.6, 0.7, 12.1, 0.9, 38, INK, True)
        else:
            if sd["kicker"]:
                put(sd["kicker"].upper(), 0.6, 0.25, 12, 0.35, 13, ACCENT, True)
            put(sd["title"], 0.6, 0.55, 12.1, 1.0, 26, INK, True)
        put(FOOT, 0.6, 7.08, 9, 0.3, 10, MUTED)
        put(str(n), 12.1, 7.08, 0.65, 0.3, 10, MUTED)

    def _pptx_text(self, s, paras, x, y, w, h, fill, anchor, align, pad):
        if fill:
            shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
            shape.adjustments[0] = 0.06
            shape.fill.solid()
            shape.fill.fore_color.rgb = _rgb(fill)
            shape.line.fill.background()
            shape.shadow.inherit = False
        else:
            shape = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        f = shape.text_frame
        f.word_wrap = True
        f.margin_left = f.margin_right = Inches(pad[0])
        f.margin_top = f.margin_bottom = Inches(pad[1])
        f.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE}[anchor]
        for i, p in enumerate(paras):
            para = f.paragraphs[0] if i == 0 else f.add_paragraph()
            al = p["align"] or align
            para.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[al]
            para.space_after = Pt(p["size"] * 0.45)
            for text, bold in ((p["lead"], True), (p["t"], p["bold"])):
                if text:
                    run = para.add_run()
                    run.text = text
                    run.font.size, run.font.bold = Pt(p["size"]), bool(bold)
                    run.font.color.rgb = _rgb(p["color"])
            if p["bullet"]:
                pPr = para._p.get_or_add_pPr()
                pPr.set("marL", "228600")
                pPr.set("indent", "-228600")
                etree.SubElement(pPr, qn("a:buChar")).set("char", "\u2022")

    def _pptx_table(self, s, rows, x, y, w, widths, size, row, header, first_bold):
        shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row * len(rows)))
        t = shape.table
        t.first_row = header
        t.horz_banding = False
        for j, share in enumerate(widths or []):
            t.columns[j].width = Emu(int(Inches(w) * share / sum(widths)))
        for i, r in enumerate(rows):
            t.rows[i].height = Inches(row)
            for j, value in enumerate(r):
                cell = t.cell(i, j)
                head = header and i == 0
                cell.fill.solid()
                cell.fill.fore_color.rgb = _rgb(HEAD if head else (SOFT if i % 2 else "FFFFFF"))
                cell.margin_left = cell.margin_right = Inches(0.1)
                cell.margin_top = cell.margin_bottom = Inches(0.045)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.text = value
                for p in cell.text_frame.paragraphs:
                    for run in p.runs:  # run level: PowerPoint ignores paragraph-level defaults
                        run.font.size = Pt(size)
                        run.font.bold = head or (first_bold and j == 0)
                        run.font.color.rgb = _rgb("FFFFFF" if head else INK)

    # ---- html / pdf ----
    def _html(self, only=None):
        css = f"""
@page {{ size: {W}in {H}in; margin: 0 }}
* {{ box-sizing: border-box }}
body {{ margin: 0; font-family: Calibri, 'Segoe UI', sans-serif; color: #{INK}; background: #888 }}
.slide {{ position: relative; width: {W}in; height: {H}in; background: #fff; overflow: hidden;
          page-break-after: always; break-after: page; margin: 0 }}
.abs {{ position: absolute }}
.t {{ overflow: visible; line-height: 1.22 }}
.t p {{ margin: 0 }}
.t p.b {{ padding-left: .25in; text-indent: -.25in }}
.t p.b:before {{ content: "\\2022"; display: inline-block; width: .25in; text-indent: 0 }}
table {{ position: absolute; border-collapse: collapse; table-layout: fixed }}
td {{ border: 1pt solid #fff; padding: .045in .1in; vertical-align: middle; line-height: 1.22; overflow-wrap: anywhere }}
img {{ position: absolute }}
@media screen {{ .slide {{ margin: 12px auto }} body.one .slide {{ margin: 0 }} }}
"""
        js = f"""
const only = new URLSearchParams(location.search).get('only');
if (only) document.body.className = 'one';
if (only) document.querySelectorAll('.slide').forEach((s, i) => s.style.display = (i + 1 == only) ? 'block' : 'none');
window.addEventListener('load', () => {{
  const out = [];
  document.querySelectorAll('.slide').forEach((s, i) => {{
    s.querySelectorAll('.t').forEach(e => {{
      if (e.scrollHeight > e.clientHeight + 2) out.push(`slide ${{i+1}}: text overflows by ${{((e.scrollHeight - e.clientHeight)/96).toFixed(2)}}in: ${{e.innerText.slice(0, 50)}}`);
    }});
    s.querySelectorAll('table').forEach(e => {{
      const b = e.getBoundingClientRect().bottom - s.getBoundingClientRect().top;
      if (b > {7.05 * 96}) out.push(`slide ${{i+1}}: table reaches ${{(b/96).toFixed(2)}}in`);
    }});
  }});
  if (new URLSearchParams(location.search).get('check') && out.length) {{
    const r = document.createElement('div'); r.className = 'slide'; r.style.padding = '0.5in';
    r.innerHTML = '<h1>OVERFLOW REPORT</h1>' + out.map(o => '<p>' + o + '</p>').join('');
    document.body.appendChild(r);
  }}
}});
"""
        parts = []
        for n, sd in enumerate(self.slides, 1):
            body = []

            def put(text, x, y, w, h, size, color, bold=False):
                body.append(self._html_text(**self._text_args(text, x, y, w, h, size, color, bold)))
            self._chrome(sd, n, put)
            for kind, a in sd["shapes"]:
                if kind == "text":
                    body.append(self._html_text(**a))
                elif kind == "table":
                    body.append(self._html_table(**a))
                else:
                    body.append(f'<img src="{a["path"].resolve().as_uri()}" style="left:{a["x"]}in;top:{a["y"]}in;'
                                f'width:{a["w"]}in;height:{a["h"]}in">')
            parts.append(f'<div class="slide">{"".join(body)}</div>')
        return f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{''.join(parts)}" \
               f"<script>{js}</script></body></html>"

    @staticmethod
    def _html_text(paras, x, y, w, h, fill, anchor, align, pad):
        style = (f"left:{x}in;top:{y}in;width:{w}in;height:{h}in;padding:{pad[1]}in {pad[0]}in;"
                 + (f"background:#{fill};border-radius:.12in;" if fill else "")
                 + ("display:flex;flex-direction:column;justify-content:center;" if anchor == "middle" else ""))
        inner = []
        for p in paras:
            st = (f"font-size:{p['size']}pt;color:#{p['color']};margin-bottom:{p['size'] * 0.45}pt;"
                  f"text-align:{p['align'] or align};" + ("font-weight:bold;" if p["bold"] else ""))
            lead = f"<b>{html.escape(p['lead'])}</b>" if p["lead"] else ""
            inner.append(f'<p class="{"b" if p["bullet"] else ""}" style="{st}">{lead}{html.escape(p["t"])}</p>')
        return f'<div class="abs t" style="{style}">{"".join(inner)}</div>'

    @staticmethod
    def _html_table(rows, x, y, w, widths, size, row, header, first_bold):
        widths = widths or [1] * len(rows[0])
        cols = "".join(f'<col style="width:{w * s / sum(widths)}in">' for s in widths)
        trs = []
        for i, r in enumerate(rows):
            head = header and i == 0
            bg = HEAD if head else (SOFT if i % 2 else "FFFFFF")
            tds = "".join(
                f'<td style="font-size:{size}pt;background:#{bg};color:#{"FFFFFF" if head else INK};'
                f'font-weight:{"bold" if head or (first_bold and j == 0) else "normal"}">{html.escape(c)}</td>'
                for j, c in enumerate(r))
            trs.append(f'<tr style="height:{row}in">{tds}</tr>')
        return f'<table style="left:{x}in;top:{y}in;width:{w}in"><colgroup>{cols}</colgroup>{"".join(trs)}</table>'

    @staticmethod
    def _browser():
        for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                  r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                  r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
            if pathlib.Path(p).exists():
                return p
        return shutil.which("msedge") or shutil.which("chrome")

    def save_pdf(self, path, workdir=None):
        """Print the deck with Edge/Chrome. Returns the overflow warnings found."""
        exe = self._browser()
        if not exe:
            print("no Edge or Chrome found: skipped the PDF")
            return []
        work = pathlib.Path(workdir or tempfile.mkdtemp())
        work.mkdir(parents=True, exist_ok=True)
        page = work / "deck.html"
        page.write_text(self._html(), encoding="utf-8")
        def flags(tag):  # a fresh profile each time: a second run on the same profile hands over and does nothing
            return [exe, "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                    f"--user-data-dir={tempfile.mkdtemp(prefix=tag)}", "--virtual-time-budget=8000"]
        target = pathlib.Path(path).resolve()
        _run_browser(flags("pdf") + [f"--print-to-pdf={target}", "--no-pdf-header-footer", page.as_uri()], target)
        # the browser's stdout is not readable on Windows, so the check prints a report page into a spare PDF
        pdftotext = shutil.which("pdftotext")
        if not pdftotext:
            return []
        spare = work / "check.pdf"
        _run_browser(flags("chk") + [f"--print-to-pdf={spare}", "--no-pdf-header-footer", page.as_uri() + "?check=1"],
                     spare)
        text = subprocess.run([pdftotext, "-layout", str(spare), "-"], capture_output=True, text=True,
                              encoding="utf-8", errors="replace").stdout
        report = text.split("OVERFLOW REPORT", 1)[1].split("\n") if "OVERFLOW REPORT" in text else []
        return [line for line in report if line.strip()]

    def preview(self, n, png, workdir):
        """Screenshot of slide n (for checking by eye)."""
        work, png = pathlib.Path(workdir), pathlib.Path(png).resolve()  # the browser does not know our folder
        work.mkdir(parents=True, exist_ok=True)
        page = work / "deck.html"
        page.write_text(self._html(), encoding="utf-8")
        _run_browser([self._browser(), "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                      f"--user-data-dir={tempfile.mkdtemp(prefix='shot')}", "--hide-scrollbars",
                      "--window-size=1280,720", "--virtual-time-budget=5000", f"--screenshot={png}",
                      page.as_uri() + f"?only={n}"], png)
