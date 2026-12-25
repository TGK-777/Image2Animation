"""Builder of the final slides, on top of deck.py.

One description of the slides, two outputs: a .pptx with a theme, real title placeholders and native charts, and the same
boxes as a web page, printed to .pdf by Edge or Chrome (this PC has no PowerPoint). Positions are in inches, 13.333 x 7.5.
"""
from __future__ import annotations

import html
import math
import pathlib
import re

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.dml import MSO_THEME_COLOR as TC
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

from deck import Deck, P, _paras, H, W  # noqa: F401  (P is used by the slides)

# The colours are those of the skeletons in our pictures: orange is the character's right, blue its left.
THEME = {"dk1": "14162B", "lt1": "FFFFFF", "dk2": "4A5068", "lt2": "F3F4F8", "accent1": "E8590C", "accent2": "2B78D8",
         "accent3": "1F9D55", "accent4": "B5298A", "accent5": "E0A800", "accent6": "8D94A8", "hlink": "2B78D8", "folHlink": "B5298A"}
INK, PAPER, MUTED, SOFT = THEME["dk1"], THEME["lt1"], THEME["dk2"], THEME["lt2"]
ORANGE, BLUE, GREEN, PINK, YELLOW, GREY = (THEME[f"accent{i}"] for i in range(1, 7))
SCHEME = {"14162B": TC.TEXT_1, "FFFFFF": TC.BACKGROUND_1, "4A5068": TC.TEXT_2, "F3F4F8": TC.BACKGROUND_2, "E8590C": TC.ACCENT_1, "2B78D8": TC.ACCENT_2,
          "1F9D55": TC.ACCENT_3, "B5298A": TC.ACCENT_4, "E0A800": TC.ACCENT_5, "8D94A8": TC.ACCENT_6}
TITLE_FONT, BODY_FONT = "Georgia", "Calibri"
TITLE = dict(x=0.6, y=0.42, w=12.13, h=0.95, size=32)
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"


def paint(color, code):
    """Theme colour when it is one of ours, so the deck can be restyled in one place."""
    if code in SCHEME:
        color.theme_color = SCHEME[code]
    else:
        color.rgb = RGBColor.from_string(code)


class FinalDeck(Deck):
    def __init__(self, name: str, foot: str):
        super().__init__()
        self.name, self.foot, self.part = name, foot, None

    def section(self, name):
        self.part = name

    def slide(self, title, notes="", dark=False, title_size=None):
        s = {"title": title, "notes": notes, "dark": dark, "shapes": [], "section": self.part, "title_size": title_size, "kicker": "", "big": False}
        self.slides.append(s)
        return s

    # ---------------------------------------------------------------- building blocks
    def text(self, s, body, x, y, w, h, size=16, color=None, bold=False, fill=None, anchor="top", align="left", pad=(0.0, 0.0)):
        color = color or (PAPER if s["dark"] and not fill else INK)
        if fill and pad == (0.0, 0.0):
            pad = (0.18, 0.12)
        s["shapes"].append(("text", dict(paras=_paras(body, size, color, bold), x=x, y=y, w=w, h=h, fill=fill, anchor=anchor, align=align, pad=pad)))

    def fact(self, s, number, words, x, y, w, h, color=ORANGE, size=40):
        """A large number with a few words under it."""
        self.text(s, [P(number, size=size, color=color, bold=True), P(words, size=15)], x, y, w, h, fill=SOFT, anchor="middle", pad=(0.22, 0.1))

    def picture(self, s, path, x, y, w, h, alt="", still=None, align="center", top=False):
        """still: the picture to print when path is a moving one."""
        iw, ih = Image.open(path).size
        k = min(w / iw, h / ih)
        dx = {"center": (w - iw * k) / 2, "left": 0, "right": w - iw * k}[align]
        s["shapes"].append(("pic", dict(path=pathlib.Path(path), still=pathlib.Path(still or path), alt=alt, x=x + dx, y=y + (0 if top else (h - ih * k) / 2), w=iw * k, h=ih * k)))

    def dot(self, s, label, x, y, color=ORANGE, d=0.42):
        s["shapes"].append(("dot", dict(label=str(label), x=x, y=y, d=d, color=color)))

    def arrow(self, s, x1, y1, x2, y2, color=GREY):
        s["shapes"].append(("arrow", dict(x1=x1, y1=y1, x2=x2, y2=y2, color=color)))

    def bars(self, s, x, y, w, h, groups, series, title, form="0.0", top=None, better=""):
        """Bars side by side. series: (name, values, colour); None = no bar."""
        s["shapes"].append(("bars", dict(x=x, y=y, w=w, h=h, groups=groups, series=series, title=title, form=form, top=top, better=better)))

    def lines(self, s, x, y, w, h, series, title, xname, yname, form="0.00"):
        """series: (name, [(x, y), ...], colour). The scale has round numbers and does not have to begin at zero."""
        low, high = (f(p[1] for _, pts, _ in series for p in pts) for f in (min, max))
        step = min((a * 10.0 ** k for k in range(-6, 6) for a in (1, 2, 5)), key=lambda d: abs((high - low) / d - 4.5))
        low, high = step * math.floor(low / step + 1e-6), step * math.ceil(high / step - 1e-6)
        s["shapes"].append(("lines", dict(x=x, y=y, w=w, h=h, series=series, title=title, xname=xname, yname=yname, form=form, low=low, high=high, step=step)))

    # ---------------------------------------------------------------- pptx
    def save_pptx(self, path):
        prs = Presentation()
        prs.slide_width, prs.slide_height = Inches(W), Inches(H)
        light, dark = self._prepare(prs)
        names = []
        for sd in self.slides:
            s = prs.slides.add_slide(dark if sd["dark"] else light)
            t = s.shapes.title
            t.text_frame.text = sd["title"]
            if sd["title_size"]:
                for r in t.text_frame.paragraphs[0].runs:
                    r.font.size = Pt(sd["title_size"])
            for kind, a in sd["shapes"]:
                getattr(self, f"_pptx_{kind}")(s, **a)
            if sd["notes"]:
                s.notes_slide.notes_text_frame.text = sd["notes"]
            names.append((sd["section"], s.slide_id))
        self._sections(prs, names)
        p = prs.core_properties
        p.title, p.subject = self.name, "Deep Generative Models (Visual), HIT"
        p.author = p.last_modified_by = "Image2Animation team"
        prs.save(path)

    def _prepare(self, prs):
        """Our colours and fonts in the theme, and two layouts: light (content) and dark (first and last slide)."""
        part = prs.slide_master.part.part_related_by(RT.THEME)
        x = etree.fromstring(part.blob)
        x.set("name", "Image2Animation")
        ns = {"a": A_NS}
        scheme = x.find(".//a:clrScheme", ns)
        scheme.set("name", "Skeleton colours")
        for k, v in THEME.items():
            e = scheme.find(f"a:{k}", ns)
            for c in list(e):
                e.remove(c)
            etree.SubElement(e, f"{{{A_NS}}}srgbClr").set("val", v)
        x.find(".//a:majorFont/a:latin", ns).set("typeface", TITLE_FONT)
        x.find(".//a:minorFont/a:latin", ns).set("typeface", BODY_FONT)
        part._blob = etree.tostring(x, xml_declaration=True, encoding="UTF-8", standalone=True)

        master = prs.slide_master
        lvl = master._element.find(".//" + qn("p:titleStyle") + "/" + qn("a:lvl1pPr"))
        lvl.set("algn", "l")
        d = lvl.find(qn("a:defRPr"))
        d.set("sz", str(TITLE["size"] * 100)), d.set("b", "1")
        layouts = list(prs.slide_layouts)
        light, dark = layouts[5], layouts[0]  # "Title Only" and "Title Slide"
        for lay in layouts:
            if lay not in (light, dark):
                prs.slide_layouts.remove(lay)
        for lay, name in ((light, "Title and content"), (dark, "Dark, opening and closing")):
            lay._element.find(qn("p:cSld")).set("name", name)
            for ph in list(lay.placeholders):
                if ph.placeholder_format.type is not None and ph.placeholder_format.idx != 0:
                    ph._element.getparent().remove(ph._element)
            t = next(p for p in lay.placeholders if p.placeholder_format.idx == 0)
            t.left, t.top, t.width, t.height = (Inches(TITLE[k]) for k in "xywh")
            b = t.text_frame._txBody.find(qn("a:bodyPr"))
            for k in ("lIns", "rIns", "tIns", "bIns"):
                b.set(k, "0")
            b.set("anchor", "ctr")
            for c in list(b):
                b.remove(c)
            etree.SubElement(b, qn("a:normAutofit"))
            self._foot(lay, dark=lay is dark)
        t = next(p for p in dark.placeholders if p.placeholder_format.idx == 0)._element
        ls = t.find(qn("p:txBody")).find(qn("a:lstStyle"))
        for c in list(ls):
            ls.remove(c)
        l1 = etree.SubElement(ls, qn("a:lvl1pPr"))
        l1.set("algn", "l")
        r = etree.SubElement(l1, qn("a:defRPr"))
        r.set("sz", "4000"), r.set("b", "1")
        etree.SubElement(etree.SubElement(r, qn("a:solidFill")), qn("a:schemeClr")).set("val", "bg1")
        dark.background.fill.solid()
        dark.background.fill.fore_color.theme_color = TC.TEXT_1
        for ph in list(master.placeholders):  # date, footer and number boxes of the default template are not used
            if ph.placeholder_format.idx in (10, 11, 12) or str(ph.placeholder_format.type).split(".")[-1].split(" ")[0] in ("DATE", "FOOTER", "SLIDE_NUMBER"):
                ph._element.getparent().remove(ph._element)
            elif ph.placeholder_format.idx == 0:
                ph.left, ph.top, ph.width, ph.height = (Inches(TITLE[k]) for k in "xywh")
            else:
                ph.left, ph.top, ph.width, ph.height = Inches(0.6), Inches(1.6), Inches(12.13), Inches(5.2)
        return light, dark

    def _foot(self, layout, dark):
        """Footer and slide number sit on the layout, never on a slide."""
        color = GREY if dark else MUTED
        tree = layout.shapes._spTree
        for i, (x, w, align, body) in enumerate(((0.6, 9.0, "l", f"<a:r><a:rPr lang='en-US' sz='1000'><a:solidFill><a:schemeClr val='{'accent6' if dark else 'tx2'}'/></a:solidFill></a:rPr><a:t>{html.escape(self.foot)}</a:t></a:r>"),
                                                 (11.73, 1.0, "r", f"<a:fld id='{{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}}' type='slidenum'><a:rPr lang='en-US' sz='1000'><a:solidFill><a:schemeClr val='{'accent6' if dark else 'tx2'}'/></a:solidFill></a:rPr><a:t>1</a:t></a:fld>"))):
            sp = etree.fromstring(
                f"<p:sp xmlns:p='http://schemas.openxmlformats.org/presentationml/2006/main' xmlns:a='{A_NS}'><p:nvSpPr><p:cNvPr id='{90 + i}' name='{'Footer text' if i == 0 else 'Slide number'}'/>"
                f"<p:cNvSpPr txBox='1'/><p:nvPr userDrawn='1'/></p:nvSpPr><p:spPr><a:xfrm><a:off x='{int(x * 914400)}' y='{int(7.06 * 914400)}'/><a:ext cx='{int(w * 914400)}' cy='{int(0.26 * 914400)}'/></a:xfrm>"
                f"<a:prstGeom prst='rect'><a:avLst/></a:prstGeom><a:noFill/></p:spPr><p:txBody><a:bodyPr wrap='square' lIns='0' tIns='0' rIns='0' bIns='0' anchor='ctr'/><a:lstStyle/>"
                f"<a:p><a:pPr algn='{align}'/>{body}</a:p></p:txBody></p:sp>")
            tree.append(sp)
        return color

    def _sections(self, prs, names):
        groups = []
        for sec, i in names:
            if not groups or groups[-1][0] != sec:
                groups.append((sec, []))
            groups[-1][1].append(i)
        if not any(s for s, _ in groups):
            return
        p14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
        import uuid
        out = [f"<p:ext xmlns:p='http://schemas.openxmlformats.org/presentationml/2006/main' uri='{{521415D9-36F7-43E2-AB2F-B90AF26B5E84}}'><p14:sectionLst xmlns:p14='{p14}'>"]
        for n, (sec, ids) in enumerate(groups):
            u = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{sec}{n}")).upper()
            out.append(f"<p14:section name='{html.escape(sec or 'Slides', quote=True)}' id='{{{u}}}'><p14:sldIdLst>" + "".join(f"<p14:sldId id='{i}'/>" for i in ids) + "</p14:sldIdLst></p14:section>")
        out.append("</p14:sectionLst></p:ext>")
        root = prs.part._element
        ext = root.find(qn("p:extLst"))
        if ext is None:
            ext = etree.SubElement(root, qn("p:extLst"))
        ext.append(etree.fromstring("".join(out)))

    def _pptx_text(self, s, paras, x, y, w, h, fill, anchor, align, pad):
        if fill:
            shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
            shape.adjustments[0] = min(0.5, 0.1 / min(w, h))
            shape.fill.solid()
            paint(shape.fill.fore_color, fill)
            shape.line.fill.background()
            shape.shadow.inherit = False
        else:
            shape = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        f = shape.text_frame
        f.word_wrap = True
        f.margin_left = f.margin_right = Inches(pad[0])
        f.margin_top = f.margin_bottom = Inches(pad[1])
        f.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM}[anchor]
        for i, p in enumerate(paras):
            para = f.paragraphs[0] if i == 0 else f.add_paragraph()
            para.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[p["align"] or align]
            para.space_after = Pt(p["size"] * 0.4) if i < len(paras) - 1 else Pt(0)
            for text, bold in ((p["lead"], True), (p["t"], p["bold"])):
                if text:
                    run = para.add_run()
                    run.text = text
                    run.font.size, run.font.bold = Pt(p["size"]), bool(bold)
                    paint(run.font.color, p["color"])
            if p["bullet"]:
                pPr = para._p.get_or_add_pPr()
                pPr.set("marL", "228600"), pPr.set("indent", "-228600")
                etree.SubElement(pPr, qn("a:buChar")).set("char", "\u2022")

    def _pptx_table(self, s, rows, x, y, w, widths, size, row, header, first_bold, marks=None):
        shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row * len(rows)))
        t = shape.table
        t.first_row, t.horz_banding = header, False
        for j, share in enumerate(widths or [1] * len(rows[0])):
            t.columns[j].width = Emu(int(Inches(w) * share / sum(widths or [1] * len(rows[0]))))
        for i, r in enumerate(rows):
            t.rows[i].height = Inches(row)
            for j, value in enumerate(r):
                cell, head = t.cell(i, j), header and i == 0
                cell.fill.solid()
                paint(cell.fill.fore_color, INK if head else (SOFT if i % 2 else PAPER))
                cell.margin_left = cell.margin_right = Inches(0.1)
                cell.margin_top = cell.margin_bottom = Inches(0.04)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.text = value
                for p in cell.text_frame.paragraphs:
                    for run in p.runs:
                        run.font.size = Pt(size)
                        run.font.bold = head or (first_bold and j == 0) or (i, j) in (marks or ())
                        paint(run.font.color, PAPER if head else ORANGE if (i, j) in (marks or ()) else INK)

    def table(self, s, rows, x, y, w, widths=None, size=14, row=0.4, header=True, first_bold=False, marks=None):
        """marks: cells (row, column) that hold the best result."""
        s["shapes"].append(("table", dict(rows=[[str(c) for c in r] for r in rows], x=x, y=y, w=w, widths=widths, size=size, row=row, header=header, first_bold=first_bold, marks=marks)))

    def _pptx_pic(self, s, path, still, alt, x, y, w, h):
        pic = s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
        pic._element.nvPicPr.cNvPr.set("descr", alt)

    def _pptx_dot(self, s, label, x, y, d, color):
        o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
        o.fill.solid()
        paint(o.fill.fore_color, color)
        o.line.fill.background()
        o.shadow.inherit = False
        f = o.text_frame
        f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0
        f.vertical_anchor, f.word_wrap = MSO_ANCHOR.MIDDLE, False
        p = f.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text, r.font.bold, r.font.size = label, True, Pt(d * 36)
        paint(r.font.color, PAPER)

    def _pptx_arrow(self, s, x1, y1, x2, y2, color):
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        c.line.width = Pt(2)
        paint(c.line.color, color)
        ln = c.line._get_or_add_ln()
        etree.SubElement(ln, qn("a:tailEnd")).set("type", "triangle")

    def _axis(self, axis, size=12):
        axis.tick_labels.font.size = Pt(size)
        paint(axis.tick_labels.font.color, MUTED)
        axis.format.line.fill.background()

    def _chart_title(self, ch, title):
        ch.has_title = True
        f = ch.chart_title.text_frame
        f.text = title
        r = f.paragraphs[0].runs[0]
        r.font.size, r.font.bold = Pt(14), True
        paint(r.font.color, INK)
        ch.chart_title.include_in_layout = False
        ch.font.name = BODY_FONT

    def _pptx_bars(self, s, x, y, w, h, groups, series, title, form, top, better):
        d = CategoryChartData(number_format=form)
        d.categories = groups
        for name, v, _ in series:
            d.add_series(name, v)
        ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), d).chart
        self._chart_title(ch, title + (f"  ({better})" if better else ""))
        ch.has_legend = len(series) > 1
        if ch.has_legend:
            ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
            ch.legend.font.size = Pt(12)
            paint(ch.legend.font.color, INK)
        va, ca = ch.value_axis, ch.category_axis
        va.visible, va.has_major_gridlines, va.minimum_scale = False, False, 0
        if top:
            va.maximum_scale = top
        self._axis(ca, 12)
        paint(ca.tick_labels.font.color, INK)
        plot = ch.plots[0]
        plot.gap_width, plot.overlap = 60, -8
        for sr, (_, _, color) in zip(plot.series, series):
            sr.format.fill.solid()
            paint(sr.format.fill.fore_color, color)
            sr.invert_if_negative = False
            dl = sr.data_labels
            dl.show_value, dl.number_format, dl.number_format_is_linked = True, form, False
            dl.position = XL_LABEL_POSITION.OUTSIDE_END
            dl.font.size, dl.font.bold = Pt(12), True
            paint(dl.font.color, INK)

    def _pptx_lines(self, s, x, y, w, h, series, title, xname, yname, form, low, high, step):
        d = XyChartData()
        for name, pts, _ in series:
            q = d.add_series(name)
            for a, b in pts:
                q.add_data_point(a, b)
        ch = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), d).chart
        self._chart_title(ch, title)
        ch.has_legend = True
        ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
        ch.legend.font.size = Pt(12)
        va, ca = ch.value_axis, ch.category_axis
        va.has_major_gridlines, ca.has_major_gridlines = True, False
        paint(va.major_gridlines.format.line.color, SOFT)
        va.tick_labels.number_format, va.tick_labels.number_format_is_linked = form, False
        va.minimum_scale, va.maximum_scale, va.major_unit = round(low, 9), round(high, 9), round(step, 9)
        ca.minimum_scale, ca.maximum_scale = 0, max(p[0] for _, pts, _ in series for p in pts)
        for ax, name in ((ca, xname), (va, yname)):
            self._axis(ax)
            ax.has_title = True
            ax.axis_title.text_frame.text = name
            r = ax.axis_title.text_frame.paragraphs[0].runs[0]
            r.font.size, r.font.bold = Pt(12), False
            paint(r.font.color, MUTED)
        for sr, (_, _, color) in zip(ch.plots[0].series, series):
            sr.format.line.width = Pt(2.5)
            paint(sr.format.line.color, color)
            sr.marker.style, sr.marker.size = XL_MARKER_STYLE.CIRCLE, 7
            sr.marker.format.fill.solid()
            paint(sr.marker.format.fill.fore_color, color)
            paint(sr.marker.format.line.color, color)
            sr.smooth = False

    # ---------------------------------------------------------------- the same slides as a web page
    def _html(self, only=None):
        css = f"""
@page {{ size: {W}in {H}in; margin: 0 }}
* {{ box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact }}
body {{ margin: 0; font-family: {BODY_FONT}, 'Segoe UI', sans-serif; color: #{INK}; background: #888 }}
.slide {{ position: relative; width: {W}in; height: {H}in; background: #fff; overflow: hidden; page-break-after: always; break-after: page }}
.slide.dark {{ background: #{INK}; color: #fff }}
.abs {{ position: absolute }} .t {{ overflow: visible; line-height: 1.2 }} .t p {{ margin: 0 }}
.title {{ font-family: {TITLE_FONT}, serif; font-weight: bold; display: flex; align-items: center; line-height: 1.12 }}
.t p.b {{ padding-left: .25in; text-indent: -.25in }} .t p.b:before {{ content: "\\2022"; display: inline-block; width: .25in; text-indent: 0 }}
table {{ position: absolute; border-collapse: collapse; table-layout: fixed }}
td {{ padding: .04in .1in; vertical-align: middle; line-height: 1.2; overflow-wrap: anywhere }}
img, svg {{ position: absolute }}
.dot {{ border-radius: 50%; color: #fff; font-weight: bold; display: flex; align-items: center; justify-content: center }}
@media screen {{ .slide {{ margin: 12px auto }} body.one .slide {{ margin: 0 }} }}"""
        js = f"""
const only = new URLSearchParams(location.search).get('only');
if (only) {{ document.body.className = 'one'; document.querySelectorAll('.slide').forEach((s, i) => s.style.display = (i + 1 == only) ? 'block' : 'none'); }}
window.addEventListener('load', () => {{
  const out = [];
  document.querySelectorAll('.slide').forEach((s, i) => {{
    const top = s.getBoundingClientRect();
    s.querySelectorAll('.t').forEach(e => {{ if (e.scrollHeight > e.clientHeight + 2) out.push(`slide ${{i+1}}: text overflows by ${{((e.scrollHeight - e.clientHeight)/96).toFixed(2)}}in: ${{e.innerText.slice(0, 60)}}`); }});
    s.querySelectorAll('table').forEach(e => {{ const b = e.getBoundingClientRect().bottom - top.top; if (b > {7.0 * 96}) out.push(`slide ${{i+1}}: table reaches ${{(b/96).toFixed(2)}}in`); }});
    const boxes = [...s.querySelectorAll('.t, table, img, svg.chart')].map(e => [e, e.getBoundingClientRect()]);
    boxes.forEach(([a, p], m) => boxes.forEach(([b, q], n) => {{ if (m < n) {{
      const ox = Math.min(p.right, q.right) - Math.max(p.left, q.left), oy = Math.min(p.bottom, q.bottom) - Math.max(p.top, q.top);
      if (ox > 6 && oy > 6 && !a.dataset.over && !b.dataset.over) out.push(`slide ${{i+1}}: boxes overlap by ${{(ox/96).toFixed(2)}} x ${{(oy/96).toFixed(2)}}in: ${{(a.innerText||a.tagName).slice(0, 30)}} / ${{(b.innerText||b.tagName).slice(0, 30)}}`); }} }}));
  }});
  document.title = 'REPORT ' + JSON.stringify(out);
  if (new URLSearchParams(location.search).get('check')) {{ const r = document.createElement('pre'); r.id = 'report'; r.textContent = 'REPORT ' + JSON.stringify(out) + ' END'; document.body.appendChild(r); }}
}});"""
        parts = []
        for n, sd in enumerate(self.slides, 1):
            size = sd["title_size"] or (40 if sd["dark"] else TITLE["size"])
            body = [f'<div class="abs t title" style="left:{TITLE["x"]}in;top:{TITLE["y"]}in;width:{TITLE["w"]}in;height:{TITLE["h"]}in;font-size:{size}pt">{html.escape(sd["title"])}</div>']
            c = GREY if sd["dark"] else MUTED
            body.append(f'<div class="abs" style="left:.6in;top:7.06in;font-size:10pt;color:#{c}">{html.escape(self.foot)}</div><div class="abs" style="right:.6in;top:7.06in;font-size:10pt;color:#{c}">{n}</div>')
            for kind, a in sd["shapes"]:
                body.append(getattr(self, f"_html_{kind}")(**a))
            parts.append(f'<div class="slide{" dark" if sd["dark"] else ""}">{"".join(body)}</div>')
        return f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{''.join(parts)}<script>{js}</script></body></html>"

    @staticmethod
    def _html_text(paras, x, y, w, h, fill, anchor, align, pad):
        style = (f"left:{x}in;top:{y}in;width:{w}in;height:{h}in;padding:{pad[1]}in {pad[0]}in;" + (f"background:#{fill};border-radius:.1in;" if fill else "")
                 + {"middle": "display:flex;flex-direction:column;justify-content:center;", "bottom": "display:flex;flex-direction:column;justify-content:flex-end;"}.get(anchor, ""))
        inner = []
        for i, p in enumerate(paras):
            gap = p["size"] * 0.4 if i < len(paras) - 1 else 0
            st = f"font-size:{p['size']}pt;color:#{p['color']};margin-bottom:{gap}pt;text-align:{p['align'] or align};" + ("font-weight:bold;" if p["bold"] else "")
            lead = f"<b>{html.escape(p['lead'])}</b>" if p["lead"] else ""
            inner.append(f'<p class="{"b" if p["bullet"] else ""}" style="{st}">{lead}{html.escape(p["t"])}</p>')
        return f'<div class="abs t" style="{style}">{"".join(inner)}</div>'

    @staticmethod
    def _html_table(rows, x, y, w, widths, size, row, header, first_bold, marks=None):
        widths = widths or [1] * len(rows[0])
        cols = "".join(f'<col style="width:{w * k / sum(widths)}in">' for k in widths)
        trs = []
        for i, r in enumerate(rows):
            head = header and i == 0
            tds = "".join(f'<td style="font-size:{size}pt;background:#{INK if head else (SOFT if i % 2 else PAPER)};color:#{PAPER if head else ORANGE if (i, j) in (marks or ()) else INK};'
                          f'font-weight:{"bold" if head or (first_bold and j == 0) or (i, j) in (marks or ()) else "normal"}">{html.escape(c)}</td>' for j, c in enumerate(r))
            trs.append(f'<tr style="height:{row}in">{tds}</tr>')
        return f'<table style="left:{x}in;top:{y}in;width:{w}in"><colgroup>{cols}</colgroup>{"".join(trs)}</table>'

    @staticmethod
    def _html_pic(path, still, alt, x, y, w, h):
        return f'<img src="{still.resolve().as_uri()}" alt="{html.escape(alt, quote=True)}" style="left:{x}in;top:{y}in;width:{w}in;height:{h}in">'

    @staticmethod
    def _html_dot(label, x, y, d, color):
        return f'<div class="abs dot" style="left:{x}in;top:{y}in;width:{d}in;height:{d}in;background:#{color};font-size:{d * 36}pt">{html.escape(label)}</div>'

    @staticmethod
    def _html_arrow(x1, y1, x2, y2, color):
        a = math.atan2(y2 - y1, x2 - x1)
        tip = " ".join(f"{(x2 - 0.13 * math.cos(a + t)) * 96:.1f},{(y2 - 0.13 * math.sin(a + t)) * 96:.1f}" for t in (0.45, -0.45))
        return (f'<svg style="left:0;top:0;pointer-events:none" width="{W * 96}" height="{H * 96}"><line x1="{x1 * 96}" y1="{y1 * 96}" x2="{(x2 - 0.08 * math.cos(a)) * 96}" y2="{(y2 - 0.08 * math.sin(a)) * 96}" '
                f'stroke="#{color}" stroke-width="2.7"/><polygon points="{x2 * 96:.1f},{y2 * 96:.1f} {tip}" fill="#{color}"/></svg>')

    @staticmethod
    def _form(v, form):
        if form.endswith("%"):
            return f"{100 * v:.{len(form.split('.')[1]) - 1 if '.' in form else 0}f}%"
        return f"{v:.{len(form.split('.')[1]) if '.' in form else 0}f}"

    def _html_bars(self, x, y, w, h, groups, series, title, form, top, better):
        px, py, head = w * 96, h * 96, 34
        rows, used = [[]], 0
        for n, _, c in series:  # the names under the chart, in as many rows as they need
            if used + 26 + 7.4 * len(n) > px - 8:
                rows, used = rows + [[]], 0
            rows[-1].append((n, c))
            used += 26 + 7.4 * len(n)
        foot = 36 + 22 * len(rows) if len(series) > 1 else 30
        hi = top or 1.12 * max(v for _, vs, _ in series for v in vs if v is not None)
        gw = px / len(groups)
        bw = gw / (len(series) + 0.55)  # the same widths as in PowerPoint
        o = [f'<text x="{px / 2}" y="20" text-anchor="middle" font-size="14pt" font-weight="bold" fill="#{INK}">{html.escape(title + (f"  ({better})" if better else ""))}</text>']
        for i, g in enumerate(groups):
            for j, (_, vs, c) in enumerate(series):
                if vs[i] is None:
                    continue
                bh = (py - head - foot - 18) * vs[i] / hi
                bx, by = gw * i + bw * (j + 0.275), py - foot - bh
                o.append(f'<rect x="{bx + 1.5:.1f}" y="{by:.1f}" width="{bw - 3:.1f}" height="{bh:.1f}" fill="#{c}"/><text x="{bx + bw / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" font-size="12pt" font-weight="bold" fill="#{INK}">{self._form(vs[i], form)}</text>')
            o.append(f'<text x="{gw * (i + .5):.1f}" y="{py - foot + 19}" text-anchor="middle" font-size="12pt" fill="#{INK}">{html.escape(g)}</text>')
        for i, r in enumerate(rows if len(series) > 1 else []):
            at, y0 = (px - sum(26 + 7.4 * len(n) for n, _ in r)) / 2, py - 6 - 22 * (len(rows) - 1 - i)
            for n, c in r:
                o.append(f'<rect x="{at:.1f}" y="{y0 - 11}" width="11" height="11" fill="#{c}"/><text x="{at + 16:.1f}" y="{y0}" font-size="12pt" fill="#{INK}">{html.escape(n)}</text>')
                at += 26 + 7.4 * len(n)
        return f'<svg class="chart" style="left:{x}in;top:{y}in;font-family:{BODY_FONT}" width="{px}" height="{py}">{"".join(o)}</svg>'

    def _html_lines(self, x, y, w, h, series, title, xname, yname, form, low, high, step):
        px, py, l, r, t, b = w * 96, h * 96, 66, 32, 34, 72
        lo, hi, xm = low, high, max(p[0] for _, q, _ in series for p in q)
        X = lambda v: l + (px - l - r) * v / xm
        Y = lambda v: t + (py - t - b) * (hi - v) / (hi - lo)
        o = [f'<text x="{px / 2}" y="20" text-anchor="middle" font-size="14pt" font-weight="bold" fill="#{INK}">{html.escape(title)}</text>']
        for v in (lo + step * i for i in range(round((hi - lo) / step) + 1)):
            o.append(f'<line x1="{l}" x2="{px - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#DDE0E8"/><text x="{l - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="12pt" fill="#{MUTED}">{self._form(v, form)}</text>')
        for v in sorted({p[0] for _, q, _ in series for p in q}):
            if v % 1000 == 0 or v == xm:
                o.append(f'<text x="{X(v):.1f}" y="{py - b + 19}" text-anchor="middle" font-size="12pt" fill="#{MUTED}">{v:,.0f}</text>')
        o.append(f'<text x="{(l + px - r) / 2}" y="{py - 32}" text-anchor="middle" font-size="12pt" fill="#{MUTED}">{html.escape(xname)}</text>')
        o.append(f'<text transform="translate(15 {(t + py - b) / 2}) rotate(-90)" text-anchor="middle" font-size="12pt" fill="#{MUTED}">{html.escape(yname)}</text>')
        at = (px - sum(40 + 7.4 * len(n) for n, _, _ in series)) / 2
        for n, q, c in series:
            o.append(f'<polyline fill="none" stroke="#{c}" stroke-width="3" points="{" ".join(f"{X(a):.1f},{Y(v):.1f}" for a, v in q)}"/>' + "".join(f'<circle cx="{X(a):.1f}" cy="{Y(v):.1f}" r="4.5" fill="#{c}"/>' for a, v in q))
            o.append(f'<line x1="{at:.1f}" x2="{at + 20:.1f}" y1="{py - 10}" y2="{py - 10}" stroke="#{c}" stroke-width="3"/><text x="{at + 26:.1f}" y="{py - 5}" font-size="12pt" fill="#{INK}">{html.escape(n)}</text>')
            at += 40 + 7.4 * len(n)
        return f'<svg class="chart" style="left:{x}in;top:{y}in;font-family:{BODY_FONT}" width="{px}" height="{py}">{"".join(o)}</svg>'

    # ---------------------------------------------------------------- checks
    def report(self, workdir) -> list:
        """Text that does not fit and boxes that overlap, measured by the browser."""
        import subprocess
        import tempfile
        work = pathlib.Path(workdir)
        work.mkdir(parents=True, exist_ok=True)
        page, out = work / "deck.html", work / "dom.html"
        page.write_text(self._html(), encoding="utf-8")
        with open(out, "w", encoding="utf-8", errors="replace") as f:
            subprocess.run([self._browser(), "--headless=new", "--disable-gpu", "--allow-file-access-from-files", f"--user-data-dir={tempfile.mkdtemp(prefix='chk')}",
                            "--virtual-time-budget=8000", "--dump-dom", page.as_uri() + "?check=1"], stdout=f, stderr=subprocess.DEVNULL, timeout=180)
        import json
        m = re.search(r'<pre id="report">REPORT (.*?) END</pre>', out.read_text(encoding="utf-8", errors="replace"), re.S)
        return ["the browser gave no report"] if not m else json.loads(html.unescape(m.group(1)))
