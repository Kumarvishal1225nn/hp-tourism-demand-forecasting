"""Shared ReportLab styles/helpers for the trend report and the interview guide."""
from pathlib import Path

from matplotlib import get_data_path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, Preformatted, Table, TableStyle

F = Path(get_data_path()) / "fonts" / "ttf"
for n, f in [("DV", "DejaVuSans.ttf"), ("DVB", "DejaVuSans-Bold.ttf"), ("DVI", "DejaVuSans-Oblique.ttf"), ("DVM", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(n, str(F / f)))
registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVB")
NAVY, GREY, LIGHT = colors.HexColor("#1F3864"), colors.HexColor("#666666"), colors.HexColor("#eef3fb")
W = A4[0] - 36 * mm
S = {
    "title": ParagraphStyle("t", fontName="DVB", fontSize=24, leading=30, textColor=NAVY),
    "sub": ParagraphStyle("s", fontName="DV", fontSize=12, leading=17, textColor=GREY),
    "h1": ParagraphStyle("h1", fontName="DVB", fontSize=16, leading=21, textColor=NAVY, spaceBefore=4, spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName="DVB", fontSize=12, leading=16, textColor=NAVY, spaceBefore=10, spaceAfter=4),
    "h3": ParagraphStyle("h3", fontName="DVB", fontSize=10.5, leading=14, spaceBefore=6, spaceAfter=2),
    "p": ParagraphStyle("p", fontName="DV", fontSize=9.6, leading=13.6, spaceAfter=5),
    "b": ParagraphStyle("b", fontName="DV", fontSize=9.6, leading=13.4, leftIndent=12, bulletIndent=2, spaceAfter=2),
    "cell": ParagraphStyle("c", fontName="DV", fontSize=8, leading=10),
    "cellb": ParagraphStyle("cb", fontName="DVB", fontSize=8, leading=10, textColor=colors.white),
    "code": ParagraphStyle("code", fontName="DVM", fontSize=7.4, leading=9.4, leftIndent=2),
    "q": ParagraphStyle("q", fontName="DVB", fontSize=9.8, leading=13.5, textColor=NAVY, spaceBefore=7, spaceAfter=2),
    "box": ParagraphStyle("box", fontName="DV", fontSize=9.6, leading=13.6, backColor=LIGHT, borderPadding=7,
                          leftIndent=6, rightIndent=6, spaceBefore=4, spaceAfter=10),
    "cap": ParagraphStyle("cap", fontName="DVI", fontSize=8, leading=10, textColor=GREY, alignment=TA_CENTER, spaceAfter=8),
}
P = lambda t, s="p": Paragraph(t, S[s])
H1, H2, H3 = (lambda t: P(t, "h1")), (lambda t: P(t, "h2")), (lambda t: P(t, "h3"))
box = lambda t: P(t, "box")
bullets = lambda items: [Paragraph(i, S["b"], bulletText="•") for i in items]


def code(t):
    return Table([[Preformatted(t.strip("\n"), S["code"], maxLineLength=104, newLineChars="      ")]], colWidths=[W],
                 style=[("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f4f4f4")), ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)])


def table(header, rows, widths, font=8):
    cs = ParagraphStyle("x", parent=S["cell"], fontSize=font, leading=font + 2.2)
    data = [[Paragraph(str(h), S["cellb"]) for h in header]] + [[Paragraph(str(c), cs) for c in r] for r in rows]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")), ("TOPPADDING", (0, 0), (-1, -1), 3),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    st += [("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f7f9fc")) for i in range(2, len(data), 2)]
    t.setStyle(TableStyle(st))
    return t


def img(path, width=1.0, cap=None):
    iw, ih = ImageReader(str(path)).getSize()
    out = [Image(str(path), width=W * width, height=W * width * ih / iw)]
    return out + ([P(cap, "cap")] if cap else [])


def qa(pairs):
    return [KeepTogether([P("Q. " + q, "q"), P(a)]) for q, a in pairs]


def flat(xs):
    for x in xs:
        if isinstance(x, (list, tuple)):
            yield from flat(x)
        else:
            yield x


def footer_fn(text):
    def footer(c, d):
        c.saveState(); c.setFont("DV", 7.5); c.setFillColor(GREY)
        c.drawString(18 * mm, 10 * mm, text)
        c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {d.page}"); c.restoreState()
    return footer
