"""Build the midpoint-review deck as a .pptx, to be imported into Google Slides.

    .venv/bin/python presentation/make_figures.py   # the charts, from experiments.csv and oof/
    .venv/bin/python presentation/build_deck.py     # writes presentation/build/name_that_llm_midpoint.pptx

The deck that is presented lives in Google Slides; this script is how it was
made and how it can be remade. In Google Slides: File > Import slides > Upload,
pick the .pptx, select every slide, keep the original theme.

The fonts (Space Grotesk, Inter, JetBrains Mono) are Google Fonts: Google
Slides has them, a laptop usually does not, so judge the look there.

The numbers that may still change before the review are read from numbers.tex
(the Hebrew script reads the same file). Every other number is copied from
README.md and experiments.csv.

Text markup used below: **bold**, `code`, {up:0.496} (a gain), {down:0.355}
(a loss), {muted:small grey text}.
"""

import math
import re
import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
OUT = HERE / "build" / "name_that_llm_midpoint.pptx"

# Light slides: ink on white, one violet accent, soft violet cards. Dark slides open and close the deck.
INK, MUTED, ACCENT, WARM = "17152B", "6B6A7B", "6D28D9", "E0531F"
SOFT, LINE, WHITE = "F4F1FE", "E2DEF0", "FFFFFF"
DARK, DARK_CARD, LILAC, DARK_MUTED, DARK_LINE = "1B1740", "2A2560", "C9BEFF", "A29DC9", "3A3477"
HEAD, FONT, MONO = "Space Grotesk", "Inter", "JetBrains Mono"
W, H = 13.333, 7.5          # a 16:9 slide, in inches
LEFT, RIGHT = 0.7, 12.63    # the content area
TOP = 1.95                  # where the content starts, under the title
MODELS = {
    "OpenAI": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "Google": ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "Anthropic": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    "Qwen": ["qwen3.8-max"],
    "ZAI": ["glm-5.3", "glm-5.3-flash"],
    "Moonshot AI": ["kimi-k3"],
}


# ---------------------------------------------------------------- numbers.tex
def read_numbers(path=HERE / "numbers.tex"):
    """{name: value} for every \\newcommand{\\Name}{value}, and {name: bool} for every \\Nametrue/false."""
    text = "\n".join(line.split("%")[0] for line in path.read_text(encoding="utf-8").splitlines())
    numbers = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", text))
    for name in re.findall(r"\\newif\\if(\w+)", text):
        numbers[name] = bool(re.search(rf"\\{name}true\b", text))
    return numbers


N = read_numbers()
BEST_PUBLIC, BEST_LOCAL, PENDING_LOCAL = N["BestPublic"], N["BestLocal"], N["PendingLocal"]
PENDING_PUBLIC = N["PendingPublic"] if N["PendingScored"] else None
HOST_ROUND = f"({N['HostRoundLocal']} locally)" if N["HostRoundDone"] else "(running)"


# ---------------------------------------------------------------- text
TOKEN = re.compile(r"\*\*(.+?)\*\*|`(.+?)`|\{(up|down|muted):(.+?)\}")


def plain(text):
    """The text without its markup, to estimate how much room it needs."""
    return TOKEN.sub(lambda m: next(g for g in (m.group(1), m.group(2), m.group(4)) if g), text)


def add_runs(paragraph, text, size, color=INK, bold=False, font=FONT, muted=MUTED):
    """Write `text` into the paragraph, turning the markup into formatted runs."""
    position = 0
    for match in TOKEN.finditer(text):
        if match.start() > position:
            run(paragraph, text[position:match.start()], size, color, bold, font)
        strong, code, kind, marked = match.groups()
        if strong:
            run(paragraph, strong, size, color, True, font)
        elif code:
            run(paragraph, code, size * 0.9, color, bold, MONO)
        elif kind == "muted":
            run(paragraph, marked, size * 0.9, muted, False, font)
        else:
            run(paragraph, marked, size, ACCENT if kind == "up" else WARM, True, font)
        position = match.end()
    if position < len(text):
        run(paragraph, text[position:], size, color, bold, font)


def run(paragraph, text, size, color, bold, font=FONT, spacing=0):
    r = paragraph.add_run()
    r.text = text
    r.font.size, r.font.bold, r.font.name = Pt(size), bold, font
    r.font.color.rgb = RGBColor.from_string(color)
    if spacing:
        r._r.get_or_add_rPr().set("spc", str(spacing))  # letter spacing, in hundredths of a point
    return r


def frame(shape, margin=0.0, anchor=MSO_ANCHOR.TOP, wrap=True):
    tf = shape.text_frame
    tf.word_wrap = wrap
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(margin)
    return tf


def text(slide, x, y, w, h, lines, size=17, color=INK, bold=False, align=PP_ALIGN.LEFT, gap=0,
         anchor=MSO_ANCHOR.TOP, font=FONT, muted=MUTED):  # fmt: skip
    """A text box; `lines` is one string or a list of paragraphs."""
    tf = frame(slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)), anchor=anchor)
    for i, line in enumerate([lines] if isinstance(lines, str) else lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(gap)
        add_runs(p, line, size, color, bold, font, muted)
    return tf


def label(slide, x, y, w, words, color=MUTED, size=11):
    """A small spaced-out heading in capitals."""
    tf = frame(slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(0.3)))
    run(tf.paragraphs[0], words.upper(), size, color, True, FONT, spacing=120)


def bullets(slide, x, y, w, h, items, size=17, gap=9):
    """A bulleted list with a hanging indent (real bullets, so Google Slides keeps them)."""
    tf = frame(slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)))
    indent = int(Inches(0.27))
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(indent))
        pPr.set("indent", str(-indent))
        colour = etree.SubElement(pPr, qn("a:buClr"))
        etree.SubElement(colour, qn("a:srgbClr")).set("val", ACCENT)
        etree.SubElement(pPr, qn("a:buFont")).set("typeface", FONT)
        etree.SubElement(pPr, qn("a:buChar")).set("char", "•")
        add_runs(p, item, size)


# ---------------------------------------------------------------- shapes
def rounded(slide, x, y, w, h, fill, radius=0.12, line=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = min(radius / min(w, h), 0.5)
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(fill)
    if line:
        shape.line.color.rgb = RGBColor.from_string(line)
        shape.line.width = Pt(1)
    else:
        shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def card(slide, x, y, w, h, fill=SOFT):
    """An empty tinted panel that other things are placed on."""
    return rounded(slide, x, y, w, h, fill)


def box(slide, x, y, w, h, lines, size=14, fill=SOFT, color=INK, align=PP_ALIGN.CENTER, margin=0.08, gap=0,
        muted=MUTED):  # fmt: skip
    """A rounded panel with text in it."""
    tf = frame(rounded(slide, x, y, w, h, fill), margin, MSO_ANCHOR.MIDDLE)
    for i, item in enumerate([lines] if isinstance(lines, str) else lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(gap)
        add_runs(p, item, size, color, muted=muted)


def chip_width(words, size, mono):
    return len(words) * size * (0.61 if mono else 0.56) / 72 + 0.32


def chip(slide, x, y, words, size=11, fill=SOFT, color=ACCENT, mono=True, h=0.36, bold=False, line=None, w=None):
    """A pill with a short name in it; returns its width."""
    w = w or chip_width(words, size, mono)
    tf = frame(rounded(slide, x, y, w, h, fill, radius=h / 2, line=line), 0.0, MSO_ANCHOR.MIDDLE, wrap=False)
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    run(tf.paragraphs[0], words, size, color, bold, MONO if mono else FONT)
    return w


def chips(slide, x, y, w, names, gap=0.12, row_gap=0.12, h=0.36, **style):
    """Pills flowing left to right and wrapping at width w; returns the y under the last row."""
    cx, cy = x, y
    for item in names:
        words, own = (item, {}) if isinstance(item, str) else item
        look = {**style, **own}
        width = chip_width(words, look.get("size", 11), look.get("mono", True))
        if cx > x and cx + width > x + w + 0.01:
            cx, cy = x, cy + h + row_gap
        chip(slide, cx, cy, words, h=h, **look)
        cx += width + gap
    return cy + h


def arrow(slide, x1, y1, x2, y2, color=MUTED):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = RGBColor.from_string(color)
    line.line.width = Pt(1.25)
    ln = line.line._get_or_add_ln()
    etree.SubElement(ln, qn("a:tailEnd")).set("type", "triangle")


def picture(slide, name, x, y, w):
    return slide.shapes.add_picture(str(FIGURES / name), Inches(x), Inches(y), width=Inches(w))


def stat(slide, x, y, w, value, caption, color=ACCENT, size=40, caption_size=12.5):
    """A large number with a line of small text under it."""
    text(slide, x, y, w, size / 72 * 1.25, value, size=size, color=color, bold=True, font=HEAD)
    text(slide, x, y + size / 72 * 1.3, w, 0.5, caption, size=caption_size, color=MUTED)


def steps(slide, x, y, w, items, size=15, gap=0.16, color=INK):
    """A numbered list: each number in a filled circle. Returns the y under the last step."""
    per_line = (w - 0.55) / (size * 0.52 / 72)
    for i, item in enumerate(items, start=1):
        lines = math.ceil(len(plain(item)) / per_line)
        height = max(lines * size * 1.22 / 72, 0.36)
        dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.36), Inches(0.36))
        dot.fill.solid()
        dot.fill.fore_color.rgb = RGBColor.from_string(ACCENT)
        dot.line.fill.background()
        dot.shadow.inherit = False
        tf = frame(dot, 0.0, MSO_ANCHOR.MIDDLE, wrap=False)
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        run(tf.paragraphs[0], str(i), 12, WHITE, True, HEAD)
        text(slide, x + 0.55, y + 0.03, w - 0.55, height, item, size=size, color=color)
        y += height + gap
    return y - gap


# ---------------------------------------------------------------- tables
def table(slide, x, y, widths, rows, size=14, row_h=0.42, head_h=0.34, align=None, ink=INK, muted=MUTED,
          line=LINE, head_size=11):  # fmt: skip
    """A quiet table: a small grey header, hairlines between rows, no fills. Returns the y under it."""
    n_rows, n_cols = len(rows), len(widths)
    height = head_h + row_h * (n_rows - 1)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(sum(widths)), Inches(height))
    tbl = shape.table
    tblPr = tbl._tbl.tblPr
    for flag in ("firstRow", "bandRow"):
        tblPr.set(flag, "0")
    for child in list(tblPr):
        tblPr.remove(child)
    etree.SubElement(tblPr, qn("a:tableStyleId")).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # no style, no grid
    align = align or ["l"] + ["c"] * (n_cols - 1)
    for c, width in enumerate(widths):
        tbl.columns[c].width = Inches(width)
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(head_h if r == 0 else row_h)
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if align[c] == "l" else PP_ALIGN.CENTER
            if r == 0:
                add_runs(p, value, head_size, muted, True, muted=muted)
            else:
                add_runs(p, value, size, ink, muted=muted)
            hairline(cell, line if r < n_rows - 1 else None)
    return y + height


def hairline(cell, color):
    """One thin rule under the cell, or none."""
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        ln = etree.SubElement(tcPr, qn(tag))
        if tag == "a:lnB" and color:
            ln.set("w", str(int(Pt(0.75))))
            fill = etree.SubElement(ln, qn("a:solidFill"))
            etree.SubElement(fill, qn("a:srgbClr")).set("val", color)
        else:
            etree.SubElement(ln, qn("a:noFill"))
    etree.SubElement(tcPr, qn("a:noFill"))


def table_card(slide, x, y, w, widths, rows, title=None, note=None, note_h=0.7, **options):
    """A table on a tinted panel, with an optional heading above and a note below. Returns the panel's bottom."""
    pad = (w - sum(widths)) / 2
    top = y + (0.52 if title else 0.14)
    if title:
        box_h = 0.3
    bottom = top + options.get("head_h", 0.34) + options.get("row_h", 0.42) * (len(rows) - 1)
    end = bottom + 0.14 + (note_h if note else 0)
    card(slide, x, y, w, end - y)
    if title:
        text(slide, x + pad + 0.06, y + 0.17, w - 2 * pad, box_h, title, size=13, bold=True)
    table(slide, x + pad, top, widths, rows, **options)
    if note:
        text(slide, x + pad + 0.06, bottom + 0.12, w - 2 * pad - 0.12, note_h, note, size=12, color=MUTED)
    return end


# ---------------------------------------------------------------- slide parts
def new_slide(prs, number, kicker, title, dark=False):
    """A blank slide with the section name and the title. No footer and no speaker notes."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor.from_string(DARK if dark else WHITE)
    if kicker:
        tf = frame(slide.shapes.add_textbox(Inches(LEFT), Inches(0.52), Inches(8), Inches(0.3)))
        run(tf.paragraphs[0], f"{number:02d}", 12, DARK_MUTED if dark else MUTED, True, FONT, spacing=120)
        run(tf.paragraphs[0], f"   {kicker.upper()}", 12, LILAC if dark else ACCENT, True, FONT, spacing=120)
        text(slide, LEFT, 0.84, RIGHT - LEFT, 0.8, title, size=34, bold=True, font=HEAD, color=WHITE if dark else INK)
    return slide


def demo(slide, command, y):
    """The terminal strip that marks a live demo."""
    card(slide, LEFT, y, RIGHT - LEFT, 0.76, DARK)
    chip(slide, LEFT + 0.24, y + 0.21, "LIVE DEMO", size=10.5, fill=LILAC, color=DARK, mono=False, h=0.34, bold=True,
         w=1.25)  # fmt: skip
    text(slide, LEFT + 1.75, y, 9.5, 0.76, f"`$ {command}`", size=17, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)


# ---------------------------------------------------------------- the 14 slides
SLIDES = []  # (kicker, title, time, function, dark)


def slide(kicker, title, minutes, dark=False):
    def register(function):
        SLIDES.append((kicker, title, minutes, function, dark))
        return function

    return register


@slide("", "Name That LLM", "0:20", dark=True)
def title_slide(s):
    label(s, LEFT, 1.6, 7, "Midpoint review · 13 January 2027", color=LILAC, size=12)
    text(s, LEFT, 2.0, 7.3, 1.1, "Name That LLM", size=60, bold=True, font=HEAD, color=WHITE)
    text(s, LEFT, 3.2, 6.4, 1.0, "Which of 18 language models wrote this passage?", size=24, color=LILAC)
    text(s, LEFT, 4.85, 7, 0.4, N["Team"], size=20, bold=True, color=WHITE)
    text(s, LEFT, 5.3, 7, 0.7, [
        "Workshop in Machine Learning and Data Analysis (0368-3548)",
        "Tel Aviv University · competitive track · Kaggle",
    ], size=14, color=DARK_MUTED, gap=3)  # fmt: skip
    text(s, LEFT, 6.35, 7, 0.3, "`github.com/Dana-Lev/name-that-llm`", size=13, color=DARK_MUTED)
    names = [m for group in zip(*[MODELS[c] + [None] * 5 for c in MODELS]) for m in group if m]  # companies mixed
    marked = "claude-sonnet-5"
    chips(s, 8.15, 1.65, 4.48, [
        (m, {"fill": LILAC, "color": DARK, "bold": True} if m == marked else {}) for m in names
    ], size=12, fill=DARK_CARD, color=LILAC, h=0.4, row_gap=0.15)  # fmt: skip


@slide("The challenge", "Who wrote this?", "1:00")
def challenge(s):
    text(s, LEFT, 1.9, 6.2, 0.3, "Two answers to the same prompt, from `train.csv`", size=13, color=MUTED)
    quotes = [
        ("“A poem's soul lives in sound, rhythm, and ambiguity—qualities no dictionary preserves. Translators "
         "must abandon literal fidelity to resurrect meaning in a new tongue, choosing music over precision. This "
         "necessary betrayal isn't failure but re-creation: fidelity to spirit demands infidelity to letter.”",
         "claude-sonnet-5"),
        ("“Literary translation survives by a faithful infidelity: to carry a poem’s pulse, music, and emotional "
         "weather into another language, the translator must loosen literal meanings and remake rhythms. Exact "
         "words preserve the body, but sometimes only betrayal allows the soul to breathe again.”",
         "gpt-5.6-sol"),
    ]  # fmt: skip
    for i, (quote, model) in enumerate(quotes):
        y = 2.3 + i * 2.35
        card(s, LEFT, y, 6.2, 2.15)
        text(s, LEFT + 0.25, y + 0.2, 5.7, 1.4, quote, size=13)
        chip(s, LEFT + 0.25, y + 1.62, model, fill=ACCENT, color=WHITE)
    x, tile = 7.3, 1.64
    for i, (value, caption) in enumerate([("18", "models"), ("6", "companies"), ("0.056", "random guess")]):
        card(s, x + i * (tile + 0.205), 1.9, tile, 1.15)
        stat(s, x + i * (tile + 0.205) + 0.2, 1.98, tile - 0.3, value, caption, size=26, color=ACCENT if i < 2 else INK)
    text(s, x, 3.22, 5.33, 0.5, "Metric: **balanced accuracy**, the average recall over the 18 models", size=13)
    short = {"Anthropic": "claude-fable-5, claude-opus-4-6, opus-4-8, opus-5, claude-sonnet-5"}  # keeps the row to two lines
    table(s, x, 3.82, [1.4, 3.93], [
        ["Company", "Models"],
        *[[company, short.get(company, ", ".join(models))] for company, models in MODELS.items()],
    ], size=12, row_h=0.46, align=["l", "l"])  # fmt: skip


@slide("The data", "2,699 short passages, 150 prompts", "1:00")
def data(s):
    tiles = [
        ("2,699", "passages in `train.csv`"),
        ("150", "prompts, 17 to 18 answers each"),
        ("115", "words per passage on average"),
        ("≈ 4,000", "hidden test passages, on new prompts"),
    ]
    width = (RIGHT - LEFT - 0.6) / 4
    for i, (value, caption) in enumerate(tiles):
        x = LEFT + i * (width + 0.2)
        card(s, x, 1.9, width, 1.4)
        stat(s, x + 0.22, 2.03, width - 0.4, value, caption, size=34, color=ACCENT if i < 3 else INK)
    bullets(s, LEFT, 3.75, 5.6, 3.0, [
        "Each model answers each prompt **once**",
        "Columns: `id`, `prompt_id`, `text`, `model`. The prompt itself is not given",
        "The test has **new prompts**, and no `prompt_id`",
        "All answers to a prompt share its topic, so only **style** tells the author",
    ], size=18, gap=11)  # fmt: skip
    picture(s, "lengths.png", 6.75, 3.55, 5.88)


@slide("The environment", "One loop for every experiment", "1:15")
def environment(s):
    xs, bw, bh, y1, y2 = [0.7, 3.78, 6.86, 9.94], 2.69, 1.0, 1.95, 3.35
    top = [
        ["**Model registry**", "`src/models/__init__.py`", "{muted:every model has a name}"],
        ["**Cross-validation**", "`src/train.py`", "5 folds, split by prompt"],
        ["**Saved predictions**", "`oof/*.npy`", "{muted:18 probabilities per passage}"],
        ["**Experiment log**", "`experiments.csv`", f"{{muted:{N['NumExperiments']} rows so far}}"],
    ]
    for i, lines in enumerate(top):
        box(s, xs[i], y1, bw, bh, lines, size=13, fill=ACCENT if i == 1 else SOFT, color=WHITE if i == 1 else INK)
        if i:
            arrow(s, xs[i - 1] + bw, y1 + bh / 2, xs[i], y1 + bh / 2)
    box(s, xs[0], y2, bw, bh, ["**Notebook builder**", "`src/build_notebook.py`"], size=13)
    box(s, xs[1], y2, xs[2] + bw - xs[1], bh, ["**Kaggle GPU**  (2 × T4, internet off)",
        "{muted:trains the neural models and runs the submissions}"], size=13)  # fmt: skip
    box(s, xs[3], y2, bw, bh, ["**Public leaderboard**", f"{{muted:{N['NumSubmissions']} scored submissions}}"],
        size=13)  # fmt: skip
    arrow(s, xs[0] + bw / 2, y1 + bh, xs[0] + bw / 2, y2)             # registry -> builder
    arrow(s, xs[0] + bw, y2 + bh / 2, xs[1], y2 + bh / 2)             # builder -> Kaggle
    arrow(s, xs[2] + bw / 2, y2, xs[2] + bw / 2, y1 + bh)             # Kaggle -> saved predictions
    arrow(s, xs[2] + bw, y2 + bh / 2, xs[3], y2 + bh / 2)             # Kaggle -> leaderboard
    arrow(s, xs[3] + bw / 2, y2, xs[3] + bw / 2, y1 + bh)             # leaderboard -> log
    bullets(s, LEFT, 4.8, 5.75, 2.1, [
        "**Validation mirrors the test:** `make_folds` uses `StratifiedGroupKFold(5)`, so a prompt is never "
        "split between training and scoring",
        "Light models run on the laptop; neural models train on Kaggle and send back their predictions",
    ], size=15, gap=8)  # fmt: skip
    bullets(s, 6.86, 4.8, 5.77, 2.1, [
        "With the predictions saved, a new blend is scored **in seconds**",
        "Kaggle notebooks are **generated** from `src/`, never edited by hand",
        "`tests/test_pipeline.py` checks the pipeline, and fails if a notebook is out of date",
    ], size=15, gap=8)  # fmt: skip


@slide("The baseline", "Counting words and characters", "1:45")
def baseline(s):
    bullets(s, LEFT, TOP, 5.4, 3.6, [
        "**TF-IDF**: how often each word, word pair and run of 2 to 5 characters appears in the passage",
        "**Logistic regression** on those counts, 18 classes",
        "Trains on the laptop in seconds",
        "Many of its mistakes: the right company, the wrong model",
    ], size=18, gap=12)  # fmt: skip
    table_card(s, 6.6, 1.9, 6.03, [3.2, 1.3, 1.05], [
        ["", "Local, 5 folds", "Public"],
        ["Random guessing", "0.056", ""],
        ["Style features only (48)", "0.282", ""],
        ["**TF-IDF baseline**", "**0.343**", "**0.351**"],
        ["TF-IDF + style", "0.384", "0.356"],
        ["+ each model once per prompt", "{up:0.496}", "{down:0.355}"],
    ], row_h=0.52)  # fmt: skip
    demo(s, "python presentation/demo.py baseline", y=5.85)


@slide("Progress", f"0.351 to {BEST_PUBLIC} on the public leaderboard", "0:45")
def progress(s):
    numbers = [
        ("0.351", "TF-IDF baseline, our first submission", INK),
        (BEST_PUBLIC, "best so far, with the group reader", ACCENT),
        (BEST_LOCAL, "the same blend on `train.csv`, 5 folds", INK),
        (N["NumSubmissions"], "scored submissions", INK),
    ]
    for i, (value, caption, color) in enumerate(numbers):
        stat(s, LEFT, 1.9 + i * 1.22, 3.2, value, caption, color=color, size=36)
    picture(s, "progress.png", 4.2, 1.9, 8.43)


@slide("Idea 1", "More data, from the open pool", "1:00")
def pool(s):
    bullets(s, LEFT, TOP, 5.6, 3.4, [
        "`train.csv` has only 150 passages per model",
        "The **open pool**: about 226,000 passages that other participants generated from the same 18 models. "
        "A public dataset, allowed by the rules",
        "We train on the pool and keep `train.csv` for scoring only",
        "Caveat: the pool's labels are its sources' claims; we did not re-check them",
    ], size=17, gap=10)  # fmt: skip
    card(s, LEFT, 5.4, 5.6, 1.2)
    text(s, LEFT + 0.3, 5.4, 2.3, 1.2, "+0.17", size=46, bold=True, font=HEAD, color=ACCENT, anchor=MSO_ANCHOR.MIDDLE)
    text(s, LEFT + 2.6, 5.4, 2.8, 1.2, "on the public leaderboard, from data alone: our largest single step",
         size=13.5, color=INK, anchor=MSO_ANCHOR.MIDDLE)  # fmt: skip
    x, w = 6.7, 5.93
    end = table_card(s, x, 1.9, w, [2.4, 1.5, 1.5], [
        ["Trained on", "train.csv", "the pool"],
        ["TF-IDF", "0.343", "{up:0.485}"],
        ["DeBERTa-v3-base", "0.341", "{up:0.541}"],
    ], title="One model alone, scored on train.csv", row_h=0.5)  # fmt: skip
    table_card(s, x, end + 0.2, w, [4.2, 1.2], [
        ["", "Public"],
        ["All models trained on train.csv", "0.411"],
        ["TF-IDF trained on the pool", "{up:0.492}"],
        ["DeBERTa trained on the pool too", "{up:0.581}"],
    ], title="The blend we submitted", row_h=0.5)  # fmt: skip


@slide("Idea 2", "Readers fine-tuned to name the author", "1:00")
def readers(s):
    x = LEFT
    for i, (words, width) in enumerate([("passage", 0.95), ("language model", 1.5), ("average of its word vectors", 1.65),
                                        ("18 scores", 1.0)]):  # fmt: skip
        if i:
            arrow(s, x - 0.2, 2.25, x, 2.25)
        box(s, x, 1.9, width, 0.7, words, size=12, fill=ACCENT if i == 1 else SOFT, color=WHITE if i == 1 else INK)
        x += width + 0.2
    bullets(s, LEFT, 2.95, 5.7, 3.8, [
        "A **reader** is a pretrained language model with one new layer that outputs 18 scores",
        "**DeBERTa**: small enough to train every weight",
        "**Qwen 3** (4B, 8B): too large for that. **LoRA** freezes the model and trains small add-on "
        "matrices in its first 18 layers",
        "Trained on Kaggle GPUs, 2.5 to 9 hours each",
        "Together they beat any one alone, because they make **different mistakes**",
    ], size=17, gap=9)  # fmt: skip
    table_card(s, 6.7, 1.9, 5.93, [4.2, 1.2], [
        ["", "Local"],
        ["DeBERTa-v3-base", "0.541"],
        ["DeBERTa-v3-large", "0.558"],
        ["Qwen 3 4B + LoRA", "0.547"],
        ["Qwen 3 8B + LoRA", "0.567"],
        ["     then 2 more epochs on train.csv", "{up:0.586}"],
        ["Qwen 3 14B + LoRA", "0.570"],
    ], title="One reader alone, trained on the pool", row_h=0.5)  # fmt: skip


@slide("Idea 3", "Ask the GLM models themselves", "1:15")
def glm(s):
    bullets(s, LEFT, TOP, 5.7, 4.8, [
        "Our weakest pair was **glm-5.3** and **glm-5.3-flash**",
        "Both have open weights, and **a model finds its own text more likely**",
        "We run a passage through both and measure how probable they find it; a small classifier "
        "reads those numbers",
        "Too slow for every test passage (about 6.5 hours), so only the **30%** the blend finds most "
        "GLM-like are scored. They hold 96% of the real GLM passages",
        "Scoring twice, under two different prompt prefixes, helped again",
    ], size=17, gap=9)  # fmt: skip
    x, w = 6.7, 5.93
    card(s, x, 1.9, w, 2.25)
    text(s, x + 0.3, 2.07, w - 0.6, 0.3, "Recall of the two GLM models", size=13, bold=True)
    scale = 2.7  # inches for a recall of 1
    for i, (model, before, after) in enumerate([("glm-5.3", 0.20, 0.57), ("glm-5.3-flash", 0.37, 0.56)]):
        y = 2.6 + i * 0.75
        chip(s, x + 0.3, y + 0.07, model, fill=WHITE)
        bx = x + 2.15
        rounded(s, bx, y, before * scale, 0.2, "BDBAC9", radius=0.04)
        rounded(s, bx, y + 0.27, after * scale, 0.2, ACCENT, radius=0.04)
        text(s, bx + before * scale + 0.1, y - 0.03, 1.6, 0.26, f"{before:.2f}" + ("  before" if i == 0 else ""),
             size=11.5, color=MUTED)  # fmt: skip
        text(s, bx + after * scale + 0.1, y + 0.24, 1.9, 0.26,
             f"**{after:.2f}**" + ("  with the GLM step" if i == 0 else ""), size=11.5, color=INK)  # fmt: skip
    table_card(s, x, 4.35, w, [2.9, 1.25, 1.25], [
        ["Blend", "Local", "Public"],
        ["Before", "0.592", "0.581"],
        ["+ GLM step", "{up:0.626}", "{up:0.606}"],
        ["One prefix", "0.649", "0.609"],
        ["Two prefixes", "{up:0.661}", "{up:0.624}"],
    ])  # fmt: skip


@slide("Idea 4", "Centre the scores within a prompt", "1:15")
def centring(s):
    bullets(s, LEFT, TOP, 5.8, 2.2, [
        "A prompt's topic pushes **all** its passages towards the same models",
        "The test has no `prompt_id`, so we **group** test passages by their topic words",
        "In each group, subtract part of the group's average score:",
    ], size=16.5)  # fmt: skip
    box(s, LEFT, 4.2, 5.8, 0.75, "score  −  α × the group's average score", size=17)
    bullets(s, LEFT, 5.25, 5.8, 1.6, [
        "What the prompt did to everyone cancels; what sets one passage apart stays",
        "The leaderboard peaks at α = 0.5: the test's prompt groups are probably smaller than 18",
    ], size=16.5)  # fmt: skip
    x, w = 6.9, 5.73
    card(s, x, 1.9, w, 1.3)
    tf = text(s, x + 0.3, 2.03, w - 0.6, 0.7, "0.628  →  ", size=36, bold=True, font=HEAD, color=INK)
    run(tf.paragraphs[0], "0.645", 36, ACCENT, True, HEAD)
    text(s, x + 0.3, 2.72, w - 0.6, 0.3, "public leaderboard, at α = 0.5", size=12.5, color=MUTED)
    picture(s, "alpha.png", x, 3.4, w)


@slide("Idea 5", "A group reader", "1:00")
def group_reader(s):
    bullets(s, LEFT, TOP, 5.6, 2.2, [
        "Every reader so far sees **one passage at a time**",
        "The group reader gets up to **four answers to the same prompt** in one input, and names the "
        "author of each",
        "Reading the neighbours shows what comes from the prompt and what from the author",
    ], size=16.5)  # fmt: skip
    bw, gap, y = 1.25, 0.2, 4.4
    for i in range(4):
        x = LEFT + i * (bw + gap)
        box(s, x, y, bw, 0.5, f"answer {i + 1}", size=13)
        arrow(s, x + bw / 2, y + 0.5, x + bw / 2, y + 0.8)
        arrow(s, x + bw / 2, y + 1.35, x + bw / 2, y + 1.65)
        chip(s, x + (bw - 1.0) / 2, y + 1.68, "author?", fill=WHITE, line=ACCENT, mono=False, size=12, w=1.0)
    box(s, LEFT, y + 0.8, 4 * bw + 3 * gap, 0.55, "**Qwen 3 8B + LoRA**, one input", size=14, fill=ACCENT, color=WHITE)
    x, w = 6.7, 5.93
    end = table_card(s, x, 1.9, w, [4.4, 1.0], [
        ["", "Local"],
        ["Each passage alone", "0.552"],
        ["In prompt groups", "{up:0.581}"],
        ["After a second round on new pool passages", "{up:0.626}"],
    ], title="The same reader, scored on train.csv", row_h=0.46)  # fmt: skip
    table_card(s, x, end + 0.2, w, [2.8, 1.1, 1.5], [
        ["Blend", "Local", "Public"],
        ["Without the group reader", "0.700", "0.645"],
        ["With it", f"{{up:{BEST_LOCAL}}}", f"{{up:{BEST_PUBLIC}}}"],
        ["With its second round", f"{{up:{PENDING_LOCAL}}}",
         f"{{up:{PENDING_PUBLIC}}}" if PENDING_PUBLIC else "{muted:not submitted}"],
    ], row_h=0.46)  # fmt: skip


@slide("Today", "The blend, and what is still hard", "1:45")
def blend(s):
    label(s, LEFT, 1.95, 4.5, "How the models are combined")
    steps(s, LEFT, 2.35, 4.5, [
        "Add the members' log-probabilities, each times a weight",
        "The GLM step",
        "Centring within a prompt",
    ], size=15)  # fmt: skip
    label(s, LEFT, 4.1, 4.5, "Members")
    chips(s, LEFT, 4.45, 4.5, ["TF-IDF on the pool", "style features", "DeBERTa × 2", "Qwen 4B features",
                               "Qwen 8B + LoRA", "group reader"], mono=False, size=11.5)  # fmt: skip
    picture(s, "recall.png", 5.5, 1.9, 7.13)
    demo(s, "python presentation/demo.py ours", y=6.2)


@slide("Lessons", "What did not work, and what is next", "1:15")
def failures(s):
    end = table_card(s, LEFT, 1.9, 7.0, [4.4, 1.05, 1.05], [
        ["Tried", "Local", "Public"],
        ["Force each model once per prompt", "{up:+0.112}", "{down:−0.001}"],
        ["Balance predictions over the 18 models", "{up:+0.021}", "+0.002"],
        ["A larger reader (Qwen 3 14B)", "{up:+0.014}", "{down:−0.012}"],
        ["Specialists per company (GPT, Gemini, Claude)", "+0.0004", ""],
        ["A language model per author tag (0.413 alone)", "+0.001", ""],
        ["Self-training on confident predictions", "+0.003", ""],
    ], size=13.5, row_h=0.45)  # fmt: skip
    text(s, LEFT, end + 0.3, 7.0, 1.0,
         "Local gains that lean on how `train.csv` is built did not carry over to the test. "
         "**More data helped more than a larger model.**", size=15.5)  # fmt: skip
    pending = f"{PENDING_LOCAL} locally" + (f", {PENDING_PUBLIC} public" if PENDING_PUBLIC else "")
    label(s, 8.2, 1.95, 4.4, "Next")
    steps(s, 8.2, 2.35, 4.43, [
        f"Submit the blend with the group reader's second round ({pending})",
        f"A last round of the group reader on `train.csv` {HOST_ROUND}",
        "**kimi-k3**, our weakest model: train every reader only on pool passages generated with reasoning "
        "“high” (TF-IDF recall 0.267 → 0.387)",
        "Choose the two final submissions; Kaggle closes on 13 January",
        "Then the private leaderboard against our local scores, and the report",
    ], size=14.5, gap=0.2)  # fmt: skip


@slide("Credits", "What we built on, and what is ours", "0:25", dark=True)
def credits(s):
    end = table(s, LEFT, 1.9, [3.2, 8.73], [
        ["What we use", "From"],
        ["Open pool of passages", "Carrot Production's public dataset `crtproduction/name-that-llm-open-pool` "
         "(CC BY-SA 4.0) and its 66 source datasets"],
        ["Running the GLM models", "José Padilla's `ntl-segrun` and driver scripts (public notebook "
         "`estopadilla/ntl-glm-likelihood-train`), built on llama.cpp; jinghengwu's quantized model files"],
        ["Second GLM prefix", "prvsiyan's prefix; features from José Padilla's `ntl-glm-prefix-ab`"],
        ["Prompt centring, reading several layers, author tags", "Ideas from the public notebook "
         "`areebbb/0-735-the-model-lineup` (its author-tag model is sanpier's); the code is ours"],
        ["kimi-k3 and reasoning “high”", "Carrot Production's post Open Pool v14; we ran the test it asked for"],
        ["Group reader", "Idea from Siddhant Rajhans's write-up (discussion 767293), which released no training "
         "code; ours is written from scratch"],
    ], size=12.5, row_h=0.57, align=["l", "l"], ink=WHITE, muted=DARK_MUTED, line=DARK_LINE)  # fmt: skip
    card(s, LEFT, end + 0.25, RIGHT - LEFT, 1.05, DARK_CARD)
    text(s, LEFT + 0.3, end + 0.25, RIGHT - LEFT - 0.6, 1.05,
         "**Ours:** the pipeline and validation, the choice and training of every reader, the 30% gate of the GLM "
         "step, prompt grouping and centring, the group reader's code and its training rounds, and every "
         "experiment in `experiments.csv`.", size=14, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)  # fmt: skip


def build(only=None, out=OUT):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(int(Inches(W))), Emu(int(Inches(H)))
    for i, (kicker, title, _, fill, dark) in enumerate(SLIDES, start=1):
        if only and i != only:
            continue
        fill(new_slide(prs, i, kicker, title, dark))
    out.parent.mkdir(exist_ok=True)
    prs.save(out)
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--titles":
        for i, (kicker, title, minutes, _, _) in enumerate(SLIDES, start=1):
            print(f"{i:2d}  {minutes}  {kicker + ': ' + title[0].lower() + title[1:] if kicker else title}")
    elif len(sys.argv) > 2 and sys.argv[1] == "--only":
        print(build(only=int(sys.argv[2]), out=OUT.with_name(f"slide_{int(sys.argv[2]):02d}.pptx")))
    else:
        print(build())
