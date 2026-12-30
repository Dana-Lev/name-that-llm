# Midpoint review

The slides are a Google Slides deck (English, 14 slides, 15 minutes). The files here build and support it.

| File | What it is |
|---|---|
| `numbers.tex` | The scores that may still change. The script and the deck builder both read it. |
| `script_he.tex`, `script_he.pdf` | Hebrew speaker script, slide by slide, with times, the demo plan and expected questions. |
| `demo.py` | The live demos: `data`, `baseline` (about 40 s), `ours` (about 1 s once it has run once). |
| `oof_blend.py` | Rebuilds the submitted blend from the saved predictions in `oof/`. |
| `make_figures.py` | Draws `figures/*.png` from `data/`, `oof/` and `experiments.csv`. |
| `build_deck.py` | Builds `build/name_that_llm_midpoint.pptx`, the source that was imported into Google Slides. The look (colours, fonts, layout) is set at the top of this file. |

Run everything from the repository root, with the project's `.venv`:

```bash
python presentation/demo.py baseline
python presentation/demo.py ours
python presentation/make_figures.py
python presentation/build_deck.py            # --titles lists slide numbers, times and titles
cd presentation && tectonic script_he.tex
```

When a score changes: edit `numbers.tex`, rebuild the script, and update slides 4, 6, 11, 12 and 13 in the
Google Slides deck (by hand, or rebuild the pptx and import it again with File > Import slides, keeping the
original theme, then delete the old slides).

The deck uses three Google Fonts: Space Grotesk, Inter and JetBrains Mono. Google Slides has them; a laptop
usually does not, so open the pptx there rather than in Keynote or PowerPoint. The slides carry no footer and no
speaker notes: what to say is in the Hebrew script.

The script on Overleaf: upload `script_he.tex` and `numbers.tex` to one project and choose Menu > Compiler >
XeLaTeX. The script is set in David CLM, a free Hebrew font from the Culmus project. Overleaf has it. To build
locally, install it first: the four `DavidCLM-*.otf` files from the `culmus` package on CTAN, copied to
`~/Library/Fonts` on a Mac. Without the font the build stops with an error. To make one file to upload (New Project > Upload Project):

```bash
cd presentation && zip -j build/script_he_overleaf.zip script_he.tex numbers.tex
```

The demos need `data/` and `oof/`, which are not committed. `build/` and `cache/` are not committed either.
