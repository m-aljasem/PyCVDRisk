"""Read the two sample WHO/ISH charts printed in the 2007 guideline, and the whoishRisk table.

The guideline (source/who2007_guideline.pdf) prints the charts for two subregions:
Annex 3 (PDF page 85), SEAR-D with cholesterol; Annex 4 (PDF page 87), EMR-B without.
Each cell is read from a ghostscript render: the colour at the cell centre is matched to
the five key colours. The worst colour distance is reported, so a misread cannot pass silently.
"""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PDF = HERE / "source" / "who2007_guideline.pdf"
WHOISH = HERE / "source" / "whoishRisk" / "WHO_ISH_Scores.csv"
BANDS = ("<10%", "10% to <20%", "20% to <30%", "30% to <40%", ">=40%")
PALETTE = np.array([(120, 176, 72), (248, 240, 88), (232, 136, 72), (216, 32, 56), (160, 16, 72)])
AGES, SBPS = (70, 60, 50, 40), (180, 160, 140, 120)  # top to bottom, as printed


def render(page, dpi=200, pdf=None):
    out = subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=ppmraw", f"-r{dpi}",
                          f"-dFirstPage={page}", f"-dLastPage={page}", "-sOutputFile=-", str(pdf or PDF)],
                         capture_output=True, check=True).stdout
    head, pos = [], 0
    while len(head) < 4:  # P6 width height maxval, skipping '#' comment lines
        end = out.index(b"\n", pos)
        line, pos = out[pos:end], end + 1
        if not line.startswith(b"#"):
            head += line.split()
    w, h = int(head[1]), int(head[2])
    return np.frombuffer(out[pos:pos + w * h * 3], np.uint8).reshape(h, w, 3).astype(int)


def _runs(profile, min_gap):
    """Runs where profile > 0, merging runs split by fewer than min_gap pixels (grid lines)."""
    idx = np.nonzero(profile > 0)[0]
    out = [[idx[0], idx[0]]]
    for i in idx[1:]:
        if i - out[-1][1] <= min_gap:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [(a, b + 1) for a, b in out if b + 1 - a > 20]


def _cells(page, box, ncol, nrow, pdf=None, palette=PALETTE):
    """Band index of each cell; panels found as coloured blocks inside `box` (page fractions)."""
    img = render(page, pdf=pdf)
    h, w, _ = img.shape
    sub = img[int(box[1] * h):int(box[3] * h), int(box[0] * w):int(box[2] * w)]
    d = np.linalg.norm(sub[:, :, None, :] - palette[None, None], axis=3)
    coloured = d.min(axis=2) < 40
    xs, ys = _runs(coloured.sum(axis=0), 8), _runs(coloured.sum(axis=1), 8)
    grid = np.zeros((len(ys) * nrow, len(xs) * ncol), int)
    worst = 0.0
    for i, (ya, yb) in enumerate(ys):
        for j, (xa, xb) in enumerate(xs):
            for r in range(nrow):
                for c in range(ncol):
                    cy = int(ya + (r + 0.5) * (yb - ya) / nrow)
                    cx = int(xa + (c + 0.5) * (xb - xa) / ncol)
                    dist = d[cy - 3:cy + 4, cx - 3:cx + 4].mean(axis=(0, 1))
                    grid[i * nrow + r, j * ncol + c] = dist.argmin()
                    worst = max(worst, dist.min())
    return grid, worst


def official():
    """{(region, diabetes, male, smoker, age, sbp, chol): band} for every printed cell (chol 0 = no
    cholesterol chart), and the worst colour distance (0-441; key colours are >= 90 apart)."""
    out = {}
    # Annex 3: 8 panel rows (diabetes: 70..40, then without: 70..40) x 4 panel columns
    # (men non-smoker, men smoker, women non-smoker, women smoker); 4 SBP rows x 5 cholesterol columns.
    g, w3 = _cells(85, (0.1, 0.3, 0.7, 0.9), 5, 4)
    assert g.shape == (32, 20), g.shape
    for i in range(8):
        for j, (male, sm) in enumerate(((1, 0), (1, 1), (0, 0), (0, 1))):
            for r in range(4):
                for c in range(5):
                    out[("sear_d", int(i < 4), male, sm, AGES[i % 4], SBPS[r], 4 + c)] = g[i * 4 + r, j * 5 + c]
    # Annex 4: 4 panel rows (age 70..40) x 8 single columns (without diabetes: men smoker, men
    # non-smoker, women smoker, women non-smoker; then the same with diabetes); 4 SBP rows.
    g, w4 = _cells(87, (0.1, 0.3, 0.86, 0.73), 1, 4)
    assert g.shape == (16, 8), g.shape
    for i in range(4):
        for j in range(8):
            male, sm = ((1, 1), (1, 0), (0, 1), (0, 0))[j % 4]
            for r in range(4):
                out[("emr_b", int(j >= 4), male, sm, AGES[i], SBPS[r], 0)] = g[i * 4 + r, j]
    return out, max(w3, w4)


def whoishrisk():
    """{(region, diabetes, male, smoker, age, sbp, chol): band} from whoishRisk's table."""
    out = {}
    with WHOISH.open(newline="") as f:
        for r in csv.DictReader(f):
            k = tuple(int(r[c]) for c in ("dm", "gdr", "smk", "age", "sbp", "chl"))
            for reg in list(r)[7:]:
                out[(reg.lower(),) + k] = BANDS.index(r[reg])
    return out


# WHO/ISH pocket guidelines for the African Region (AFR D and AFR E), WHO 2007, from
# https://www.afro.who.int/sites/default/files/2017-06/Pocket%20CVD%20manual%20English.pdf (not stored; checksum
# in source/AFRO_POCKET.sha256). Page 10: Figures 1-2 (with cholesterol), page 11: Figures 3-4 (without).
# Its key colours differ from the guideline's; the legend reads green, yellow, orange, red, dark red.
AFRO_PALETTE = np.array([(176, 200, 0), (248, 232, 0), (232, 120, 0), (224, 0, 0), (184, 16, 16)])
AFRO_SHA256 = "6ad61e0b717077a63359551e616d0d337f0f87a7d319809d22e6c4cd7998b64c"


def afro(pdf):
    """{(region, diabetes, male, smoker, age, sbp, chol): band} for every cell of the four AFR charts, and the
    worst colour distance. Each chart: with diabetes (top), without (bottom); 4 age rows (70..40); 4 panel
    columns (men non-smoker, men smoker, women non-smoker, women smoker); 4 SBP rows (180..120); 5 cholesterol
    columns (4..8 mmol/L) or 1 without cholesterol."""
    return _booklet(pdf, AFRO_SHA256, ("afr_d", "afr_e"), (10, 11))


# WHO/ISH pocket guidelines for the South-East Asia Region (SEAR B and SEAR D), WHO 2007, ISBN 978 92 4 154725 3
# (file 9789241547253_eng.pdf, https://iris.who.int/handle/10665/43786; not stored; checksum in source/SEAR_POCKET.sha256).
# Same layout and key colours as the AFRO booklet: page 10 with cholesterol, page 11 without.
SEAR_SHA256 = "ab4beff8d7784bcad3f362fadf535d5f176f407ae8f24fff2dc2602446045de8"


def sear(pdf):
    """As afro, for the SEAR B and SEAR D charts of the SEAR booklet."""
    return _booklet(pdf, SEAR_SHA256, ("sear_b", "sear_d"), (10, 11))


def _booklet(pdf, sha, regions, pages):
    import hashlib
    assert hashlib.sha256(Path(pdf).read_bytes()).hexdigest() == sha, "not the file used for the verification"
    out, worst = {}, 0.0
    for page, ncol, chol in ((pages[0], 5, True), (pages[1], 1, False)):
        for region, x0, x1 in ((regions[0], 0.02, 0.49), (regions[1], 0.52, 0.99)):
            g, wst = _cells(page, (x0, 0.17, x1, 0.95), ncol, 4, pdf=pdf, palette=AFRO_PALETTE)
            assert g.shape == (32, 4 * ncol), (region, page, g.shape)
            worst = max(worst, wst)
            for i in range(8):
                for j, (male, sm) in enumerate(((1, 0), (1, 1), (0, 0), (0, 1))):
                    for r in range(4):
                        for c in range(ncol):
                            out[(region, int(i < 4), male, sm, AGES[i % 4], SBPS[r], 4 + c if chol else 0)] = \
                                g[i * 4 + r, j * ncol + c]
    return out, worst


# WHO/ISH risk prediction charts for 14 WHO epidemiological sub-regions (WHO 2012,
# https://www.ncbi.nlm.nih.gov/books/NBK148602/bin/simplifiedtools-m2.pdf;
# WHO copyright, not stored; checksum in source/WHO14.sha256). One chart per page: with
# cholesterol on pages 8-9 (AFR), 13-15 (AMR), 20-21 (EMR), 25-27 (EUR), 32-33 (SEAR), 37-38 (WPR); without
# cholesterol on the pages after each. Legend colours (page 13): green, yellow, orange, red, dark red.
WHO14_PALETTE = np.array([(166, 206, 57), (255, 242, 0), (245, 130, 32), (237, 29, 36), (184, 41, 47)])
WHO14_SHA256 = "fab12e4dfd72bc7af18f1f1f8b52033bcf06e22bf05f99ead99ad9375b6533e3"
WHO14_PAGES = {  # region: (page with cholesterol, page without)
    "afr_d": (8, 10), "afr_e": (9, 11), "amr_a": (13, 16), "amr_b": (14, 17), "amr_d": (15, 18),
    "emr_b": (20, 22), "emr_d": (21, 23), "eur_a": (25, 28), "eur_b": (26, 29), "eur_c": (27, 30),
    "sear_b": (32, 34), "sear_d": (33, 35), "wpr_a": (37, 39), "wpr_b": (38, 40)}


def who14(pdf):
    """{(region, diabetes, male, smoker, age, sbp, chol): band} for every cell of the 28 charts, and the worst colour
    distance per page. Layout as in the AFRO booklet (see afro), one chart per page."""
    import hashlib
    assert hashlib.sha256(Path(pdf).read_bytes()).hexdigest() == WHO14_SHA256, "not the file used for the verification"
    out, worst = {}, {}
    for region, pages in WHO14_PAGES.items():
        for page, ncol, chol in ((pages[0], 5, True), (pages[1], 1, False)):
            g, worst[page] = _cells(page, (0.12, 0.17, 0.87, 0.93), ncol, 4, pdf=pdf, palette=WHO14_PALETTE)
            assert g.shape == (32, 4 * ncol), (region, page, g.shape)
            for i in range(8):
                for j, (male, sm) in enumerate(((1, 0), (1, 1), (0, 0), (0, 1))):
                    for r in range(4):
                        for c in range(ncol):
                            out[(region, int(i < 4), male, sm, AGES[i % 4], SBPS[r], 4 + c if chol else 0)] = \
                                g[i * 4 + r, j * ncol + c]
    return out, worst
