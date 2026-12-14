#!/usr/bin/env python3
"""Crop page 1 of a PDF to its painted area plus margins, like `pdfcrop --hires --margins`,
for machines without Ghostscript (pdfcrop needs it, even with --bbox).

The page is rendered at 720 dpi with PyMuPDF. Every painted pixel counts, whatever its colour,
as with Ghostscript's bbox device. The box agrees with pdfcrop --hires to about 0.1 pt. The output
keeps the original vector content: the source page is placed, clipped, on a new page.

    python3 crop.py --margins "2 2 2 2" in.pdf out.pdf

Margins are "left top right bottom" in points, as in pdfcrop.
"""
# AI-WRITTEN (Claude Code, 2026-12), copied from scripts/pdf_crop_fallback.py.

from __future__ import annotations

import argparse

import pymupdf  # PyMuPDF
import numpy as np

DPI = 720   # rendering resolution for finding the painted area; 0.1 pt per pixel


def ink_rect(page: "pymupdf.Page") -> "pymupdf.Rect":
    """Painted area of the page, in PyMuPDF page coordinates (origin top left)."""
    pix = page.get_pixmap(dpi=DPI, alpha=True)
    alpha = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[..., -1]
    ys, xs = np.nonzero(alpha)
    if xs.size == 0:
        raise SystemExit("nothing painted on page 1")
    s = 72.0 / DPI   # points per pixel
    x0, y0 = page.rect.x0, page.rect.y0
    return pymupdf.Rect(x0 + xs.min() * s, y0 + ys.min() * s, x0 + (xs.max() + 1) * s, y0 + (ys.max() + 1) * s)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--margins", default="0 0 0 0", help='"left top right bottom" in points')
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args()
    left, top, right, bottom = (float(v) for v in args.margins.split())

    src = pymupdf.open(args.src)
    box = ink_rect(src[0])
    out = pymupdf.open()
    page = out.new_page(width=box.width + left + right, height=box.height + top + bottom)
    page.show_pdf_page(pymupdf.Rect(left, top, left + box.width, top + box.height), src, 0, clip=box)
    out.save(args.dst, garbage=3, deflate=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
