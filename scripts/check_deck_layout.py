#!/usr/bin/env python3
"""Layout check for slides/index.html: real rendered geometry in headless Chromium.

Run from the repo root:

    uv run --with playwright python scripts/check_deck_layout.py
    uv run --with playwright python scripts/check_deck_layout.py --screenshots   # also writes slides/review/

For every slide at every viewport it checks:
  (a) every visible element box, and every line of text, lies inside the slide box;
  (b) no two visible text blocks overlap (per-line text rectangles, intersection > 1 px both ways,
      skipping ancestor/descendant pairs), footer included. A line's rectangle is its em box: as wide as the
      text and as tall as the font size, centred in the glyph content area;
  (c) no element with hidden/clip/auto/scroll overflow has content larger than its box (clipped text);
  (d) at 1280x720, every visible text run is at least 18 CSS px;
  (e) every line of a text block lies inside that block's own box (text spilling out of a card or cell);
  (f) every visible element box lies inside its parent's box (a card, tile or column overflowing its
      container and sliding under the next block, which text-only checks miss).
It starts its own http server on 127.0.0.1 and stops it by PID. Exit code 0 only if every check passes.
Browser: Playwright's bundled Chromium, or the installed Google Chrome (channel "chrome") if that is missing.
"""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
VIEWPORTS = [
    (1280, 720),
    (1366, 768),
    (1440, 900),
    (1536, 864),
    (1600, 900),
    (1920, 1080),
    (2156, 1103),
    (2560, 1440),
]
SHOT_VIEWPORTS = {(1600, 900): "", (2156, 1103): "-2156x1103"}
FONT_FLOOR_PX = 18.0
FONT_VIEWPORT = (1280, 720)

MEASURE = r"""
() => {
  const slide = document.querySelector('.slide.active');
  const sr = slide.getBoundingClientRect();
  const out = {a: [], b: [], c: [], d: [], e: [], f: [], minFont: 1e9, nText: 0};
  const cs = el => getComputedStyle(el);
  const visible = el => {
    if (el.closest('.notes')) return false;
    for (let p = el; p && p !== slide.parentElement; p = p.parentElement) {
      const s = cs(p);
      if (s.display === 'none' || s.visibility === 'hidden' || parseFloat(s.opacity) === 0) return false;
    }
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  const label = el => {
    const t = (el.innerText || el.textContent || '').trim().replace(/\s+/g, ' ').slice(0, 50);
    return el.tagName.toLowerCase() + (el.className && typeof el.className === 'string' ? '.' + el.className.trim().split(/\s+/).join('.') : '') + ' "' + t + '"';
  };
  const isPlainInline = el => cs(el).display === 'inline';
  const els = [slide, ...slide.querySelectorAll('*')].filter(visible);

  // (a) element boxes inside the slide
  for (const el of els) {
    if (el === slide) continue;
    const r = el.getBoundingClientRect();
    if (r.left < sr.left - 1 || r.top < sr.top - 1 || r.right > sr.right + 1 || r.bottom > sr.bottom + 1)
      out.a.push(label(el) + ' box ' + [r.left, r.top, r.right, r.bottom].map(Math.round).join(',') + ' slide ' + [sr.left, sr.top, sr.right, sr.bottom].map(Math.round).join(','));
  }
  // (f) element boxes inside their parent's box (inline parents and table internals excepted)
  for (const el of els) {
    if (el === slide) continue;
    const p = el.parentElement;
    // Plain inline boxes (b, code, a) overhang their line box by design; (b) and (e) cover their text.
    if (!p || cs(p).display === 'inline' || cs(el).display === 'inline' || cs(el).position === 'absolute' || cs(el).position === 'fixed') continue;
    if (['table-row', 'table-row-group', 'table-cell', 'table-header-group'].includes(cs(el).display)) continue;
    const r = el.getBoundingClientRect(), pr = p.getBoundingClientRect();
    if (r.left < pr.left - 1 || r.top < pr.top - 1 || r.right > pr.right + 1 || r.bottom > pr.bottom + 1)
      out.f.push(label(el) + ' box ' + [r.left, r.top, r.right, r.bottom].map(Math.round).join(',') + ' outside parent ' + label(p).slice(0, 40) + ' ' + [pr.left, pr.top, pr.right, pr.bottom].map(Math.round).join(','));
  }
  // (c) clipped content
  for (const el of els) {
    const s = cs(el);
    const clipX = ['hidden', 'clip', 'auto', 'scroll'].includes(s.overflowX);
    const clipY = ['hidden', 'clip', 'auto', 'scroll'].includes(s.overflowY);
    if (clipY && el.scrollHeight > el.clientHeight + 1) out.c.push(label(el) + ' scrollHeight ' + el.scrollHeight + ' > clientHeight ' + el.clientHeight);
    if (clipX && el.scrollWidth > el.clientWidth + 1) out.c.push(label(el) + ' scrollWidth ' + el.scrollWidth + ' > clientWidth ' + el.clientWidth);
  }
  // Text blocks: non-inline elements that lay out text directly (text nodes or plain inline children).
  const blocks = [];
  for (const el of els) {
    if (isPlainInline(el)) continue;
    const rects = [];
    let fonts = [];
    for (const ch of el.childNodes) {
      let has = false, fontEl = null;
      if (ch.nodeType === 3 && ch.nodeValue.trim()) { has = true; fontEl = el; }
      else if (ch.nodeType === 1 && isPlainInline(ch) && visible(ch) && (ch.textContent || '').trim()) { has = true; fontEl = ch; }
      if (!has) continue;
      const range = document.createRange();
      range.selectNode(ch);
      const fs = parseFloat(cs(fontEl).fontSize);
      // Use each line's em box (font-size tall, centred in the glyph content area): the ink lives there.
      // The raw content area is taller than a tight line box, which would flag touching lines as overlapping.
      for (const r of range.getClientRects()) if (r.width > 0.5 && r.height > 0.5) {
        const pad = Math.max(0, (r.height - fs) / 2);
        rects.push({left: r.left, right: r.right, top: r.top + pad, bottom: r.bottom - pad});
      }
      fonts.push(fs);
      if (ch.nodeType === 1) for (const d of ch.querySelectorAll('*')) if ((d.textContent || '').trim()) fonts.push(parseFloat(cs(d).fontSize));
    }
    if (!rects.length) continue;
    blocks.push({el, rects});
    out.nText++;
    const f = Math.min(...fonts);
    out.minFont = Math.min(out.minFont, f);
    if (f < __FLOOR__) out.d.push(label(el) + ' font ' + f.toFixed(1) + 'px');
    const br = el.getBoundingClientRect();
    for (const r of rects) {
      if (r.left < sr.left - 1 || r.top < sr.top - 1 || r.right > sr.right + 1 || r.bottom > sr.bottom + 1)
        out.a.push(label(el) + ' text line outside the slide');
      if (r.left < br.left - 1 || r.top < br.top - 1 || r.right > br.right + 1 || r.bottom > br.bottom + 1)
        out.e.push(label(el) + ' text line ' + [r.left, r.top, r.right, r.bottom].map(Math.round).join(',') + ' outside its box ' + [br.left, br.top, br.right, br.bottom].map(Math.round).join(','));
    }
  }
  // (b) pairwise text overlap
  for (let i = 0; i < blocks.length; i++) for (let j = i + 1; j < blocks.length; j++) {
    const A = blocks[i], B = blocks[j];
    if (A.el.contains(B.el) || B.el.contains(A.el)) continue;
    let hit = null;
    for (const r1 of A.rects) { for (const r2 of B.rects) {
      const w = Math.min(r1.right, r2.right) - Math.max(r1.left, r2.left);
      const h = Math.min(r1.bottom, r2.bottom) - Math.max(r1.top, r2.top);
      if (w > 1 && h > 1) { hit = [w, h]; break; }
    } if (hit) break; }
    if (hit) out.b.push(label(A.el) + ' overlaps ' + label(B.el) + ' by ' + hit.map(v => v.toFixed(1)).join('x') + 'px');
  }
  return out;
}
""".replace("__FLOOR__", str(FONT_FLOOR_PX))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def launch(p):
    try:
        return p.chromium.launch()
    except PlaywrightError:  # bundled Chromium missing: fall back to the installed Chrome
        return p.chromium.launch(channel="chrome")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--deck", default="slides/index.html", help="deck path relative to the repo root")
    ap.add_argument(
        "--screenshots", action="store_true", help="write slides/review/final-slide-NN[-2156x1103].png"
    )
    args = ap.parse_args()

    port = free_port()
    server = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory", str(ROOT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"http server pid {server.pid} on 127.0.0.1:{port}")
    failures = 0
    try:
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        url = f"http://127.0.0.1:{port}/{args.deck}"
        review = ROOT / "slides" / "review"
        with sync_playwright() as p:
            browser = launch(p)
            print(f"browser {browser.version}; deck {args.deck}")
            for vw, vh in VIEWPORTS:
                page = browser.new_page(viewport={"width": vw, "height": vh}, reduced_motion="reduce")
                page.goto(url + "#1", wait_until="load")
                n = page.evaluate("document.querySelectorAll('.slide').length")
                vp_fail, min_font = 0, 1e9
                for k in range(1, n + 1):
                    page.evaluate(f"location.hash = '#{k}'")
                    page.wait_for_function(
                        f"document.querySelectorAll('.slide')[{k - 1}].classList.contains('active')"
                    )
                    page.evaluate(
                        "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
                    )
                    m = page.evaluate(MEASURE)
                    min_font = min(min_font, m["minFont"])
                    problems = [
                        ("a outside slide", m["a"]),
                        ("b text overlap", m["b"]),
                        ("c clipped", m["c"]),
                        ("e text outside its box", m["e"]),
                        ("f box outside its parent", m["f"]),
                    ]
                    if (vw, vh) == FONT_VIEWPORT:
                        problems.append((f"d font < {FONT_FLOOR_PX:g}px", m["d"]))
                    for name, items in problems:
                        for it in items:
                            print(f"FAIL {vw}x{vh} slide {k} [{name}] {it}")
                            vp_fail += 1
                    if args.screenshots and (vw, vh) in SHOT_VIEWPORTS:
                        review.mkdir(parents=True, exist_ok=True)
                        page.screenshot(
                            path=str(review / f"final-slide-{k:02d}{SHOT_VIEWPORTS[(vw, vh)]}.png")
                        )
                status = "ok" if vp_fail == 0 else f"{vp_fail} problems"
                print(f"{vw}x{vh}: {n} slides, smallest text {min_font:.1f}px: {status}")
                failures += vp_fail
                page.close()
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=5)
        print(f"http server pid {server.pid} stopped")
    print("PASS: every slide at every viewport" if failures == 0 else f"FAIL: {failures} problems")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
