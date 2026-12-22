"""Toy illustration on synthetic data: how pooling noisy measurements across a
geographic hierarchy changes the error at each level.

Inspired by Ghazi et al., Denoising the US Census: Succinct block hierarchical
regression (arXiv:2603.10099). This is not their algorithm and uses no census
data. It is a small three level tree (one root, S middle nodes, C leaves under
each middle node). Independent Gaussian noise is added to every node count, and
a plain generalized least squares (GLS) estimate uses every measurement in the
tree. Tree shape, budget split and noise model are this toy's own choices.

All numbers are computed with the Python standard library only, so the demo
runs even where numpy is not installed. If matplotlib is available it is used
for the figure; otherwise a small built-in PNG plotter draws it.

Run from the repo root:  python3 src/run_demo.py
Optional (nicer figure):  python3 -m pip install -r requirements.txt
"""
import json
import math
import os
import random
import struct
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")

S = 8                                   # middle nodes under the root (toy choice)
FANOUTS = [2, 5, 10, 50]                # leaves per middle node (toy choice)
SHARES = [round(0.1 + 0.05 * k, 3) for k in range(17)]   # leaf-level budget share
MC_FANOUT = 10
MC_SHARES = [0.2, 0.5, 0.8]
CHECK_FANOUTS = [2, 10]                 # dense-inverse cross-check of the closed form
N_TRIALS = 2000
SEED = 20261222


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def level_variances(leaf_share):
    """Noise variance per level (root, middle, leaf) for a fixed total budget.

    Toy convention: each person is counted once per level, so every level has
    sensitivity 1. A level that gets a fraction `share` of the budget gets
    Gaussian noise with variance 1/share (zCDP style with total rho = 0.5).
    Root and middle levels split the remaining budget equally.
    """
    rest = (1.0 - leaf_share) / 2.0
    return 1.0 / rest, 1.0 / rest, 1.0 / leaf_share


def eigenvalues(s, c, v):
    """Eigenvalues of the GLS information matrix M = A^T W A.

    M = a*I + b*B + r*J, with a, b, r the inverse noise variances of the leaf,
    middle and root levels, B the block-diagonal all-ones matrix (one C x C
    block per middle node) and J the all-ones matrix. Its eigenspaces are:
      within-block zero-sum vectors          -> a
      block-constant vectors with zero total -> a + C*b
      the constant vector                    -> a + C*b + n*r
    """
    vr, vm, vl = v
    a, b, r = 1.0 / vl, 1.0 / vm, 1.0 / vr
    n = s * c
    return a, a + c * b, a + c * b + n * r


def analytic(s, c, share):
    """Exact GLS variance for one leaf and one middle total (all are symmetric)."""
    v = level_variances(share)
    l1, l2, l3 = eigenvalues(s, c, v)
    n = s * c
    # Diagonal of M^-1 = sum of projector diagonals / eigenvalues.
    leaf_var = (1.0 - 1.0 / c) / l1 + (1.0 / c - 1.0 / n) / l2 + (1.0 / n) / l3
    # u^T M^-1 u for u = indicator of one middle node's leaves.
    mid_var = (c - c * c / n) / l2 + (c * c / n) / l3
    return leaf_var, mid_var, v


def invert(m):
    """Gauss-Jordan inverse with partial pivoting (small dense matrices only)."""
    n = len(m)
    aug = [list(row) + [1.0 if i == j else 0.0 for j in range(n)]
           for i, row in enumerate(m)]
    for col in range(n):
        p = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[p] = aug[p], aug[col]
        piv = aug[col][col]
        rowc = [x / piv for x in aug[col]]
        aug[col] = rowc
        for r in range(n):
            if r != col:
                f = aug[r][col]
                if f != 0.0:
                    aug[r] = [x - f * y for x, y in zip(aug[r], rowc)]
    return [row[n:] for row in aug]


def dense_check(s, c, share):
    """Build A^T W A explicitly, invert it, and compare with the closed form."""
    vr, vm, vl = level_variances(share)
    n = s * c
    m = [[1.0 / vr + (1.0 / vm if i // c == j // c else 0.0) + (1.0 / vl if i == j else 0.0)
          for j in range(n)] for i in range(n)]
    inv = invert(m)
    leaf = sum(inv[i][i] for i in range(n)) / n
    mid = sum(sum(inv[i][j] for i in range(k * c, (k + 1) * c)
                  for j in range(k * c, (k + 1) * c)) for k in range(s)) / s
    lv, mv, _ = analytic(s, c, share)
    return max(abs(leaf - lv), abs(mid - mv))


def monte_carlo(s, c, share, rng):
    """Simulate noisy measurements of synthetic counts and measure empirical MSE.

    Returns pooled/own MSE ratios for leaves and for middle totals.
    """
    vr, vm, vl = level_variances(share)
    wr, wm, wl = 1.0 / vr, 1.0 / vm, 1.0 / vl
    l1, l2, l3 = eigenvalues(s, c, (vr, vm, vl))
    sr, sm, sl = math.sqrt(vr), math.sqrt(vm), math.sqrt(vl)
    n = s * c
    truth = [float(rng.randint(20, 60)) for _ in range(n)]
    mid_true = [sum(truth[k * c:(k + 1) * c]) for k in range(s)]
    root_true = sum(truth)
    pl = pm = ol = om = 0.0
    for _ in range(N_TRIALS):
        yr = root_true + rng.gauss(0.0, sr)
        ym = [mid_true[k] + rng.gauss(0.0, sm) for k in range(s)]
        yl = [truth[i] + rng.gauss(0.0, sl) for i in range(n)]
        # z = A^T W y, then x_hat = M^-1 z via the eigen-decomposition above.
        z = [wl * yl[i] + wm * ym[i // c] + wr * yr for i in range(n)]
        bm = [sum(z[k * c:(k + 1) * c]) / c for k in range(s)]
        gm = sum(bm) / s
        for k in range(s):
            mid_err = 0.0
            for i in range(k * c, (k + 1) * c):
                xh = (z[i] - bm[k]) / l1 + (bm[k] - gm) / l2 + gm / l3
                e = xh - truth[i]
                pl += e * e
                mid_err += e
                d = yl[i] - truth[i]
                ol += d * d
            pm += mid_err * mid_err
            d = ym[k] - mid_true[k]
            om += d * d
    return pl / ol, pm / om


def at(share):
    """Index of a budget share in the sweep grid."""
    return min(range(len(SHARES)), key=lambda i: abs(SHARES[i] - share))


# ---------------------------------------------------------------------------
# Figure: matplotlib if available, otherwise a tiny standard-library plotter
# ---------------------------------------------------------------------------

TITLE = "Synthetic data: variance left after pooling all tree measurements"
STYLES = ["-", "--", "-.", ":"]
MARKS = ["o", "s", "^", "D"]


def figure_matplotlib(plt, path, curves, mc):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.2), dpi=120, sharey=True)
    for k, c in enumerate(FANOUTS):
        for j, ax in enumerate(axes):
            ax.plot(SHARES, curves[c][j], color="black", linestyle=STYLES[k],
                    marker=MARKS[k], markersize=3, markerfacecolor="white",
                    label="fanout C=%d" % c)
    for n, share in enumerate(MC_SHARES):
        lab = "Monte Carlo, C=%d" % MC_FANOUT if n == 0 else None
        for j, ax in enumerate(axes):
            ax.plot(share, mc[share][j], "x", color="black", markersize=9, label=lab)
    axes[0].set_title("Leaf counts", fontsize=10)
    axes[1].set_title("Middle-level totals", fontsize=10)
    for ax in axes:
        ax.set_xlabel("Share of budget spent on leaf level")
        ax.set_ylim(0, 1.05)
        ax.grid(True, color="0.85")
    axes[0].set_ylabel("Pooled variance / own-measurement variance")
    axes[1].legend(fontsize=7, loc="lower left")
    fig.suptitle(TITLE, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# Classic 5x7 bitmap font, column-major, bit 0 = top row.
FONT = {
    " ": (0x00, 0x00, 0x00, 0x00, 0x00), "(": (0x00, 0x1C, 0x22, 0x41, 0x00),
    ")": (0x00, 0x41, 0x22, 0x1C, 0x00), ",": (0x00, 0x50, 0x30, 0x00, 0x00),
    "-": (0x08, 0x08, 0x08, 0x08, 0x08), ".": (0x00, 0x60, 0x60, 0x00, 0x00),
    "/": (0x20, 0x10, 0x08, 0x04, 0x02), ":": (0x00, 0x36, 0x36, 0x00, 0x00),
    "=": (0x14, 0x14, 0x14, 0x14, 0x14),
    "0": (0x3E, 0x51, 0x49, 0x45, 0x3E), "1": (0x00, 0x42, 0x7F, 0x40, 0x00),
    "2": (0x42, 0x61, 0x51, 0x49, 0x46), "3": (0x21, 0x41, 0x45, 0x4B, 0x31),
    "4": (0x18, 0x14, 0x12, 0x7F, 0x10), "5": (0x27, 0x45, 0x45, 0x45, 0x39),
    "6": (0x3C, 0x4A, 0x49, 0x49, 0x30), "7": (0x01, 0x71, 0x09, 0x05, 0x03),
    "8": (0x36, 0x49, 0x49, 0x49, 0x36), "9": (0x06, 0x49, 0x49, 0x29, 0x1E),
    "A": (0x7E, 0x11, 0x11, 0x11, 0x7E), "B": (0x7F, 0x49, 0x49, 0x49, 0x36),
    "C": (0x3E, 0x41, 0x41, 0x41, 0x22), "D": (0x7F, 0x41, 0x41, 0x22, 0x1C),
    "E": (0x7F, 0x49, 0x49, 0x49, 0x41), "F": (0x7F, 0x09, 0x09, 0x01, 0x01),
    "G": (0x3E, 0x41, 0x41, 0x51, 0x32), "H": (0x7F, 0x08, 0x08, 0x08, 0x7F),
    "I": (0x00, 0x41, 0x7F, 0x41, 0x00), "J": (0x20, 0x40, 0x41, 0x3F, 0x01),
    "K": (0x7F, 0x08, 0x14, 0x22, 0x41), "L": (0x7F, 0x40, 0x40, 0x40, 0x40),
    "M": (0x7F, 0x02, 0x04, 0x02, 0x7F), "N": (0x7F, 0x04, 0x08, 0x10, 0x7F),
    "O": (0x3E, 0x41, 0x41, 0x41, 0x3E), "P": (0x7F, 0x09, 0x09, 0x09, 0x06),
    "Q": (0x3E, 0x41, 0x51, 0x21, 0x5E), "R": (0x7F, 0x09, 0x19, 0x29, 0x46),
    "S": (0x46, 0x49, 0x49, 0x49, 0x31), "T": (0x01, 0x01, 0x7F, 0x01, 0x01),
    "U": (0x3F, 0x40, 0x40, 0x40, 0x3F), "V": (0x1F, 0x20, 0x40, 0x20, 0x1F),
    "W": (0x7F, 0x20, 0x18, 0x20, 0x7F), "X": (0x63, 0x14, 0x08, 0x14, 0x63),
    "Y": (0x03, 0x04, 0x78, 0x04, 0x03), "Z": (0x61, 0x51, 0x49, 0x45, 0x43),
}
DASHES = [None, (10, 6), (10, 4, 2, 4), (2, 4)]   # matches STYLES order


def text_width(s, scale):
    return (len(s) * 6 - 1) * scale


class Canvas:
    """Grayscale raster canvas (0 = black, 255 = white)."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.pix = bytearray([255]) * (w * h)

    def px(self, x, y, v=0):
        x, y = int(round(x)), int(round(y))
        if 0 <= x < self.w and 0 <= y < self.h:
            self.pix[y * self.w + x] = v

    def fill(self, x0, y0, x1, y1, v):
        for y in range(int(y0), int(y1) + 1):
            for x in range(int(x0), int(x1) + 1):
                self.px(x, y, v)

    def line(self, x0, y0, x1, y1, v=0, width=1, dash=None, phase=0.0):
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        steps = max(1, int(math.ceil(length * 2)))
        total = sum(dash) if dash else 0
        off = (width - 1) / 2.0
        for k in range(steps + 1):
            t = k / steps
            if dash:
                pos = (phase + t * length) % total
                acc, on = 0, True
                for i, seg in enumerate(dash):
                    acc += seg
                    if pos < acc:
                        on = (i % 2 == 0)
                        break
                if not on:
                    continue
            x, y = x0 + t * dx, y0 + t * dy
            for ox in range(width):
                for oy in range(width):
                    self.px(x + ox - off, y + oy - off, v)
        return phase + length

    def marker(self, x, y, kind, r=4):
        x, y = int(round(x)), int(round(y))
        if kind == "x":
            r += 2
            self.line(x - r, y - r, x + r, y + r, 0, 2)
            self.line(x - r, y + r, x + r, y - r, 0, 2)
            return
        if kind == "s":
            r -= 1
        for dy in range(-r - 1, r + 2):
            for dx in range(-r - 1, r + 2):
                if kind == "o":
                    d = math.hypot(dx, dy)
                    inside, edge = d <= r + 0.3, d > r - 1.2
                elif kind == "s":
                    m = max(abs(dx), abs(dy))
                    inside, edge = m <= r, m >= r - 1
                elif kind == "D":
                    d = abs(dx) + abs(dy)
                    inside, edge = d <= r + 1, d >= r
                else:  # "^"
                    hw = (dy + r) / 2.0 + 0.5
                    inside = -r <= dy <= r and abs(dx) <= hw
                    edge = dy >= r - 1 or abs(dx) > hw - 1.5
                if inside:
                    self.px(x + dx, y + dy, 0 if edge else 255)

    def text(self, x, y, s, scale=2, v=0, vertical=False):
        for n, ch in enumerate(s.upper()):
            cols = FONT.get(ch, FONT[" "])
            for cx, bits in enumerate(cols):
                gx = n * 6 + cx
                for cy in range(7):
                    if (bits >> cy) & 1:
                        for sx in range(scale):
                            for sy in range(scale):
                                if vertical:
                                    self.px(x + cy * scale + sy, y - gx * scale - sx, v)
                                else:
                                    self.px(x + gx * scale + sx, y + cy * scale + sy, v)


def write_png(path, w, h, pix):
    raw = b"".join(b"\x00" + bytes(pix[y * w:(y + 1) * w]) for y in range(h))

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9))
           + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


def figure_fallback(path, curves, mc):
    w, h = 1200, 660
    left, right, top, bottom, gap = 120, 20, 90, 100, 40
    pw = (w - left - right - gap) // 2
    ph = h - top - bottom
    xmin, xmax, ymin, ymax = 0.05, 0.95, 0.0, 1.05
    cv = Canvas(w, h)

    cv.text((w - text_width(TITLE, 2)) // 2, 20, TITLE, 2)
    titles = ["Leaf counts", "Middle-level totals"]
    xlab = "Share of budget spent on leaf level"

    for j in range(2):
        x0, y0 = left + j * (pw + gap), top

        def to_px(xv, yv, x0=x0, y0=y0):
            return (x0 + (xv - xmin) / (xmax - xmin) * pw,
                    y0 + ph - (yv - ymin) / (ymax - ymin) * ph)

        # Grid and ticks.
        for k in range(1, 10, 2):
            xv = k / 10.0
            gx, _ = to_px(xv, 0.0)
            cv.line(gx, y0, gx, y0 + ph, 215)
            cv.line(gx, y0 + ph, gx, y0 + ph + 5, 0)
            lab = "%.1f" % xv
            cv.text(gx - text_width(lab, 2) / 2.0, y0 + ph + 10, lab, 2)
        for k in range(6):
            yv = 0.2 * k
            _, gy = to_px(xmin, yv)
            cv.line(x0, gy, x0 + pw, gy, 215)
            cv.line(x0 - 5, gy, x0, gy, 0)
            if j == 0:
                lab = "%.1f" % yv
                cv.text(x0 - 10 - text_width(lab, 2), gy - 7, lab, 2)

        # Curves.
        for k, c in enumerate(FANOUTS):
            pts = [to_px(sh, val) for sh, val in zip(SHARES, curves[c][j])]
            phase = 0.0
            for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
                phase = cv.line(ax, ay, bx, by, 0, 2, DASHES[k], phase)
            for px_, py_ in pts:
                cv.marker(px_, py_, MARKS[k])
        for share in MC_SHARES:
            mx, my = to_px(share, mc[share][j])
            cv.marker(mx, my, "x")

        # Frame and labels.
        cv.line(x0, y0, x0 + pw, y0)
        cv.line(x0, y0 + ph, x0 + pw, y0 + ph)
        cv.line(x0, y0, x0, y0 + ph)
        cv.line(x0 + pw, y0, x0 + pw, y0 + ph)
        cv.text(x0 + (pw - text_width(titles[j], 2)) / 2.0, y0 - 28, titles[j], 2)
        cv.text(x0 + (pw - text_width(xlab, 2)) / 2.0, y0 + ph + 45, xlab, 2)

        if j == 1:  # legend, lower left of the right panel
            entries = [("fanout C=%d" % c, DASHES[k], MARKS[k]) for k, c in enumerate(FANOUTS)]
            entries.append(("Monte Carlo, C=%d" % MC_FANOUT, "none", "x"))
            row = 26
            lw = 70 + max(text_width(e[0], 2) for e in entries) + 12
            lh = row * len(entries) + 12
            lx, ly = x0 + 12, y0 + ph - 12 - lh
            cv.fill(lx, ly, lx + lw, ly + lh, 255)
            cv.line(lx, ly, lx + lw, ly)
            cv.line(lx, ly + lh, lx + lw, ly + lh)
            cv.line(lx, ly, lx, ly + lh)
            cv.line(lx + lw, ly, lx + lw, ly + lh)
            for n, (lab, dash, mk) in enumerate(entries):
                cy = ly + 6 + row * n + row / 2.0
                if dash != "none":
                    cv.line(lx + 10, cy, lx + 55, cy, 0, 2, dash)
                cv.marker(lx + 32, cy, mk)
                cv.text(lx + 68, cy - 7, lab, 2)

    ylab = "Pooled variance / own variance"
    cv.text(28, top + ph // 2 + text_width(ylab, 2) // 2, ylab, 2, vertical=True)
    write_png(path, w, h, cv.pix)


def load_pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:  # matplotlib (or its numpy dependency) unavailable
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    rng = random.Random(SEED)
    os.makedirs(OUT, exist_ok=True)

    # Exact sweep: pooled variance divided by the node's own measurement variance.
    curves = {}
    for c in FANOUTS:
        lg, mg = [], []
        for share in SHARES:
            lv, mv, v = analytic(S, c, share)
            lg.append(lv / v[2])
            mg.append(mv / v[1])
        curves[c] = (lg, mg)

    # Closed form vs. explicit dense GLS inverse.
    check = max(dense_check(S, c, 0.5) for c in CHECK_FANOUTS)

    # Monte Carlo check at a few budget splits for one fanout.
    mc = {share: monte_carlo(S, MC_FANOUT, share, rng) for share in MC_SHARES}

    i5 = at(0.5)
    res = {
        "leaf_C2_s50": round(curves[2][0][i5], 4),
        "leaf_C50_s50": round(curves[50][0][i5], 4),
        "mid_C2_s50": round(curves[2][1][i5], 4),
        "mid_C50_s50": round(curves[50][1][i5], 4),
        "leaf_C10_s20": round(curves[10][0][at(0.2)], 4),
        "mid_C10_s80": round(curves[10][1][at(0.8)], 4),
        "exact_leaf_C10_s50": round(curves[10][0][i5], 4),
        "mc_leaf_C10_s50": round(mc[0.5][0], 4),
        "exact_mid_C10_s50": round(curves[10][1][i5], 4),
        "mc_mid_C10_s50": round(mc[0.5][1], 4),
        "n_trials": N_TRIALS,
        "seed": SEED,
    }
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=2)

    print("Toy illustration on synthetic data (tree: 1 root, %d middles, C leaves each)" % S)
    print("Ratio = variance after pooling all measurements / variance of own measurement")
    print("Leaf budget share 0.5:")
    for c in FANOUTS:
        print("  C=%3d  leaf ratio %.3f   middle ratio %.3f"
              % (c, curves[c][0][i5], curves[c][1][i5]))
    print("Closed form vs dense GLS inverse (C in %s, share 0.5): max abs diff %.1e"
          % (CHECK_FANOUTS, check))
    print("Monte Carlo check, C=%d, %d trials:" % (MC_FANOUT, N_TRIALS))
    for share in MC_SHARES:
        j = at(share)
        print("  share %.1f  leaf exact %.3f mc %.3f   middle exact %.3f mc %.3f"
              % (share, curves[MC_FANOUT][0][j], mc[share][0],
                 curves[MC_FANOUT][1][j], mc[share][1]))

    fig_path = os.path.join(OUT, "figure.png")
    plt = load_pyplot()
    if plt is not None:
        figure_matplotlib(plt, fig_path, curves, mc)
        how = "matplotlib"
    else:
        figure_fallback(fig_path, curves, mc)
        how = "built-in plotter (matplotlib not installed)"
    print("Wrote results/results.json and results/figure.png (figure via %s)" % how)


if __name__ == "__main__":
    main()
