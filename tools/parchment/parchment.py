"""Morrowind's bare splash sheet, recovered from its own splash screens: what most of them show at a place is the paper.
  python3 parchment.py <xbox splash dir (46422, 512 px)> <game's Splash dir (1024 px)> <fine paper 50973 .png> <out dir>
The Xbox screens (67) say which colour is paper, the game's own (11) have the detail wherever the paper is free."""
import glob, os, sys, time
import numpy as np
from multiprocessing import Pool
from PIL import Image
from scipy import ndimage as nd
S = 1024
blur = lambda a, s: nd.gaussian_filter(a, (s, s, 0) if a.ndim == 3 else s, mode='nearest')
def load(f): return np.asarray(Image.open(f).convert('RGB'))
def size(a, w, h): return np.dstack([np.asarray(Image.fromarray(a[..., i].astype(np.float32)).resize((w, h), Image.BICUBIC)) for i in range(3)])
def mode(A, it=6, s=13.0):
    A = A.astype(np.float32); c = np.median(A, 0)
    for _ in range(it):
        w = np.exp(-((A - c) ** 2).sum(-1, keepdims=True) / (2 * s * s)); c = (A * w).sum(0) / np.maximum(w.sum(0), 1e-3)
    return np.dstack([c, w.sum(0)])
def strips(pool, A): return np.concatenate(pool.map(mode, np.array_split(A, 48, 1)))
def near(job):                    # how much one of the game's screens is paper, and what it adds there
    p, ref = job; p = p.astype(np.float32); d = p - ref
    e = np.sqrt(blur((blur(d, 1.2) ** 2).sum(-1), 2.5)); e = np.maximum(e, 0.8 * nd.maximum_filter(e, 5))
    w = np.exp(-np.clip(e - 7, 0, None) ** 2 / (2 * 3.0 ** 2)) + 1e-9
    return w[..., None] * d, w
def widen(a, fine, W=3840, H=2160, stretch=1.10):
    """The 4:3 sheet for a wide screen: its left part and its right part, both edges whole, joined where they are most alike."""
    w = int(H * 4 / 3 * stretch); up = size(a, w, H); shift = W - w
    lo = blur(size(a, w // 8, H // 8), 6)                            # what is compared: colours, not grain
    L, R = lo[:, shift // 8:], lo[:, :lo.shape[1] - shift // 8]; n = min(L.shape[1], R.shape[1]); L, R = L[:, :n], R[:, :n]
    cost = blur(((L - R) ** 2).sum(-1), 2) + 1; x = np.arange(n); cost += 3 * np.abs(x - n / 2) ** 2 / n
    acc = cost.copy()                                                # the cheapest way down
    for y in range(1, len(acc)): acc[y] += np.minimum(np.minimum(np.r_[1e9, acc[y - 1, :-1]], acc[y - 1]), np.r_[acc[y - 1, 1:], 1e9])
    cut = np.zeros(len(acc), int); cut[-1] = acc[-1].argmin()
    for y in range(len(acc) - 2, -1, -1): b = max(0, cut[y + 1] - 1); cut[y] = b + acc[y, b:cut[y + 1] + 2].argmin()
    line = np.interp(np.arange(H), np.arange(len(cut)) * 8 + 4, nd.gaussian_filter1d(cut.astype(float), 2) * 8) + shift
    left, right = np.zeros((H, W, 3), np.float32), np.zeros((H, W, 3), np.float32)
    left[:, :w] = up; left[:, w:] = up[:, -1:]; right[:, shift:] = up; right[:, :shift] = up[:, :1]
    d = np.arange(W)[None] - line[:, None]; step = lambda s: (1 / (1 + np.exp(np.clip(-d / s, -40, 40))))[..., None].astype(np.float32)
    low = blur(up, 10); lowL, lowR = blur(left, 10), blur(right, 10)
    # colours and stains: one sheet, its middle drawn out (nothing appears twice); the grain: joined along the line
    x = np.arange(W); u = np.clip((x / W - .18) / .64, 0, 1); at = np.clip(x - shift * u * u * (3 - 2 * u), 0, w - 1.001); i = at.astype(int); k = (at - i)[None, :, None].astype(np.float32)
    img = low[:, i] * (1 - k) + low[:, i + 1] * k + (left - lowL) * (1 - step(9)) + (right - lowR) * step(9)
    # the finest fibres, which a 1024 px picture cannot hold
    g = fine[:H, :W].mean(-1); g = g - blur(g, 2.2); g /= g.std() + 1e-6
    lum = blur(img.mean(-1), 6)
    return img * (1 + 0.055 * np.clip(g, -3, 3) * np.clip(lum / 60, 0, 1))[..., None]
def main(xbox, game, fine, out):
    t = time.time()
    X = np.stack([load(f) for f in sorted(glob.glob(xbox + '/*.dds'))]); P = np.stack([load(f) for f in sorted(glob.glob(game + '/*.tga'))])
    with Pool(12) as pool:
        c = strips(pool, X); p = strips(pool, P)
        x = size(c[..., :3], S, S); pc = p[..., :3]
        # the Xbox pictures' tones -> the game's
        ok = (p[..., 3] > 5) & (np.abs(blur(x - pc, 4)).sum(-1) < 30)
        for i in range(3): x[..., i] = np.polyval(np.polyfit(x[..., i][ok], pc[..., i][ok], 1), x[..., i])
        # the word "LOADING": the same on every Xbox screen
        box = np.zeros((S, S), np.float32); box[int(.845 * S):int(.925 * S), int(.705 * S):int(.925 * S)] = 1; box = blur(box, 5)[..., None]
        ref = x * (1 - box) + pc * box
        num = np.zeros_like(ref); den = np.zeros((S, S), np.float32)
        for a, w in pool.imap_unordered(near, [(q, ref) for q in P]): num += a; den += w
    detail = num / den[..., None]; have = np.clip(den / 1.0, 0, 1)
    have[int(.03 * S):int(.27 * S), :int(.58 * S)] = 0          # the logo and its thin lines: the same on all of the game's
    have = blur(have, 1.5)[..., None]
    # where none of them is free: the grain of a bare place elsewhere
    hp = (detail - blur(detail, 3)) * (have > .98); bare = blur((have[..., 0] > .98).astype(np.float32), 1.5) * (have[..., 0] > .98)
    lack = np.zeros_like(hp); got = np.zeros((S, S), np.float32)
    for dy, dx in ((0, 0), (170, 90), (-210, 40), (60, 300), (330, -150), (-90, -340), (450, 20), (-400, 260), (120, 480), (520, 510), (250, -420)):
        w = np.roll(bare, (dy, dx), (0, 1)) * (1 - got); lack += np.roll(hp, (dy, dx), (0, 1)) * w[..., None]; got += w
    sheet = ref + detail * have + lack * (1 - have)
    print('paper free in the game\'s files: %.1f%%, %.1f s' % (100 * (have > .5).mean(), time.time() - t))
    Image.fromarray(np.clip(sheet, 0, 255).astype(np.uint8)).save(out + '/sheet.png')
    wide = widen(sheet, load(fine).astype(np.float32)); print('%.1f s' % (time.time() - t))
    Image.fromarray(np.clip(wide + np.random.default_rng(1).uniform(-.5, .5, wide.shape), 0, 255).round().astype(np.uint8)).save(out + '/Background01.png', compress_level=1)
if __name__ == '__main__': main(*sys.argv[1:5])
