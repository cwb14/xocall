"""Assembly-to-reference PAF (minimap2 -c --cs) -> collinear chains -> one-to-one callable track.

Callable bases of one assembly against the reference:
  1. primary alignments only (tp:A:P);
  2. each contig is decomposed into collinear chains (same chromosome and strand, monotonic in both
     coordinates, gaps <= MAX_CHAIN_GAP_BP), best first; chains with >= MIN_CHAIN_MATCHES matching bases
     on an analyzed chromosome are kept. This removes short off-chain hits of repeats to paralogs;
  3. only bases in match/mismatch blocks (no gaps) count;
  4. bases covered by more than one kept block on the reference, or on the contig, are removed
     (one-to-one).
Markers are the SNVs (cs mismatches) on the kept bases, each only if the alignment record that carries it
still covers its position after both masks (a contig base aligned twice in a tandem repeat must not count
through the other copy's block); indels are recorded but are not markers.
Output .npz, per chromosome with kept blocks: bs, be, bchain, bq (contig coordinate of the block's first
reference base; decreasing along the reference on the - strand), bstrand (+1/-1), snv_pos, snv_chain,
snv_ref, snv_alt (0-3 = ACGT, 4 other), ind_pos, ind_len (+ insertion, - deletion), ind_chain, het_pos
(empty: an assembly is one haplotype); plus track_kind = "assembly". All reference coordinates are
0-based half-open (PAF target start is 0-based). A table of kept chains goes to <out>.chains.tsv.
"""
import gzip
import logging
import os
import re

import numpy as np

from ..intervals import mask_multi, subtract
from ..refs import check_names
from . import _constants as K

log = logging.getLogger("xocall")

CS_RE = re.compile(r"(:[0-9]+)|(\*[a-z][a-z])|(\+[a-z]+)|(-[a-z]+)")
B2I = {"a": 0, "c": 1, "g": 2, "t": 3}
CHAIN_COLUMNS = ["chain", "contig", "contig_len", "chrom", "strand", "rstart", "rend", "qstart", "qend", "matches",
                 "aligned", "n_aln"]


def parse_cs(cs, ts, qs_fwd, strand):
    """Walk a cs:short string from reference position ts. Returns match/mismatch blocks [(r0, r1, q0)],
    SNVs [(r, ref base, alt base)] and indels [(r, signed length)]. q0 is the query offset in alignment
    order (along the aligned orientation of the query)."""
    r, q = ts, 0
    blocks, snv, ind = [], [], []
    bs = r
    bq = q
    for m in CS_RE.finditer(cs):
        g = m.lastindex
        t = m.group(g)
        if g == 1:
            n = int(t[1:])
            r += n
            q += n
        elif g == 2:
            snv.append((r, B2I.get(t[1], 4), B2I.get(t[2], 4)))
            r += 1
            q += 1
        elif g == 3:  # insertion in the query
            ln = len(t) - 1
            if r > bs:
                blocks.append((bs, r, bq))
            ind.append((r, ln))
            q += ln
            bs, bq = r, q
        else:  # deletion from the reference
            ln = len(t) - 1
            if r > bs:
                blocks.append((bs, r, bq))
            ind.append((r, -ln))
            r += ln
            bs, bq = r, q
    if r > bs:
        blocks.append((bs, r, bq))
    return blocks, snv, ind


def _open(path):
    with open(path, "rb") as fh:
        gz = fh.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rt") if gz else open(path)


def _cs_of(fields):
    return next((t[5:] for t in fields[12:] if t.startswith("cs:Z:")), None)


def read_paf(path):
    """Primary records of a PAF, without their cs strings (read again later for kept records only).
    Each record is a dict with the 12 PAF columns and `line`, its line index in the file. A PAF with no
    primary record (tp:A:P) is refused."""
    recs = []
    bad = 0
    with _open(path) as fh:
        for ln, line in enumerate(fh):
            f = line.rstrip("\n").split("\t")
            if len(f) < 12:
                bad += line.strip() != ""
                continue
            if "tp:A:P" not in f[12:]:
                continue
            cs = _cs_of(f)
            if cs is None:
                raise SystemExit(f"xocall: {path} has no cs tag (record of {f[0]}). Align with minimap2 -c --cs.")
            if "=" in cs:
                raise SystemExit(f"xocall: {path} has the long cs form; align with minimap2 --cs (short form).")
            try:
                recs.append(dict(q=f[0], ql=int(f[1]), qs=int(f[2]), qe=int(f[3]), st=f[4], t=f[5], tl=int(f[6]),
                                 ts=int(f[7]), te=int(f[8]), nm=int(f[9]), al=int(f[10]), mq=int(f[11]), line=ln))
            except ValueError:
                bad += 1
    if bad:
        log.warning(f"{path}: {bad} malformed line(s) skipped")
    if not recs:
        raise SystemExit(f"xocall: {path} has no primary alignment (no record with the tag tp:A:P). Align the "
                         "assembly with minimap2 -c --cs, which marks primary alignments with tp:A:P.")
    return recs


def chain_records(recs, max_gap, tol, min_keep=0):
    """Best-first collinear chaining of one contig's alignments. Returns chains (lists of record indices in
    query order). Stops as soon as the best remaining chain has fewer than min_keep matching bases."""
    remaining = sorted(range(len(recs)), key=lambda i: (recs[i]["qs"], recs[i]["qe"]))
    chains = []
    while remaining:
        n = len(remaining)
        score = [0] * n
        prev = [-1] * n
        for j_, j in enumerate(remaining):
            rj = recs[j]
            score[j_] = rj["nm"]
            for i_ in range(j_ - 1, -1, -1):
                ri = recs[remaining[i_]]
                if ri["t"] != rj["t"] or ri["st"] != rj["st"]:
                    continue
                qgap = rj["qs"] - ri["qe"]
                if qgap > max_gap:
                    break
                if qgap < -tol:
                    continue
                if rj["st"] == "+":
                    tgap = rj["ts"] - ri["te"]
                else:
                    tgap = ri["ts"] - rj["te"]
                if tgap < -tol or tgap > max_gap:
                    continue
                if score[i_] + rj["nm"] > score[j_]:
                    score[j_] = score[i_] + rj["nm"]
                    prev[j_] = i_
        k = int(np.argmax(score))
        if score[k] < min_keep:
            break
        idx = []
        while k >= 0:
            idx.append(k)
            k = prev[k]
        idx.reverse()
        chains.append([remaining[i] for i in idx])
        rm = set(idx)
        remaining = [x for i, x in enumerate(remaining) if i not in rm]
    return chains


def _cat(parts, ncol):
    return np.concatenate(parts) if parts else np.zeros((0, ncol), dtype=np.int64)


def paf_to_track(paf: str, chroms: list[str], out_npz: str) -> dict:
    """Build the one-to-one callable track of an assembly from its PAF against the reference (see module
    docstring). chroms: the analyzed chromosome names. Returns {chrom: callable bp} for every chrom."""
    recs = read_paf(paf)
    want = set(chroms)
    targets = {r["t"] for r in recs}
    if recs and not targets & want:
        check_names(want, targets, paf)
    log.debug(f"{paf}: {len(recs)} primary records")
    bycontig = {}
    for i, r in enumerate(recs):
        bycontig.setdefault(r["q"], []).append(i)

    # chain selection: records on other sequences (unplaced scaffolds) compete but their chains are dropped
    chain_rows = []
    kept = {}           # PAF line -> (chain id, record)
    chain_lines = []    # per chain id: PAF lines of its records, in chain order
    n_ch = dropped_bp = kept_bp = 0
    for q, idxs in bycontig.items():
        sub = [recs[i] for i in idxs]
        for ch in chain_records(sub, K.MAX_CHAIN_GAP_BP, K.CHAIN_OVERLAP_TOL_BP, K.MIN_CHAIN_MATCHES):
            nm = sum(sub[i]["nm"] for i in ch)
            t = sub[ch[0]]["t"]
            if nm < K.MIN_CHAIN_MATCHES or t not in want:
                dropped_bp += sum(sub[i]["al"] for i in ch)
                continue
            cid = n_ch
            n_ch += 1
            alsum = sum(sub[i]["al"] for i in ch)
            chain_rows.append((cid, q, sub[ch[0]]["ql"], t, sub[ch[0]]["st"], min(sub[i]["ts"] for i in ch),
                               max(sub[i]["te"] for i in ch), min(sub[i]["qs"] for i in ch),
                               max(sub[i]["qe"] for i in ch), nm, alsum, len(ch)))
            kept_bp += alsum
            chain_lines.append([sub[i]["line"] for i in ch])
            for i in ch:
                kept[sub[i]["line"]] = (cid, sub[i])
    del recs, bycontig
    log.debug(f"chains kept: {n_ch}; aligned {kept_bp / 1e6:.1f} Mb kept, {dropped_bp / 1e6:.1f} Mb in short or "
              "unanalyzed chains dropped")

    # second pass: cs strings of kept records only
    parsed = {}
    with _open(paf) as fh:
        for ln, line in enumerate(fh):
            if ln not in kept:
                continue
            cid, r = kept[ln]
            bl, sn, ind = parse_cs(_cs_of(line.rstrip("\n").split("\t")), r["ts"], r["qs"], r["st"])
            b = s = x = None
            if bl:
                b = np.asarray(bl, dtype=np.int64)
                cq = r["qs"] + b[:, 2] if r["st"] == "+" else r["qe"] - 1 - b[:, 2]
                b = np.column_stack([b[:, 0], b[:, 1], np.full(len(b), cid), cq,
                                     np.full(len(b), 1 if r["st"] == "+" else -1), np.full(len(b), ln)])
            if sn:
                s = np.asarray(sn, dtype=np.int64)
                s = np.column_stack([s[:, 0], np.full(len(s), cid), s[:, 1], s[:, 2], np.full(len(s), ln)])
            if ind:
                x = np.asarray(ind, dtype=np.int64)
                x = np.column_stack([x[:, 0], x[:, 1], np.full(len(x), cid)])
            parsed[ln] = (r["t"], b, s, x)
    # per chromosome in chain order, then record order
    per = {c: {"b": [], "s": [], "i": []} for c in chroms}
    for lines in chain_lines:
        for ln in lines:
            t, b, s, x = parsed.pop(ln)
            for key, a in (("b", b), ("s", s), ("i", x)):
                if a is not None:
                    per[t][key].append(a)
    chain_q = {row[0]: row[1] for row in chain_rows}
    b_all = {c: _cat(per[c]["b"], 6) for c in chroms}   # r0, r1, chain, contig pos, strand, record

    # contig-side one-to-one: contig bases aligned by more than one kept block
    q_iv = {}
    for c in chroms:
        b = b_all[c]
        q0 = np.where(b[:, 4] == 1, b[:, 3], b[:, 3] - (b[:, 1] - b[:, 0]) + 1)
        for cid in np.unique(b[:, 2]):
            m = b[:, 2] == cid
            q_iv.setdefault(chain_q[int(cid)], []).append((q0[m], q0[m] + (b[m, 1] - b[m, 0])))
    q_mask = {}
    for q, ivs in q_iv.items():
        ms, me = mask_multi(np.concatenate([a for a, _ in ivs]), np.concatenate([z for _, z in ivs]))
        if ms.size:
            q_mask[q] = (ms, me)

    out = {}
    cal = {}
    for c in chroms:
        b = b_all[c]
        if b.shape[0] == 0:
            cal[c] = 0
            continue
        rows = [b]
        flag = np.array([chain_q[int(k)] in q_mask for k in b[:, 2]], dtype=bool)
        if flag.any():
            rows = [b[~flag]]
            fb = b[flag]
            for q in sorted({chain_q[int(k)] for k in np.unique(fb[:, 2])}):
                g = fb[np.array([chain_q[int(k)] == q for k in fb[:, 2]], dtype=bool)]
                r0, r1, plus = g[:, 0], g[:, 1], g[:, 4] == 1
                q0 = np.where(plus, g[:, 3], g[:, 3] - (r1 - r0) + 1)
                q1 = q0 + (r1 - r0)
                ks, ke, kp = subtract(q0, q1, *q_mask[q])
                pl = plus[kp]
                ra = np.where(pl, r0[kp] + (ks - q0[kp]), r0[kp] + (q1[kp] - ke))
                cqn = np.where(pl, ks, ke - 1)
                rows.append(np.column_stack([ra, ra + (ke - ks), g[kp, 2], cqn, g[kp, 4], g[kp, 5]]))
        b = np.concatenate(rows)
        # reference-side one-to-one
        ms, me = mask_multi(b[:, 0], b[:, 1])
        ks, ke, kp = subtract(b[:, 0], b[:, 1], ms, me)
        st = b[kp, 4]
        cq = np.where(st == 1, b[kp, 3] + (ks - b[kp, 0]), b[kp, 3] - (ks - b[kp, 0]))
        o = np.argsort(ks, kind="stable")
        bs, be, bc, br = ks[o], ke[o], b[kp, 2][o], b[kp, 5][o]
        out[f"{c}|bs"], out[f"{c}|be"], out[f"{c}|bchain"] = bs, be, bc
        out[f"{c}|bq"] = cq[o]
        out[f"{c}|bstrand"] = st[o].astype(np.int8)
        cal[c] = int((ke - ks).sum())
        # SNVs inside a surviving piece of their own record (blocks are disjoint on the reference now)
        s = _cat(per[c]["s"], 5)
        if s.size:
            s = s[np.argsort(s[:, 0], kind="stable")]
            i = np.searchsorted(bs, s[:, 0], side="right") - 1
            j = np.maximum(i, 0)
            s = s[(i >= 0) & (s[:, 0] < be[j]) & (br[j] == s[:, 4])]
        out[f"{c}|snv_pos"] = s[:, 0]
        out[f"{c}|snv_chain"] = s[:, 1]
        out[f"{c}|snv_ref"] = s[:, 2].astype(np.int8)
        out[f"{c}|snv_alt"] = s[:, 3].astype(np.int8)
        ind = _cat(per[c]["i"], 3)
        if ind.size:
            ind = ind[np.argsort(ind[:, 0], kind="stable")]
        out[f"{c}|ind_pos"], out[f"{c}|ind_len"], out[f"{c}|ind_chain"] = ind[:, 0], ind[:, 1], ind[:, 2]
        out[f"{c}|het_pos"] = np.zeros(0, dtype=np.int64)
        log.debug(f"{c}\tcallable={cal[c] / 1e6:.2f} Mb\tSNVs={len(s)}\tindels={len(ind)}\t"
                  f"multi_masked={(me - ms).sum() / 1e6:.2f} Mb")
    out["track_kind"] = np.array("assembly")
    tmp = out_npz + ".tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, out_npz)
    stem = out_npz[:-4] if out_npz.endswith(".npz") else out_npz
    with open(stem + ".chains.tsv", "w") as fh:
        fh.write("\t".join(CHAIN_COLUMNS) + "\n")
        for row in chain_rows:
            fh.write("\t".join(map(str, row)) + "\n")
    log.info(f"{os.path.basename(paf)}: {n_ch} chains, {sum(cal.values()) / 1e6:.1f} Mb callable")
    return cal
