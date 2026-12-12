"""Independent 3GPP conformance check of the native NR PUSCH transmit side.

Compares the JSON written by `nr_uplink_spec_dump` (native/tools/
nr_uplink_spec_dump.cpp) with a reference written here directly from the
specification text, without reusing any native table or helper:

- TS 38.211 V19.1.0: Gold sequence (5.2.1), QPSK..256-QAM mapping (5.1.3-5.1.6),
  PUSCH DM-RS sequence, c_init and enhanced type-1 mapping (6.4.1.1.1.1,
  6.4.1.1.3, Tables 6.4.1.1.3-1 and -4), PUSCH scrambling (6.3.1.1).
- TS 38.212 V15.2.0: CRC16 (5.1), segmentation and K_b (5.2.2), lifting sets
  and base graphs (5.3.2, Tables 5.3.2-1..-3, parsed from the PDF text),
  LDPC encoding/parity (5.3.2), RV0 bit selection (5.4.2.1), bit interleaving
  (5.4.2.2), UL-SCH CRC and base-graph selection (6.2.1, 6.2.2).
- TS 38.214 V15.3.0: MCS Tables 5.1.3.1-1/-2 (with the spectral-efficiency
  column as a transcription check), TBS (6.1.4.2 via 5.1.3.2, Table 5.1.3.2-1
  parsed from the PDF text) and the PUSCH/DM-RS EPRE ratio (Table 6.2.2-1).

The 32- and 64-port DM-RS (inter-pair Walsh cover over 2 or 4 double-symbol
pairs; pair positions 2/10 and 2/5/8/11) is not in the standard. It is
checked against its documented definition and reported separately.

Configuration assumptions (stated, not inferred): DM-RS c_init uses the
"otherwise" branch of 6.4.1.1.1.1 (dmrs-Uplink not provided, n_SCID = 0),
dmrs-TypeEnh configured, mapping type A with dmrs-TypeA-Position pos2,
two CDM groups without data, transform precoding disabled, one layer and one
codeword per UE (q = 0), I_LBRM = 0, RV0, xOverhead not configured.

Usage:
    python -I scripts/campaigns/nr_spec_conformance.py DUMP.json --spec-dir DIR [--out OUT.json]
    python -I scripts/campaigns/nr_spec_conformance.py --self-test

DIR must hold ts_138212v150200p.pdf and ts_138214v150300p.pdf (converted with
Poppler or MiKTeX/Xpdf `pdftotext -layout`). The TS 38.211 items are transcribed
from V19.1.0 pages 97-102 because its equations do not survive text extraction.
Exit status 0 only when every standard check passes.

Copyright (c) 2026 Panos N. Alevizos
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Licensed under the PolyForm Noncommercial License 1.0.0:
https://polyformproject.org/licenses/noncommercial/1.0.0
Noncommercial use only; commercial use requires a separate licence from the author.
"""
from pathlib import Path
import argparse
import collections
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile

# ---------------------------------------------------------------------------
# Spec text helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def pdftotext_info() -> dict:
    exe = shutil.which('pdftotext')
    proc = subprocess.run(['pdftotext', '-v'], capture_output=True, text=True)
    raw = (proc.stderr or proc.stdout or '').strip()
    first = raw.splitlines()[0].strip() if raw else 'unknown'
    return {'executable': exe, 'version': first}


def pdf_layout_text(pdf: Path) -> list:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'spec.txt'
        subprocess.run(['pdftotext', '-layout', str(pdf), str(out)], check=True)
        return out.read_text(encoding='utf-8', errors='replace').split('\n')


def _tokens(line):
    return [(m.start(), int(m.group())) for m in re.finditer(r'\d+', line)]


def parse_base_graphs(lines):
    """TS 38.212 Tables 5.3.2-2/-3 as {bg: [(row, col, V_0..V_7)]} from layout text.

    The tables are printed in two side-by-side halves per page; each half
    flows down its own column across pages. Entries are read per half, a new
    row starts whenever the column index does not increase, and entries split
    over two text lines are reassembled by horizontal position.
    """
    def first(text, start=0):
        return next(i for i, line in enumerate(lines) if i >= start and text in line)
    b1 = first('Table 5.3.2-2: LDPC base graph 1')
    b2 = first('Table 5.3.2-3: LDPC base graph 2', b1)
    end = next(i for i, line in enumerate(lines) if i > b2 and line.startswith('5.3.3 '))

    def parse(block):
        pages, current = [], []
        for line in block:
            if 'ETSI TS 138 212' in line:
                pages.append(current)
                current = []
            else:
                current.append(line)
        pages.append(current)
        halves = {'L': [], 'R': []}
        for page in pages:
            geometry = collections.Counter((t[0][0], t[-9][0]) for t in map(_tokens, page) if len(t) == 18)
            if not geometry:
                continue
            (left, right), _ = geometry.most_common(1)[0]
            pending = {'L': None, 'R': None}
            for line in page:
                tokens = _tokens(line)
                if not tokens or re.search(r'[A-Za-z]', line):
                    continue
                for side, low, high, column in (('L', -1, right - 3, left), ('R', right - 3, 10 ** 6, right)):
                    own = [t for t in tokens if low < t[0] < high]
                    columns = [t for t in own if abs(t[0] - column) <= 1]
                    values = [t for t in own if t[0] > column + 1]
                    if side == 'L' and len(values) > 8:
                        values = values[:8]  # the remainder is the right half's row index
                    if columns and len(values) >= 8:
                        halves[side].append((columns[0][1], [v for _, v in values[:8]]))
                    elif columns:
                        pending[side] = (columns[0][1], list(values))
                    elif pending[side] is not None and values:
                        col, acc = pending[side]
                        acc += values
                        if len(acc) > 8:
                            raise ValueError('overfull split base-graph entry: ' + line)
                        if len(acc) == 8:
                            halves[side].append((col, [v for _, v in sorted(acc)]))
                            pending[side] = None
                    elif len(values) >= 8:
                        raise ValueError('base-graph values without a column: ' + line)
            if pending != {'L': None, 'R': None}:
                raise ValueError('unfinished split base-graph entry')
        rows, row, last = [], -1, 10 ** 9
        for col, values in halves['L'] + halves['R']:
            if col <= last:
                row += 1
            rows.append((row, col, tuple(values)))
            last = col
        return rows
    return {1: parse(lines[b1:b2]), 2: parse(lines[b2:end])}


def parse_tbs_table(lines):
    """TS 38.214 Table 5.1.3.2-1 as a strictly validated list of 93 TBS values."""
    start = next(i for i, line in enumerate(lines) if 'Table 5.1.3.2-1: TBS for' in line)
    pairs = {}
    for line in lines[start + 1:start + 60]:
        stripped = line.lstrip()
        if stripped.startswith('4)') or (re.search(r'N\s*inf\s*o', stripped) and '>' in stripped):
            break
        if not stripped or not re.fullmatch(r'[\d\s]+', stripped):
            continue
        values = [int(v) for v in re.findall(r'\d+', stripped)]
        if len(values) % 2 == 0 and values:
            for k in range(0, len(values), 2):
                idx, tbs = values[k], values[k + 1]
                if idx in pairs and pairs[idx] != tbs:
                    raise ValueError(f'conflicting TBS entry for index {idx}: {pairs[idx]} vs {tbs}')
                pairs[idx] = tbs
    if list(sorted(pairs)) != list(range(1, 94)):
        raise ValueError(f'expected TBS indices 1..93, got {len(pairs)} indices')
    out = [pairs[k] for k in range(1, 94)]
    if out[0] != 24 or out[-1] != 3824 or not all(a < b for a, b in zip(out, out[1:])):
        raise ValueError('TBS sequence failed endpoint or monotonicity validation')
    return out


def self_test_tbs_parser():
    """Regression test against MiKTeX/Xpdf `pdftotext -layout` trailing prose."""
    # Exact 93-entry TS 38.214 Table 5.1.3.2-1 followed by indented MiKTeX step-4 prose
    ref_tbs = [
        24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144,
        152, 160, 168, 176, 184, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352,
        368, 384, 408, 432, 456, 480, 504, 528, 552, 576, 608, 640, 672, 704, 736, 768,
        808, 848, 888, 928, 984, 1032, 1064, 1128, 1160, 1192, 1224, 1256, 1288, 1320,
        1352, 1416, 1480, 1544, 1608, 1672, 1736, 1800, 1864, 1928, 2024, 2088, 2152,
        2216, 2280, 2408, 2472, 2536, 2600, 2664, 2728, 2792, 2856, 2976, 3104, 3240,
        3368, 3496, 3624, 3752, 3824,
    ]
    synthetic = [
        '   Table 5.1.3.2-1: TBS for N_info <= 3824',
        '   Index   TBS     Index   TBS     Index   TBS     Index   TBS',
    ]
    for r in range(24):
        row = []
        for c in range(4):
            idx = c * 24 + r + 1
            if idx <= 93:
                row.append(f'{idx:5d} {ref_tbs[idx - 1]:6d}')
        synthetic.append('   ' + '   '.join(row))
    synthetic.extend([
        '',
        '   4) When N inf o > 3824, TBS is determined as follows.',
        '      n = floor(log2(N inf o - 24)) - 5, ties in step 4 are broken upward.',
        '   ETSI TS 138 214 V15.3.0 (2018-10)                                 26',
    ])
    parsed = parse_tbs_table(synthetic)
    assert parsed == ref_tbs, f'regression mismatch: len={len(parsed)}'
    assert tbs_reference(2, 2, 2, 120, parsed) == (288, 64), 'small-TBS regression failed'


# ---------------------------------------------------------------------------
# Reference implementations written from the specification text
# ---------------------------------------------------------------------------

def gold(c_init, length):
    """TS 38.211 5.2.1, N_c = 1600."""
    nc = 1600
    total = nc + length + 31
    x1 = [0] * total
    x2 = [0] * total
    x1[0] = 1
    for n in range(31):
        x2[n] = (c_init >> n) & 1
    for n in range(total - 31):
        x1[n + 31] = (x1[n + 3] + x1[n]) % 2
        x2[n + 31] = (x2[n + 3] + x2[n + 2] + x2[n + 1] + x2[n]) % 2
    return [(x1[n + nc] + x2[n + nc]) % 2 for n in range(length)]


def qam(bits):
    """TS 38.211 5.1.3 (QPSK), 5.1.4 (16-QAM), 5.1.5 (64-QAM), 5.1.6 (256-QAM)."""
    s = [1 - 2 * b for b in bits]
    q = len(bits)
    if q == 2:
        return complex(s[0], s[1]) / math.sqrt(2)
    if q == 4:
        return complex(s[0] * (2 - s[2]), s[1] * (2 - s[3])) / math.sqrt(10)
    if q == 6:
        return complex(s[0] * (4 - s[2] * (2 - s[4])), s[1] * (4 - s[3] * (2 - s[5]))) / math.sqrt(42)
    if q == 8:
        return complex(s[0] * (8 - s[2] * (4 - s[4] * (2 - s[6]))),
                       s[1] * (8 - s[3] * (4 - s[5] * (2 - s[7])))) / math.sqrt(170)
    raise ValueError(q)


# TS 38.214 V15.3.0 Table 5.1.3.1-1: (Q_m, R x 1024, spectral efficiency), I_MCS 0..28.
MCS_TABLE_1 = [
    (2, 120, 0.2344), (2, 157, 0.3066), (2, 193, 0.3770), (2, 251, 0.4902), (2, 308, 0.6016),
    (2, 379, 0.7402), (2, 449, 0.8770), (2, 526, 1.0273), (2, 602, 1.1758), (2, 679, 1.3262),
    (4, 340, 1.3281), (4, 378, 1.4766), (4, 434, 1.6953), (4, 490, 1.9141), (4, 553, 2.1602),
    (4, 616, 2.4063), (4, 658, 2.5703), (6, 438, 2.5664), (6, 466, 2.7305), (6, 517, 3.0293),
    (6, 567, 3.3223), (6, 616, 3.6094), (6, 666, 3.9023), (6, 719, 4.2129), (6, 772, 4.5234),
    (6, 822, 4.8164), (6, 873, 5.1152), (6, 910, 5.3320), (6, 948, 5.5547)]
# Table 5.1.3.1-2, I_MCS 0..27 (28..31 reserved).
MCS_TABLE_2 = [
    (2, 120, 0.2344), (2, 193, 0.3770), (2, 308, 0.6016), (2, 449, 0.8770), (2, 602, 1.1758),
    (4, 378, 1.4766), (4, 434, 1.6953), (4, 490, 1.9141), (4, 553, 2.1602), (4, 616, 2.4063),
    (4, 658, 2.5703), (6, 466, 2.7305), (6, 517, 3.0293), (6, 567, 3.3223), (6, 616, 3.6094),
    (6, 666, 3.9023), (6, 719, 4.2129), (6, 772, 4.5234), (6, 822, 4.8164), (6, 873, 5.1152),
    (8, 682.5, 5.3320), (8, 711, 5.5547), (8, 754, 5.8906), (8, 797, 6.2266), (8, 841, 6.5703),
    (8, 885, 6.9141), (8, 916.5, 7.1602), (8, 948, 7.4063)]


def tbs_reference(prbs, dmrs_symbols, qm, rate1024, tbs_table):
    """TS 38.214 6.1.4.2 + 5.1.3.2 steps 1-3; None when N_info > 3824 (step 4)."""
    n_re_prime = 12 * 14 - 12 * dmrs_symbols - 0   # two CDM groups without data, N_oh = 0
    n_re = min(156, n_re_prime) * prbs
    n_info = n_re * rate1024 / 1024 * qm * 1
    if n_info > 3824:
        return n_re, None
    n = max(3, math.floor(math.log2(n_info)) - 6)
    quantized = max(24, 2 ** n * math.floor(n_info / 2 ** n))
    return n_re, next(t for t in tbs_table if t >= quantized)


LIFTING_SETS = [  # TS 38.212 Table 5.3.2-1 (cross-checked against the parsed PDF text below)
    [2, 4, 8, 16, 32, 64, 128, 256], [3, 6, 12, 24, 48, 96, 192, 384], [5, 10, 20, 40, 80, 160, 320],
    [7, 14, 28, 56, 112, 224], [9, 18, 36, 72, 144, 288], [11, 22, 44, 88, 176, 352],
    [13, 26, 52, 104, 208], [15, 30, 60, 120, 240]]


def crc16(bits):
    """TS 38.212 5.1, g_CRC16(D) = D^16 + D^12 + D^5 + 1, zero initial state."""
    poly = [16, 12, 5, 0]
    register = list(bits) + [0] * 16
    for i in range(len(bits)):
        if register[i]:
            for p in poly:
                register[i + 16 - p] ^= 1
    return register[len(bits):]


def coding_reference(a_bits, qm, rate1024, E, rnti, n_id, graphs):
    A = len(a_bits)
    # 6.2.1: CRC16 when A <= 3824.
    assert A <= 3824
    b = list(a_bits) + crc16(a_bits)
    B = len(b)
    # 6.2.2 base-graph selection with R from the MCS table.
    R = rate1024 / 1024
    bg = 2 if (A <= 292 or (A <= 3824 and R <= 0.67) or R <= 0.25) else 1
    # 5.2.2 segmentation: B <= K_cb gives one block and L = 0.
    kcb = 8448 if bg == 1 else 3840
    assert B <= kcb
    k_prime = B
    if bg == 1:
        kb = 22
    else:
        kb = 10 if B > 640 else 9 if B > 560 else 8 if B > 192 else 6
    zc = min(z for s in LIFTING_SETS for z in s if kb * z >= k_prime)
    i_ls = next(i for i, s in enumerate(LIFTING_SETS) if zc in s)
    K = (22 if bg == 1 else 10) * zc
    columns, N = (68, 66 * zc) if bg == 1 else (52, 50 * zc)
    c = b + [None] * (K - k_prime)  # filler bits = <NULL>
    return dict(A=A, B=B, bg=bg, Z=zc, i_ls=i_ls, K=K, N=N, columns=columns, c=c, kb=kb,
                graph=graphs[bg], qm=qm, E=E, rnti=rnti, n_id=n_id)


def parity_ok(word, ref):
    """5.3.2: H [c; w] = 0, each V_ij -> identity shifted right by V_ij mod Z_c."""
    z = ref['Z']
    rows = collections.defaultdict(list)
    for row, col, shifts in ref['graph']:
        rows[row].append((col, shifts[ref['i_ls']] % z))
    for row, entries in rows.items():
        for r in range(z):
            parity = 0
            for col, p in entries:
                parity ^= word[col * z + (r + p) % z]
            if parity:
                return False
    return True


def rate_match_interleave(word, ref):
    """5.4.2.1 (RV0, k0 = 0, N_cb = N) and 5.4.2.2; returns (f, mother-word index of f)."""
    z, K, B, N, E, qm = ref['Z'], ref['K'], ref['B'], ref['N'], ref['E'], ref['qm']
    d_index = [k for k in range(2 * z, 2 * z + N)]  # d_{k-2Z} = c_k / w_{k-K}
    null = set(range(B, K))
    e_index, j = [], 0
    while len(e_index) < E:
        position = d_index[j % N]
        if position not in null:
            e_index.append(position)
        j += 1
    f_index = [0] * E
    for jj in range(E // qm):
        for i in range(qm):
            f_index[i + jj * qm] = e_index[i * (E // qm) + jj]
    return [word[p] for p in f_index], f_index


# TS 38.211 Table 6.4.1.1.3-1 (configuration type 1): (lambda, Delta, w_f(0..3), w_t(0..1)).
J = 1j
DMRS_TYPE1 = [
    (0, 0, (1, 1, 1, 1), (1, 1)), (0, 0, (1, -1, 1, -1), (1, 1)),
    (1, 1, (1, 1, 1, 1), (1, 1)), (1, 1, (1, -1, 1, -1), (1, 1)),
    (0, 0, (1, 1, 1, 1), (1, -1)), (0, 0, (1, -1, 1, -1), (1, -1)),
    (1, 1, (1, 1, 1, 1), (1, -1)), (1, 1, (1, -1, 1, -1), (1, -1)),
    (0, 0, (1, J, -1, -J), (1, 1)), (0, 0, (1, -J, -1, J), (1, 1)),
    (1, 1, (1, J, -1, -J), (1, 1)), (1, 1, (1, -J, -1, J), (1, 1)),
    (0, 0, (1, J, -1, -J), (1, -1)), (0, 0, (1, -J, -1, J), (1, -1)),
    (1, 1, (1, J, -1, -J), (1, -1)), (1, 1, (1, -J, -1, J), (1, -1))]


def dmrs_reference(case):
    """6.4.1.1.1.1 + 6.4.1.1.3 (dmrs-TypeEnh, type 1), beta = 10^(3/20) (TS 38.214 Table 6.2.2-1).

    Pairs: one pair at l0 = 2 (standard); two pairs at {2, 10} (Table 6.4.1.1.3-4,
    double-symbol, type A, d = 14, pos1); four pairs at {2, 5, 8, 11} (extension).
    Ports p >= 16 (extension) reuse base port p mod 16 with sign
    (-1)^popcount((p // 16) & pair).
    """
    pairs = case['dmrs_symbols'] // 2
    starts = {1: [2], 2: [2, 10], 4: [2, 5, 8, 11]}[pairs]
    slots = {1: 20, 2: 40, 3: 80}[case['numerology']]
    assert 0 <= case['slot'] < slots
    beta = 10 ** (3 / 20)
    sc = 12 * case['prbs']
    first = 12 * case['first_prb']
    n_id = case['n_id']
    out = [[0j] * case['users'] for _ in range(case['dmrs_symbols'] * sc)]
    symbols = []
    for pair, l_bar in enumerate(starts):
        for l_prime in (0, 1):
            l = l_bar + l_prime
            symbols.append(l)
            row0 = (2 * pair + l_prime) * sc
            c_init = (2 ** 17 * (14 * case['slot'] + l + 1) * (2 * n_id + 1) + 2 * n_id + 0) % 2 ** 31
            m_max = (first + sc) // 2 + 8
            c = gold(c_init, 2 * m_max)
            r = [complex(1 - 2 * c[2 * m], 1 - 2 * c[2 * m + 1]) / math.sqrt(2) for m in range(m_max)]
            for port in range(case['users']):
                lam, delta, wf, wt = DMRS_TYPE1[port % 16]
                sign = -1 if bin((port // 16) & pair).count('1') % 2 else 1
                n = 0
                while 8 * n + delta < first + sc:
                    for kp in range(4):
                        k = 8 * n + 2 * kp + delta
                        if first <= k < first + sc:
                            out[row0 + k - first][port] = beta * wf[kp] * wt[l_prime] * r[4 * n + kp] * sign
                    n += 1
    return out, symbols


# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('dump', type=Path, nargs='?')
    parser.add_argument('--spec-dir', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--self-test', action='store_true',
                        help='Run internal regression tests (including MiKTeX TBS extraction) and exit.')
    args = parser.parse_args()
    self_test_tbs_parser()
    if args.self_test:
        print('PASS self-test: MiKTeX/Poppler TBS table parser regression (93 entries, 24..3824)')
        return 0
    if args.dump is None or args.spec_dir is None:
        parser.error('dump and --spec-dir are required unless --self-test is given')
    native = json.loads(args.dump.read_text())
    results = collections.OrderedDict()

    def record(name, ok, detail='', standard=True):
        results[name] = {'pass': bool(ok), 'standard': standard, 'detail': detail}
        print(('PASS ' if ok else 'FAIL ') + ('' if standard else '[extension] ') + name + (': ' + detail if detail else ''))

    pdf_212 = args.spec_dir / 'ts_138212v150200p.pdf'
    pdf_214 = args.spec_dir / 'ts_138214v150300p.pdf'
    t212 = pdf_layout_text(pdf_212)
    t214 = pdf_layout_text(pdf_214)

    # --- spec text parses -------------------------------------------------
    graphs = parse_base_graphs(t212)
    record('TS 38.212 Table 5.3.2-2 parse (BG1)', len(graphs[1]) == 316 and graphs[1][-1][0] == 45
           and len({e[1] for e in graphs[1]}) == 68, f'{len(graphs[1])} entries, 46 rows, 68 columns')
    record('TS 38.212 Table 5.3.2-3 parse (BG2)', len(graphs[2]) == 197 and graphs[2][-1][0] == 41
           and len({e[1] for e in graphs[2]}) == 52, f'{len(graphs[2])} entries, 42 rows, 52 columns')
    table_text = ' '.join(t212[next(i for i, l in enumerate(t212) if 'Table 5.3.2-1: Sets of LDPC lifting size' in l):][:30])
    parsed_sets = [[int(v) for v in s.split(',')] for s in re.findall(r'\{([\d, ]+)\}', table_text)][:8]
    record('TS 38.212 Table 5.3.2-1 lifting sets', parsed_sets == LIFTING_SETS, '8 sets, 51 sizes')
    tbs_table = parse_tbs_table(t214)
    record('TS 38.214 Table 5.1.3.2-1 parse', len(tbs_table) == 93 and tbs_table[0] == 24 and tbs_table[-1] == 3824
           and all(a < b for a, b in zip(tbs_table, tbs_table[1:])), f'{len(tbs_table)} entries')
    epre = any(re.search(r'^\s*2\s+-3 dB\s+-3 dB', l) for l in t214)
    record('TS 38.214 Table 6.2.2-1: 2 CDM groups without data -> -3 dB (type 1)', epre)

    # --- MCS -----------------------------------------------------------------
    for name, table, key in (('5.1.3.1-1', MCS_TABLE_1, 'mcs_table1'), ('5.1.3.1-2', MCS_TABLE_2, 'mcs_table2')):
        se_ok = all(abs(q * r / 1024 - se) <= 0.5e-4 + 1e-12 for q, r, se in table)  # 4-decimal column
        record(f'TS 38.214 Table {name} transcription vs its spectral-efficiency column', se_ok)
        same = [list(map(float, e)) for e in native[key]] == [[float(q), float(r)] for q, r, _ in table]
        record(f'native MCS = Table {name}', same, f'{len(table)} entries')
    record('native rejects reserved MCS indices', native['mcs_reserved_rejected'] == 7, '29-31 / 28-31')

    # --- TBS -----------------------------------------------------------------
    bad, counted, small = [], 0, 0
    for prbs, dmrs, table, index, data_re, tbs in native['tbs']:
        q, r, _ = (MCS_TABLE_1 if table == 1 else MCS_TABLE_2)[index]
        n_re, ref = tbs_reference(prbs, dmrs, q, r, tbs_table)
        counted += 1
        small += ref is not None
        if n_re != data_re or (ref if ref is not None else -1) != tbs:
            bad.append((prbs, dmrs, table, index, data_re, tbs, n_re, ref))
    record('native N_RE and TBS = TS 38.214 6.1.4.2/5.1.3.2', not bad,
           f'{counted} cases ({small} small-TBS, {counted - small} N_info > 3824 rejected)'
           + (f'; first mismatch {bad[0]}' if bad else ''))

    # --- Gold ----------------------------------------------------------------
    gold_ok = all(g['bits'] == gold(g['c_init'], len(g['bits'])) for g in native['gold'])
    record('native Gold sequence = TS 38.211 5.2.1', gold_ok, f"{len(native['gold'])} c_init x 4000 bits")

    # --- constellations ------------------------------------------------------
    worst = 0.0
    for q, flat in native['constellation'].items():
        q = int(q)
        for label in range(2 ** q):
            bits = [(label >> (q - 1 - i)) & 1 for i in range(q)]
            worst = max(worst, abs(complex(flat[2 * label], flat[2 * label + 1]) - qam(bits)))
    record('native QPSK/16/64/256-QAM = TS 38.211 5.1.3-5.1.6', worst < 1e-12, f'max |error| {worst:.1e}')

    # --- DM-RS ---------------------------------------------------------------
    for case in native['dmrs']:
        ref, symbols = dmrs_reference(case)
        worst = 0.0
        for row, values in enumerate(case['re']):
            for port in range(case['users']):
                worst = max(worst, abs(complex(values[2 * port], values[2 * port + 1]) - ref[row][port]))
        standard = case['dmrs_symbols'] <= 4 and case['users'] <= 16
        tag = (f"{case['prbs']} PRB at CRB {case['first_prb']}, {case['dmrs_symbols']} DM-RS symbols {symbols}, "
               f"{case['users']} ports, mu={case['numerology']} slot {case['slot']}, N_ID={case['n_id']}")
        record('native DM-RS = TS 38.211 6.4.1.1 (' + tag + ')',
               worst < 1e-12 and case['symbol_index'] == symbols, f'max |error| {worst:.1e}', standard)

    # --- coding chain ----------------------------------------------------------
    for bank in native['banks']:
        q, r, _ = (MCS_TABLE_1 if bank['table'] == 1 else MCS_TABLE_2)[bank['mcs']]
        a_bits = [(byte >> (7 - k)) & 1 for byte in bank['payload'] for k in range(8)]
        ref = coding_reference(a_bits, q, r, bank['E'], bank['rnti'], bank['n_id'], graphs)
        word = bank['mother_word']
        checks = {
            'sizes': (bank['A'], bank['B'], bank['bg'], bank['Z'], bank['K'], bank['crc_bits'], bank['qm'])
                     == (ref['A'], ref['B'], ref['bg'], ref['Z'], ref['K'], 16, q),
            'systematic+CRC16': word[:ref['B']] == ref['c'][:ref['B']],
            'filler zero': all(v == 0 for v in word[ref['B']:ref['K']]),
            'length': len(word) == ref['columns'] * ref['Z'],
            'H c = 0': parity_ok(word, ref),
        }
        f_bits, f_index = rate_match_interleave(word, ref)
        checks['RV0 + interleave'] = bank['encoded'] == f_bits
        checks['decoder mapping'] = bank['mapping'] == f_index
        scramble = gold(bank['rnti'] * 2 ** 15 + 0 * 2 ** 14 + bank['n_id'], bank['E'])
        checks['scrambling c_init'] = bank['scramble'] == scramble
        # Reference transmission: all-zero payload encodes to the all-zero word.
        zero_crc = crc16([0] * ref['A'])
        checks['zero-payload reference'] = (not any(zero_crc)
                                            and bank['reference_transmission'] == scramble)
        tag = (f"table {bank['table']} MCS {bank['mcs']}, {bank['prbs']} PRB, {bank['dmrs_symbols']} DM-RS sym: "
               f"A={ref['A']} BG{ref['bg']} K_b={ref['kb']} Z={ref['Z']} i_LS={ref['i_ls']} E={bank['E']} Qm={q}")
        failed = [k for k, v in checks.items() if not v]
        record('native UL-SCH coding = TS 38.212 (' + tag + ')', not failed,
               'failed: ' + ', '.join(failed) if failed else ', '.join(checks))

    standard = [v for v in results.values() if v['standard']]
    extension = [v for v in results.values() if not v['standard']]
    summary = {'standard_checks': len(standard), 'standard_pass': sum(v['pass'] for v in standard),
               'extension_checks': len(extension), 'extension_pass': sum(v['pass'] for v in extension),
               'specifications': {'TS 38.211': 'V19.1.0', 'TS 38.212': 'V15.2.0', 'TS 38.214': 'V15.3.0'},
               'provenance': {
                   'pdf_extractor': pdftotext_info(),
                   'sha256': {
                       'native_dump': sha256_file(args.dump),
                       pdf_212.name: sha256_file(pdf_212),
                       pdf_214.name: sha256_file(pdf_214),
                   },
               },
               'results': results}
    print(f"standard {summary['standard_pass']}/{summary['standard_checks']}, "
          f"extension {summary['extension_pass']}/{summary['extension_checks']}")
    if args.out:
        args.out.write_text(json.dumps(summary, indent=1) + '\n')
    return 0 if summary['standard_pass'] == summary['standard_checks'] and \
        summary['extension_pass'] == summary['extension_checks'] else 1


if __name__ == '__main__':
    sys.exit(main())
