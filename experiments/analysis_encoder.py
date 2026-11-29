"""
So sánh công bằng hai bộ mã hóa thời gian trên đồ thị dài hạn: Transformer + GAT (mô hình đề xuất) và LSTM + GAT,
với CÙNG số hạt giống ở mọi bài kiểm tra: kiểm tra 2024–2025 (10), kiểm định cuốn chiếu 2020–2025 (8),
tập thanh khoản (10). Chấm ở phí 10 bps và phí theo thanh khoản (tính lại từ trọng số đã lưu như analysis_v3).
Kiểm định chênh lệch: bootstrap khối dừng trên chuỗi lợi suất trung bình các hạt giống (như robustness2.py).
Kết quả: results/encoder.json, ../thesis/tables/encoder.tex
"""
import os, glob, json, pickle, warnings
import numpy as np
warnings.filterwarnings('ignore')
import common as C
import train_v3 as V
R = C.RESULTS; TAB = os.path.join(C.ROOT, 'thesis', 'tables')
YEARS = list(range(2020, 2026))
df = C.load_df()


def recost(bt, graph):
    """lợi suất dưới phí theo thanh khoản, từ tỷ trọng đã lưu (giống analysis_v3.recost)"""
    cd = C.CachedData(graph=graph); out, wp = [], None
    for d, w, r, t in zip(bt['dates'], bt['weights'], bt['returns'], bt['turnover']):
        _, mask, syms = cd.snapshot(df, d)
        c = V.tier_vec(df, d, syms, mask.numpy())
        dw = w - (wp if wp is not None else 0.0)
        out.append(r + V.FLAT * t - float((np.abs(dw) * c).sum())); wp = w
    return out


sh = lambda r: C.perf_metrics(list(r), 12)['sharpe']
mdd = lambda r: C.perf_metrics(list(r), 12)['max_drawdown']


def sharpe(r): r = np.asarray(r); return r.mean() / (r.std() + 1e-12) * np.sqrt(12)


def boot_diff(a, b, n=5000, L=3, seed=0):
    a, b = np.asarray(a), np.asarray(b); T = len(a); rng = np.random.default_rng(seed); out = np.empty(n)
    for k in range(n):
        idx = np.empty(T, int); i = rng.integers(T)
        for t in range(T):
            idx[t] = i; i = rng.integers(T) if rng.random() < 1 / L else (i + 1) % T
        out[k] = sharpe(a[idx]) - sharpe(b[idx])
    return float(sharpe(a) - sharpe(b)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), float((out <= 0).mean())


def series_single(pat, graph):
    o = sorted([pickle.load(open(f, 'rb')) for f in glob.glob(os.path.join(R, pat))], key=lambda x: x['seed'])
    return ([x['seed'] for x in o], [x['test']['returns'] for x in o], [recost(x['test'], graph) for x in o],
            [float(np.mean(x['test']['turnover'][1:])) for x in o])


def series_wf(cfg):
    by = {}
    for f in glob.glob(os.path.join(R, 'wf', f'{cfg}_y*_seed*.pkl')):
        o = pickle.load(open(f, 'rb')); by.setdefault(o['seed'], {})[o['year']] = o['test']
    ss = sorted(s for s, ys in by.items() if all(y in ys for y in YEARS))
    return (ss, [sum((by[s][y]['returns'] for y in YEARS), []) for s in ss],
            [sum((recost(by[s][y], 'A250') for y in YEARS), []) for s in ss],
            [float(np.mean(sum((by[s][y]['turnover'][1:] for y in YEARS), []))) for s in ss])


S = {}
for per, get in (('test', lambda c: series_single(f'{c}_seed*.pkl', 'A250')),
                 ('wf', lambda c: series_wf(c)),
                 ('liq', lambda c: series_single(f'{c}_liq_seed*.pkl', 'A250_liq'))):
    S[per] = {}
    for enc, c in (('tf', 'tf_gat_long'), ('lstm', 'lstm_gat_long')):
        seeds, rf, rt, tu = get(c)
        S[per][enc] = {'seeds': seeds, 'flat': [sh(r) for r in rf], 'tier': [sh(r) for r in rt],
                       'mdd': [mdd(r) for r in rf], 'turn': tu, '_rf': rf, '_rt': rt}
    a, b = S[per]['tf'], S[per]['lstm']
    assert a['seeds'] == b['seeds'], (per, a['seeds'], b['seeds'])          # cùng hạt giống
    for k in ('flat', 'tier'):
        ea, eb = np.mean(a['_r' + k[0]], 0), np.mean(b['_r' + k[0]], 0)
        d, lo, hi, p = boot_diff(eb, ea)                                       # LSTM − Transformer
        S[per]['boot_' + k] = {'diff': d, 'lo': lo, 'hi': hi, 'p_lstm_not_better': p}
        S[per]['lstm_better_' + k] = int(sum(x > y for x, y in zip(b[k], a[k])))
    for e in ('tf', 'lstm'):
        del S[per][e]['_rf'], S[per][e]['_rt']
    print(per, len(a['seeds']), {e: (round(np.mean(S[per][e]['flat']), 3), round(np.mean(S[per][e]['tier']), 3),
                                     round(np.mean(S[per][e]['turn']), 2)) for e in ('tf', 'lstm')},
          S[per]['boot_flat'], S[per]['boot_tier'], S[per]['lstm_better_flat'], S[per]['lstm_better_tier'], flush=True)
json.dump(S, open(os.path.join(R, 'encoder.json'), 'w'), indent=1)

f = lambda x, d=2: f"{x:.{d}f}".replace('.', '{,}').replace('-', '$-$')
ms = lambda v: f"{f(np.mean(v))} $\\pm$ {f(np.std(v, ddof=1))}"
tb = ("\\begin{tabular}{@{}llcccccc@{}}\n\\toprule\n & & & \\multicolumn{2}{c}{Tỷ số Sharpe} & & & \\\\\n\\cmidrule(lr){4-5}\n"
      "Giai đoạn & Bộ mã hóa & Số hạt giống & 10 bps & Theo TK & MDD & Luân chuyển & Chênh lệch (LSTM $-$ TF), $p$ \\\\\n\\midrule\n")
lab = {'test': 'Kiểm tra 2024--2025', 'wf': 'Cuốn chiếu 2020--2025', 'liq': 'Tập thanh khoản'}
for per in ('test', 'wf', 'liq'):
    for e, name in (('tf', 'Transformer'), ('lstm', 'LSTM')):
        v = S[per][e]; bt = S[per]['boot_tier']
        last = (f"{f(bt['diff'])} [{f(bt['lo'])}; {f(bt['hi'])}], {f(bt['p_lstm_not_better'])}" if e == 'lstm' else '')
        tb += (f"{lab[per] if e == 'tf' else ''} & {name} & {len(v['seeds'])} & {ms(v['flat'])} & {ms(v['tier'])} & "
               f"{f(np.mean(v['mdd']) * 100, 1)}\\% & {f(np.mean(v['turn']))} & {last} \\\\\n")
    if per != 'liq': tb += "\\addlinespace\n"
tb += "\\bottomrule\n\\end{tabular}\n"
open(os.path.join(TAB, 'encoder.tex'), 'w').write(tb)

# Bootstrap cho các so sánh trong bảng biến thể (kiểm tra 2024–2025, 10 hạt giống mỗi cấu hình, phí 10 bps):
# chuỗi lợi suất trung bình các hạt giống của cấu hình thứ nhất trừ cấu hình thứ hai.
avg = lambda c: np.mean(series_single(f'{c}_seed*.pkl', 'A250')[1], 0)
AB = {}
for a, b in (('tf_gat_long', 'tf_nograph'), ('tf_gat_long', 'tf_gcn_long'), ('tf_gat_long', 'lstm_nograph'),
             ('tf_gat_long', 'gru_nograph'), ('lstm_gat_long', 'lstm_nograph'), ('tf_gat_long', 'full')):
    d, lo, hi, p = boot_diff(avg(a), avg(b))
    AB[f'{a}-{b}'] = {'diff': d, 'lo': lo, 'hi': hi, 'p_not_better': p}
    print(a, b, AB[f'{a}-{b}'], flush=True)
S['ablation_boot'] = AB
json.dump(S, open(os.path.join(R, 'encoder.json'), 'w'), indent=1)
