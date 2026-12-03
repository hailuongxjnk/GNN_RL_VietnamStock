"""
Kiểm tra cách tính mức luân chuyển (câu hỏi phản biện: turnover theo tỷ trọng thực tế).

Trong mọi thí nghiệm, luân chuyển tại kỳ t được tính là sum|w_t - w_{t-1}|, với w_{t-1} là tỷ trọng MỤC TIÊU kỳ trước.
Trên thực tế, đến cuối kỳ t-1 tỷ trọng đã trôi theo giá: w~_{t-1,i} = w_{t-1,i}(1+R_{t-1,i}) / (1 + w_{t-1}·R_{t-1}).
Lượng phải giao dịch thật là sum|w_t - w~_{t-1}|. Script này tính lại luân chuyển và lợi suất sau phí theo
tỷ trọng đã trôi, từ tỷ trọng đã lưu, cho mô hình đề xuất và danh mục phân bổ đều (cùng tập mã đủ điều kiện).
Kết quả: results/turnover.json, ../thesis/tables/turnover.tex
"""
import os, glob, json, pickle, warnings
import numpy as np
warnings.filterwarnings('ignore')
import common as C
import run_extra as RX
R_ = C.RESULTS; TAB = os.path.join(C.ROOT, 'thesis', 'tables')
COST = 0.001; YEARS = list(range(2020, 2026))
df = C.load_df()
cd = C.CachedData(graph='A250', freq='M'); ALL = sorted(cd.snap.keys())
sh = lambda r: C.perf_metrics(list(r), 12)['sharpe']


def recompute(W, dates, nxt):
    """W: tỷ trọng mục tiêu theo kỳ; trả về (turnover cũ, turnover theo tỷ trọng trôi, lợi suất ròng cũ, mới)"""
    t0, t1, r0, r1, wp, wd = [], [], [], [], None, None
    for w, d, dn in zip(W, dates, nxt):
        _, _, syms = cd.snapshot(df, d)
        R = C.train_mod.compute_holding_return(df, d, dn, syms)
        a = float(np.abs(w - (wp if wp is not None else 0.0)).sum())
        b = float(np.abs(w - (wd if wd is not None else 0.0)).sum())
        g = float(w @ R)
        t0.append(a); t1.append(b); r0.append(g - COST * a); r1.append(g - COST * b)
        wp = w; wd = w * (1 + R) / (1 + g)
    return t0, t1, r0, r1


def ew(dates):
    out = []
    for d in dates:
        _, mask, syms = cd.snapshot(df, d); m = mask.numpy(); w = np.zeros(len(syms)); w[m] = 1.0 / m.sum(); out.append(w)
    return out


def summarise(runs, skip=1):
    return {'turn_target': float(np.mean([np.mean(x[0][skip:]) for x in runs])),
            'turn_drift': float(np.mean([np.mean(x[1][skip:]) for x in runs])),
            'sharpe_target': float(np.mean([sh(x[2]) for x in runs])),
            'sharpe_drift': float(np.mean([sh(x[3]) for x in runs])), 'n': len(runs)}


S = {}
# giai đoạn kiểm tra 2024–2025
test_dates = C.quiet_split(df, 'M')['test']
runs = []
for f in sorted(glob.glob(os.path.join(R_, 'tf_gat_long_seed*.pkl'))):
    bt = pickle.load(open(f, 'rb'))['test']; n = len(bt['weights'])
    runs.append(recompute(bt['weights'], bt['dates'], test_dates[1:n + 1]))
    assert np.allclose(runs[-1][2], bt['returns'], atol=1e-9)          # tái lập đúng lợi suất đã lưu
S['test'] = {'model': summarise(runs)}
n = len(test_dates) - 1
S['test']['ew'] = summarise([recompute(ew(test_dates[:n]), test_dates[:n], test_dates[1:])])

# kiểm định cuốn chiếu 2020–2025 (nối 6 năm cho mỗi hạt giống)
by = {}
for f in glob.glob(os.path.join(R_, 'wf', 'tf_gat_long_y*_seed*.pkl')):
    o = pickle.load(open(f, 'rb')); by.setdefault(o['seed'], {})[o['year']] = o['test']
runs = []
for s in sorted(k for k, v in by.items() if all(y in v for y in YEARS)):
    parts = []                                    # như khi chạy: mỗi năm bắt đầu từ danh mục trống
    for y in YEARS:
        te = RX.wf_split(ALL, y)['test']; bt = by[s][y]; k = len(bt['weights'])
        parts.append(recompute(bt['weights'], bt['dates'], te[1:k + 1]))
        assert np.allclose(parts[-1][2], bt['returns'], atol=1e-9)
    runs.append(tuple(sum((list(q[i]) if i >= 2 else list(q[i][1:]) for q in parts), []) for i in range(4)))
S['wf'] = {'model': summarise(runs, skip=0)}   # kỳ đầu mỗi năm đã bỏ ở trên
D = [d for d in ALL if 2020 <= d.year <= 2025]; nx = [d for d in ALL if d > D[-1]][:1]
S['wf']['ew'] = summarise([recompute(ew(D), D, D[1:] + nx)])
print(json.dumps(S, indent=1))
json.dump(S, open(os.path.join(R_, 'turnover.json'), 'w'), indent=1)

f = lambda x: f"{x:.2f}".replace('.', '{,}').replace('-', '$-$')
tb = ("\\begin{tabular}{@{}llcccc@{}}\n\\toprule\n & & \\multicolumn{2}{c}{Luân chuyển mỗi kỳ} & \\multicolumn{2}{c}{Tỷ số Sharpe (10 bps)} \\\\\n"
      "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nGiai đoạn & Chiến lược & Theo tỷ trọng mục tiêu & Theo tỷ trọng đã trôi & "
      "Theo tỷ trọng mục tiêu & Theo tỷ trọng đã trôi \\\\\n\\midrule\n")
lab = {'test': 'Kiểm tra 2024--2025', 'wf': 'Cuốn chiếu 2020--2025'}
for p in ('test', 'wf'):
    for k, nm in (('model', 'Mô hình đề xuất'), ('ew', 'Phân bổ đều')):
        v = S[p][k]
        tb += (f"{lab[p] if k == 'model' else ''} & {nm} & {f(v['turn_target'])} & {f(v['turn_drift'])} & "
               f"{f(v['sharpe_target'])} & {f(v['sharpe_drift'])} \\\\\n")
tb += "\\bottomrule\n\\end{tabular}\n"
open(os.path.join(TAB, 'turnover.tex'), 'w').write(tb)
