"""
Tổng hợp train_v5.py: đường cong học (48 vòng), so sánh các quy tắc chọn mô hình, mô hình ít tham số và đối chứng
xáo trộn lợi suất. Kết quả: results/v5.json, ../thesis/tables/v5_select.tex, v5_ctrl.tex, ../thesis/figures/learning_curve.pdf
"""
import os, glob, json, pickle, warnings
import numpy as np
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as C
import plotstyle as PS  # kiểu hình thống nhất của luận văn
R = C.RESULTS; TAB = os.path.join(C.ROOT, 'thesis', 'tables'); FIG = os.path.join(C.ROOT, 'thesis', 'figures')
YEARS = list(range(2020, 2026))
sh = lambda r: C.perf_metrics(list(r), 12)['sharpe']
load = lambda pat: sorted([pickle.load(open(f, 'rb')) for f in glob.glob(os.path.join(R, pat))], key=lambda x: x['seed'])
ms = lambda v: (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0)
S = {}

# ---------- đường cong học ----------
cur = load('v5_curve_seed*.pkl')
H = {k: np.array([[h[k] for h in o['history']] for o in cur]) for k in ('reward', 'train_sharpe', 'val_sharpe', 'test_sharpe')}
n_it = H['val_sharpe'].shape[1]
S['curve'] = {k: {'mean': H[k].mean(0).tolist(), 'std': H[k].std(0, ddof=1).tolist()} for k in H}
S['curve']['seeds'] = [o['seed'] for o in cur]
# kiểm tra tái lập: chọn theo kiểm định trong 12 vòng đầu phải trùng mô hình đề xuất
orig = {o['seed']: o['test']['metrics']['sharpe'] for o in load('tf_gat_long_seed*.pkl')}
rep = [(o['seed'], H['test_sharpe'][i][int(np.argmax(H['val_sharpe'][i][:12]))], orig.get(o['seed'])) for i, o in enumerate(cur)]
S['curve']['reproduce'] = rep
print('tái lập (seed, v5, gốc):', [(a, round(b, 3), round(c, 3)) for a, b, c in rep], flush=True)


def pick(idx_fn):
    return [float(H['test_sharpe'][i][idx_fn(i)]) for i in range(len(cur))]


rules = [('best12', 'Sharpe kiểm định cao nhất trong 12 vòng (cách của luận văn)', lambda i: int(np.argmax(H['val_sharpe'][i][:12]))),
         ('last12', 'Vòng thứ 12 (không dùng tập kiểm định)', lambda i: 11),
         ('first', 'Vòng thứ 1 (4 bước gradient)', lambda i: 0),
         ('best48', f'Sharpe kiểm định cao nhất trong {n_it} vòng', lambda i: int(np.argmax(H['val_sharpe'][i]))),
         ('last48', f'Vòng thứ {n_it} (không dùng tập kiểm định)', lambda i: n_it - 1),
         ('avg', f'Trung bình theo mọi vòng 1--{n_it}', None),
         ('oracle', f'Sharpe kiểm tra cao nhất trong {n_it} vòng (không khả thi, cận trên)', lambda i: int(np.argmax(H['test_sharpe'][i])))]
S['select'] = {}
for k, lab, fn in rules:
    v = H['test_sharpe'].mean(1).tolist() if fn is None else pick(fn)
    tr = None if fn is None else [float(H['train_sharpe'][i][fn(i)]) for i in range(len(cur))]
    S['select'][k] = {'label': lab, 'test': v, 'train': tr}
    print(k, ms(v), None if tr is None else ms(tr), flush=True)
vt = np.corrcoef(H['val_sharpe'].ravel(), H['test_sharpe'].ravel())[0, 1]
# tương quan trong từng hạt giống (giữa các vòng), rồi lấy trung bình
within = np.nanmean([np.corrcoef(H['val_sharpe'][i], H['test_sharpe'][i])[0, 1] for i in range(len(cur))])
S['curve']['val_test_corr_pooled'] = float(vt); S['curve']['val_test_corr_within'] = float(within)
S['curve']['train_test_corr_within'] = float(np.nanmean([np.corrcoef(H['train_sharpe'][i], H['test_sharpe'][i])[0, 1] for i in range(len(cur))]))
print('corr', vt, within, S['curve']['train_test_corr_within'], flush=True)

# ---------- hình đường cong học ----------
x = np.arange(1, n_it + 1)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for k, lab, c in (('train_sharpe', 'Huấn luyện 2016--2022', PS.C1), ('val_sharpe', 'Kiểm định 2023', PS.C2),
                  ('test_sharpe', 'Kiểm tra 2024--2025', PS.C3)):
    m, s = H[k].mean(0), H[k].std(0, ddof=1) / np.sqrt(H[k].shape[0])
    ax[0].plot(x, m, color=c, label=lab); ax[0].fill_between(x, m - s, m + s, color=c, alpha=0.15)
ax[0].axvline(12, color=PS.MUTED, ls='--', lw=0.8); ax[0].set_xlabel('Vòng lặp PPO (4 bước gradient mỗi vòng)')
ax[0].set_ylabel('Tỷ số Sharpe (chính sách tất định)'); ax[0].legend(fontsize=8, frameon=False)
m, s = H['reward'].mean(0), H['reward'].std(0, ddof=1) / np.sqrt(H['reward'].shape[0])
ax[1].plot(x, m, color=PS.C1); ax[1].fill_between(x, m - s, m + s, color=PS.C1, alpha=0.15)
ax[1].axvline(12, color=PS.MUTED, ls='--', lw=0.8); ax[1].set_xlabel('Vòng lặp PPO'); ax[1].set_ylabel('Phần thưởng trung bình mỗi bước')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'learning_curve.pdf')); plt.close(fig)

# ---------- mô hình ít tham số, đối chứng xáo trộn ----------
def at_sel(o):
    h = o['history']; i = int(np.argmax([z['val_sharpe'] for z in h])); return h[i]['train_sharpe']


S['ctrl'] = {}
base = load('tf_gat_long_seed*.pkl')
S['ctrl']['proposed'] = {'n_learned': 122562, 'test': [o['test']['metrics']['sharpe'] for o in base],
                         'train_sel': [float(S['select']['best12']['train'][i]) for i in range(len(cur))],
                         'mdd': [o['test']['metrics']['max_drawdown'] for o in base],
                         'turn': [float(np.mean(o['test']['turnover'][1:])) for o in base]}
for cfg in ('head', 'small', 'shuffle'):
    o = load(f'v5_{cfg}_seed*.pkl')
    if not o: continue
    S['ctrl'][cfg] = {'n_learned': o[0]['n_learned'], 'n_params': o[0]['n_params'],
                      'test': [x['test']['metrics']['sharpe'] for x in o], 'train_sel': [at_sel(x) for x in o],
                      'mdd': [x['test']['metrics']['max_drawdown'] for x in o],
                      'turn': [float(np.mean(x['test']['turnover'][1:])) for x in o], 'seeds': [x['seed'] for x in o]}
    print(cfg, len(o), ms(S['ctrl'][cfg]['test']), flush=True)


def wf(cfg, seeds=None):
    by = {}
    for f in glob.glob(os.path.join(R, 'wf', f'{cfg}_y*_seed*.pkl')):
        o = pickle.load(open(f, 'rb')); by.setdefault(o['seed'], {})[o['year']] = o['test']
    ss = sorted(s for s, v in by.items() if all(y in v for y in YEARS) and (seeds is None or s in seeds))
    return ss, [sh(sum((by[s][y]['returns'] for y in YEARS), [])) for s in ss]


ss, v = wf('v5_shuffle')
if ss:
    S['ctrl']['shuffle']['wf'] = v; S['ctrl']['shuffle']['wf_seeds'] = ss
    _, S['ctrl']['proposed']['wf_same_seeds'] = wf('tf_gat_long', set(ss))
    _, S['ctrl']['proposed']['wf'] = wf('tf_gat_long')
    print('wf shuffle', ss, ms(v), 'real same seeds', ms(S['ctrl']['proposed']['wf_same_seeds']), flush=True)
json.dump(S, open(os.path.join(R, 'v5.json'), 'w'), indent=1)

# ---------- bảng ----------
f = lambda x, d=2: f"{x:.{d}f}".replace('.', '{,}').replace('-', '$-$')
fm = lambda v: f"{f(np.mean(v))} $\\pm$ {f(np.std(v, ddof=1))}" if v is not None and len(v) > 1 else '--'
tb = ("\\begin{tabular}{@{}lcc@{}}\n\\toprule\nQuy tắc chọn mô hình & Sharpe huấn luyện & Sharpe kiểm tra 2024--2025 \\\\\n\\midrule\n")
for k, lab, _ in rules:
    v = S['select'][k]; tb += f"{lab} & {fm(v['train'])} & {fm(v['test'])} \\\\\n"
tb += "\\bottomrule\n\\end{tabular}\n"
open(os.path.join(TAB, 'v5_select.tex'), 'w').write(tb)

names = [('proposed', 'Mô hình đề xuất (học toàn bộ)'), ('head', 'Chỉ học tác tử, giữ nguyên bộ mã hóa và GAT ngẫu nhiên'),
         ('small', 'Mô hình thu nhỏ ($d=16$, 1 tầng)'), ('shuffle', 'Đối chứng: huấn luyện trên lợi suất bị xáo trộn')]
tb = ("\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n & Số tham số & \\multicolumn{3}{c}{Kiểm tra 2024--2025} & Cuốn chiếu \\\\\n"
      "\\cmidrule(lr){3-5}\nCấu hình & được học & Sharpe & MDD (\\%) & Luân chuyển & 2020--2025 \\\\\n\\midrule\n")
for k, lab in names:
    v = S['ctrl'].get(k)
    if v is None: continue
    w = v.get('wf_same_seeds') if k == 'proposed' else v.get('wf')
    tb += (f"{lab} & " + f"{v['n_learned']:,}".replace(',', '.') + f" & {fm(v['test'])} & {f(np.mean(v['mdd']) * 100, 1)} & "
           f"{f(np.mean(v['turn']))} & {fm(w) if w else '--'} \\\\\n")
tb += "\\bottomrule\n\\end{tabular}\n"
open(os.path.join(TAB, 'v5_ctrl.tex'), 'w').write(tb)
