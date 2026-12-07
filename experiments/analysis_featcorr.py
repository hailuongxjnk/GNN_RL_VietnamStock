"""Tương quan giữa 19 đặc trưng đầu vào trên giai đoạn huấn luyện 2016--2022.
Đặc trưng theo mã: tương quan hạng Spearman theo lát cắt ngang mỗi ngày, lấy trung bình theo ngày.
Đặc trưng vĩ mô (chung cho mọi mã): tương quan hạng Spearman theo thời gian.
Kết quả: results/featcorr.json, ../thesis_v2/figures/feature_corr.pdf"""
import os, json, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from temporal_encoder import FEATURE_COLS
import plotstyle as PS
HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_pickle(os.path.join(HERE, 'cache', 'final_df.pkl'))
d = d[(d.date >= '2016-01-01') & (d.date <= '2022-12-31') & (d['mask'] == 1)]
MACRO = ['inflation', 'bond_yield', 'interbank_rate', 'vnindex_return', 'usdvnd_fx_rate']
STOCK = [c for c in FEATURE_COLS if c not in MACRO]
# lát cắt ngang theo ngày (lấy mẫu mỗi 5 phiên để nhanh)
days = sorted(d.date.unique())[::5]
acc, n = np.zeros((len(STOCK), len(STOCK))), 0
for t in days:
    x = d[d.date == t][STOCK].rank()
    if len(x) < 30: continue
    c = x.corr().values
    if np.isnan(c).any(): c = np.nan_to_num(c)
    acc += c; n += 1
cs = acc / n
m = d.groupby('date')[MACRO].first().rank().corr().values
# ma trận đầy đủ: khối theo mã + khối vĩ mô (giữa hai khối để trống)
k = len(FEATURE_COLS); full = np.full((k, k), np.nan)
idx = {c: FEATURE_COLS.index(c) for c in FEATURE_COLS}
for a, ca in enumerate(STOCK):
    for b, cb in enumerate(STOCK): full[idx[ca], idx[cb]] = cs[a, b]
for a, ca in enumerate(MACRO):
    for b, cb in enumerate(MACRO): full[idx[ca], idx[cb]] = m[a, b]
pairs = sorted([(FEATURE_COLS[i], FEATURE_COLS[j], float(full[i, j])) for i in range(k) for j in range(i + 1, k)
                if not np.isnan(full[i, j])], key=lambda x: -abs(x[2]))
off = [abs(p[2]) for p in pairs]
S = {'days': n, 'top': pairs[:12], 'n_pairs': len(pairs), 'n_gt05': int(sum(v > 0.5 for v in off)),
     'n_gt07': int(sum(v > 0.7 for v in off)), 'median_abs': float(np.median(off))}
json.dump(S, open(os.path.join(HERE, 'results', 'featcorr.json'), 'w'), indent=1, ensure_ascii=False)
for p in pairs[:14]: print(p)
print({k_: v for k_, v in S.items() if k_ != 'top'})
lab = ['log\\_return', 'log\\_volume', 'vol\\_20', 'vol\\_60', 'RSI\\_14', 'mom\\_20', 'mom\\_60', 'MA\\_ratio', 'Amihud',
       'P/E', 'P/B', 'Tăng trưởng LN', 'ROE', 'A/E', 'Lạm phát', 'LS trái phiếu', 'LS liên NH', 'VN-Index', 'USD/VND']
lab = [l.replace('\\_', '_') for l in lab]
fig, ax = plt.subplots(figsize=(7.2, 6.2))
im = ax.imshow(np.ma.masked_invalid(full), cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(k)); ax.set_xticklabels(lab, rotation=70, ha='right', fontsize=7.5)
ax.set_yticks(range(k)); ax.set_yticklabels(lab, fontsize=7.5)
for i in range(k):
    for j in range(k):
        if not np.isnan(full[i, j]) and i != j and abs(full[i, j]) >= 0.5:
            ax.text(j, i, f'{full[i, j]:.2f}'.replace('.', ','), ha='center', va='center', fontsize=5.5,
                    color='white' if abs(full[i, j]) > 0.75 else 'black')
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label='Tương quan hạng Spearman')
fig.tight_layout(); fig.savefig(os.path.join(HERE, '..', 'thesis_v2', 'figures', 'feature_corr.pdf')); plt.close(fig)
