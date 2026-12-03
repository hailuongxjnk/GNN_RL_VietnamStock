"""
Tách lợi ích của đồ thị dài hạn khỏi hai yếu tố gây nhiễu (câu hỏi phản biện):

 (a) Thanh khoản: nếu đồ thị dài hạn chỉ "tốt hơn" vì đẩy danh mục sang cổ phiếu kém thanh khoản, thì các mã nó chọn
     phải kém thanh khoản hơn các mã do biến thể đồ thị ngắn hạn / không đồ thị chọn. Tính phân vị Amihud 20 phiên
     (trong các mã đủ điều kiện, cao = kém thanh khoản) của các mã được nắm giữ, giai đoạn kiểm tra, 10 hạt giống.
 (b) Chồng lấn cửa sổ: hai đồ thị 250 phiên ở hai tháng liên tiếp dùng chung ~230/250 phiên, nên độ bền của tập cạnh
     qua một tháng một phần là cơ học. So sánh độ bền ở độ trễ KHÔNG chồng lấn: A250 sau 12 tháng, A60 sau 3 tháng,
     cùng mức kỳ vọng nếu cạnh được đặt ngẫu nhiên với cùng mật độ.
Kết quả: results/confound.json
"""
import os, glob, json, pickle
import numpy as np, pandas as pd
import common as C
R = C.RESULTS
df = C.load_df()
wide = df.pivot(index='date', columns='symbol', values='log_amihud_20d')
cd = C.CachedData('A250'); S = {'illiq_pct': {}}

for cfg in ('tf_gat_long', 'full', 'tf_nograph', 'tf_gcn_long', 'lstm_gat_long', 'lstm_nograph', 'gru_nograph'):
    pct, per_seed = [], []
    for f in sorted(glob.glob(os.path.join(R, f'{cfg}_seed*.pkl'))):
        bt = pickle.load(open(f, 'rb'))['test']; ps = []
        for d, w, sy in zip(bt['dates'], bt['weights'], bt['symbols']):
            m = cd.snap[pd.Timestamp(d)]['mask'].numpy()
            row = wide.loc[wide.index < d].iloc[-1].reindex(sy)
            rk = row[m].dropna().rank(pct=True)
            ps.extend(rk.reindex([sy[i] for i in np.where(w > 0)[0]]).dropna().tolist())
        per_seed.append(float(np.mean(ps))); pct.extend(ps)
    S['illiq_pct'][cfg] = {'mean': float(np.mean(pct)), 'seed_min': min(per_seed), 'seed_max': max(per_seed), 'n': len(per_seed)}
    print(cfg, S['illiq_pct'][cfg], flush=True)


def edges(A, m):
    A = (A.numpy() != 0); np.fill_diagonal(A, False); A &= np.outer(m, m)
    return A


S['persist'] = {}
for g, lags in (('A250', (1, 12)), ('A60', (1, 3))):
    c = C.CachedData(g); ks = sorted(c.snap)
    for lag in lags:
        jac, kept, rnd = [], [], []
        for i in range(len(ks) - lag):
            a, b = c.snap[ks[i]], c.snap[ks[i + lag]]
            m = a['mask'].numpy() & b['mask'].numpy()
            if m.sum() < 10: continue
            Ea, Eb = edges(a[g], m), edges(b[g], m)
            if Ea.sum() == 0 or Eb.sum() == 0: continue
            inter, uni = (Ea & Eb).sum(), (Ea | Eb).sum()
            jac.append(inter / uni); kept.append(inter / Ea.sum())
            n = m.sum(); rnd.append(Eb.sum() / (n * (n - 1)))              # tỷ lệ giữ lại kỳ vọng nếu ngẫu nhiên
        S['persist'][f'{g}_lag{lag}'] = {'jaccard': float(np.mean(jac)), 'kept': float(np.mean(kept)),
                                         'kept_random': float(np.mean(rnd)), 'n': len(jac)}
        print(g, lag, S['persist'][f'{g}_lag{lag}'], flush=True)
json.dump(S, open(os.path.join(R, 'confound.json'), 'w'), indent=1)
