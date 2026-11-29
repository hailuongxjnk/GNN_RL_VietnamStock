"""
Đợt bổ sung thứ ba: đưa mọi biến thể so sánh lên CÙNG số hạt giống với mô hình đề xuất, để so sánh công bằng.

  (A) Bảng so sánh biến thể (Mục 4.5): LSTM+GAT, Transformer+GCN, Transformer không đồ thị, LSTM thuần, GRU thuần
      có 3 hạt giống; thêm hạt giống 4–10 (→ 10, bằng Transformer+GAT).
  (B) LSTM+GAT trên đồ thị dài hạn — đối thủ trực tiếp của mô hình đề xuất — qua đúng các bài kiểm tra như mô hình
      đề xuất: kiểm định cuốn chiếu 2020–2025 (8 hạt giống, như tf_gat_long) và tập thanh khoản (10 hạt giống,
      như tf_gat_long_liq).
Cùng mã huấn luyện (train_v2), siêu tham số và cách chia như các đợt trước; riêng cuốn chiếu chỉ thêm tham số
bộ mã hóa vì run_extra.run_wf cố định Transformer.
Kết quả: results/<cfg>_seed*.pkl, results/wf/lstm_gat_long_y*_seed*.pkl. Nhật ký: results/run_extra3.log
"""
import io, os, sys, time, pickle, contextlib
from multiprocessing import Pool
import numpy as np, torch
import common as C
import run_experiments as RE
import run_extra as RX
RE.CONFIGS.append(('lstm_gat_long_liq', 'lstm', 'gat', 'A250_liq'))
ABL = [c for c in RE.CONFIGS if c[0] in ('lstm_gat_long', 'tf_gcn_long', 'tf_nograph', 'lstm_nograph', 'gru_nograph')]


def run_wf(job):
    _, cfg, enc, graph, year, seed = job
    path = os.path.join(C.RESULTS, 'wf', f'{cfg}_y{year}_seed{seed}.pkl')
    if os.path.exists(path):
        return cfg, year, seed, 'skip'
    torch.set_num_threads(1)
    df = C.load_df(); cd = C.CachedData(graph=graph, freq='M').install()
    sp = RX.wf_split(sorted(cd.snap.keys()), year)
    C.train_mod.split_dates = lambda df_, freq='M', **k: sp
    C.quiet_split = lambda df_, freq: sp
    torch.manual_seed(seed); np.random.seed(seed)
    init = C.make_models(enc, 'gat'); t = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        res = C.train_mod.train_ppo(df, n_iters=RE.N_ITERS, freq='M', top_k=RE.TOP_K, w_max=RE.W_MAX,
                                    cost_rate=RE.COST, seed=seed, device='cpu', init=init, verbose=False)
    bt = RE.backtest(res, df, 'test')
    out = {'config': cfg, 'year': year, 'seed': seed, 'history': res['history'],
           'n_train': len(sp['train']) - 1, 'test': bt, 'best_val_sharpe': res['best_val_sharpe'],
           'train_seconds': time.time() - t}
    pickle.dump(out, open(path, 'wb'))
    return cfg, year, seed, round(time.time() - t)


def run_job(job):
    return run_wf(job) if job[0] == 'wf' else RE.run_one(job[1:])


if __name__ == '__main__':
    jobs = []
    for year in sorted(RX.WF_YEARS, reverse=True):          # năm dài trước để xếp lịch tốt hơn
        for seed in range(1, 9):
            jobs.append(('wf', 'lstm_gat_long', 'lstm', 'A250', year, seed))
    for seed in range(1, 11):
        jobs.append(('cfg', 'lstm_gat_long_liq', 'lstm', 'gat', 'A250_liq', seed))
    for seed in range(4, 11):
        for c in ABL:
            jobs.append(('cfg',) + tuple(c) + (seed,))
    log = open(os.path.join(C.RESULTS, 'run_extra3.log'), 'a')
    print(len(jobs), 'jobs', file=log, flush=True)
    with Pool(4, maxtasksperchild=1) as p:
        for r in p.imap_unordered(run_job, jobs):
            print(time.strftime('%H:%M:%S'), r, file=log, flush=True)
