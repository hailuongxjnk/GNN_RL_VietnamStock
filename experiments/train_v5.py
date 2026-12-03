"""
Thí nghiệm trả lời nhận xét phản biện về quá trình huấn luyện (code gốc KHÔNG bị sửa; vòng PPO là bản sao
train_v3.train với cấu hình 'base' = mô hình đề xuất: Transformer + GAT, A250, top-20, trần 10%, phí 10 bps,
thưởng DSR có làm nóng, 4 epoch PPO mỗi vòng, chọn mô hình theo Sharpe tập kiểm định).

Thêm so với train_v3: sau MỖI vòng lặp chấm chính sách tất định trên tập huấn luyện, kiểm định và kiểm tra
(chỉ để vẽ đường cong học và so sánh các quy tắc chọn mô hình; việc chọn mô hình vẫn chỉ dùng tập kiểm định).

Cấu hình:
  'curve'   : mô hình đề xuất, 48 vòng (192 bước gradient, gấp 4 lần cấu hình chính) -> đường cong học.
              12 vòng đầu trùng hệt mô hình đề xuất (cùng hạt giống) -> kiểm tra tái lập.
  'head'    : bộ mã hóa và GAT GIỮ NGUYÊN khởi tạo ngẫu nhiên, chỉ học tác tử (actor/critic) -> ~8,4 nghìn tham số.
  'small'   : toàn bộ mô hình thu nhỏ (d=16, 1 tầng Transformer, GAT 4x4, tác tử 16) -> ~4 nghìn tham số.
  'shuffle' : đối chứng xáo trộn: lợi suất kỳ tới của các cổ phiếu được hoán vị ngẫu nhiên giữa các mã trong mỗi kỳ
              của tập huấn luyện VÀ tập kiểm định (giữ nguyên phân phối lợi suất mỗi kỳ, xóa mọi liên hệ giữa đặc
              trưng/đồ thị của một mã với lợi suất của chính mã đó). Kiểm tra trên dữ liệu thật. Nếu PPO trên dữ liệu
              thật tốt hơn PPO trên dữ liệu xáo trộn thì mô hình đã học được thông tin từ dữ liệu.

Chạy: python train_v5.py [n_proc]
Kết quả: results/v5_<cfg>_seed*.pkl, results/wf/v5_<cfg>_y*_seed*.pkl
"""
import os, sys, time, pickle, warnings
from multiprocessing import Pool
import numpy as np, torch, torch.nn as nn
warnings.filterwarnings('ignore')
import common as C
import run_experiments as RE
import run_extra as RX
import train_v3 as V
T = C.train_mod
from temporal_encoder import TransformerEncoder
from gnn import GAT
from rl_agent import PortfolioAgent

CFG = {'curve': dict(n_iters=48), 'head': dict(n_iters=12, freeze=True), 'small': dict(n_iters=12, small=True),
       'shuffle': dict(n_iters=12, shuffle=True)}


class SkipEmptyD(nn.Module):
    """như common.SkipEmpty nhưng với chiều đầu ra tùy chọn"""
    def __init__(self, enc, d):
        super().__init__(); self.enc = enc; self.d = d

    def forward(self, X):
        keep = X.abs().sum(dim=(1, 2)) > 0
        H = X.new_zeros(X.size(0), self.d)
        if keep.any():
            H[keep] = self.enc(X[keep])
        return H


def make_net(o):
    if o.get('small'):
        d = 16
        return (SkipEmptyD(TransformerEncoder(d_model=d, nhead=2, num_layers=1, dim_feedfwd=32), d),
                GAT(in_dim=d, hidden=4, out_dim=d, n_heads=4), PortfolioAgent(d_model=d, hidden=16))
    m = C.make_models('transformer', 'gat')
    return m['encoder'], m['gnn'], m['agent']


def shuffled(eps, rng):
    out = []
    for ep in eps:
        e = dict(ep); R = ep['R'].copy(); idx = np.where(ep['mask'].numpy())[0]
        R[idx] = R[rng.permutation(idx)]; e['R'] = R; out.append(e)
    return out


def score(net, eps):
    for x in net: x.eval()
    r = V.net_returns(V.run_policy(net, eps), eps, 'flat')
    for x in net: x.train()
    return V.sharpe(r) if len(eps) > 1 else float('nan')


def train(df, sp, cfg, seed, ppo_epochs=4, lr=3e-4, clip=0.2, c_v=0.5, c_e=0.01, gamma=0.99, lam=0.95, reward_clip=5.0):
    o = CFG[cfg]
    torch.manual_seed(seed); np.random.seed(seed)
    enc, gnn, agent = net = make_net(o)
    torch.manual_seed(seed); np.random.seed(seed)
    learn = [agent] if o.get('freeze') else [enc, gnn, agent]
    params = [p for x in learn for p in x.parameters()]
    opt = torch.optim.Adam(params, lr=lr)
    eps, veps = V.build_episodes(df, sp['train']), V.build_episodes(df, sp['val'])
    teps = V.build_episodes(df, sp['test'])
    if o.get('shuffle'):
        rng = np.random.default_rng(10_000 + seed); eps, veps = shuffled(eps, rng), shuffled(veps, rng)
    best, best_state, hist = -np.inf, None, []
    for it in range(o['n_iters']):
        dsr = T.DSR(); wp = None
        rewards, values, logp_old, actions = [], [], [], []
        with torch.no_grad():
            for k, ep in enumerate(eps):
                Z = gnn(C.te.apply_mask_to_embedding(enc(ep['X']), ep['mask']), ep['A'])
                w, lp, v = agent.act(Z, ep['mask'])
                wn = T.project_weights(w.numpy(), top_k=RE.TOP_K, w_max=RE.W_MAX)
                rnet = float(wn @ ep['R']) - V.cost_of(ep, wn - (wp if wp is not None else 0.0), 'flat')
                rewards.append(float(np.clip(dsr.step(rnet), -reward_clip, reward_clip)))
                values.append(float(v)); logp_old.append(float(lp)); actions.append(w); wp = wn
        adv, rets = T.compute_gae(rewards, values, gamma, lam)
        adv_t = torch.tensor(adv, dtype=torch.float32); adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        ret_t = torch.tensor(rets, dtype=torch.float32); lpold = torch.tensor(logp_old, dtype=torch.float32)
        for _ in range(ppo_epochs):
            opt.zero_grad()
            for k, ep in enumerate(eps):
                Z = gnn(C.te.apply_mask_to_embedding(enc(ep['X']), ep['mask']), ep['A'])
                lp, ent, v = agent.evaluate(Z, ep['mask'], actions[k])
                ratio = torch.exp(lp - lpold[k])
                a_loss = -torch.min(ratio * adv_t[k], torch.clamp(ratio, 1 - clip, 1 + clip) * adv_t[k])
                ((a_loss + c_v * (v - ret_t[k]) ** 2 - c_e * ent) / len(eps)).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        vs = score(net, veps)
        # theo dõi (không dùng để chọn mô hình): Sharpe tất định trên tập huấn luyện và tập kiểm tra (dữ liệu thật)
        rec = {'reward': float(np.mean(rewards)), 'val_sharpe': vs, 'train_sharpe': score(net, eps),
               'test_sharpe': score(net, teps)}
        hist.append(rec)
        if not np.isnan(vs) and vs > best:
            best = vs; best_state = [{a: b.clone() for a, b in x.state_dict().items()} for x in net]
    if best_state is not None:
        for x, st in zip(net, best_state): x.load_state_dict(st)
    n_par = sum(p.numel() for x in net for p in x.parameters())
    n_learn = sum(p.numel() for p in params)
    return net, hist, best, teps, n_par, n_learn


def run_job(job):
    torch.set_num_threads(1)
    cfg, kind = job[0], job[1]
    df = C.load_df(); t = time.time()
    if kind == 'wf':
        year, seed = job[2], job[3]; path = os.path.join(C.RESULTS, 'wf', f'v5_{cfg}_y{year}_seed{seed}.pkl')
        if os.path.exists(path): return job, 'skip'
        cd = C.CachedData(graph='A250', freq='M').install(); sp = RX.wf_split(sorted(cd.snap.keys()), year)
    else:
        seed = job[2]; path = os.path.join(C.RESULTS, f'v5_{cfg}_seed{seed}.pkl')
        if os.path.exists(path): return job, 'skip'
        C.CachedData(graph='A250', freq='M').install(); sp = C.quiet_split(df, 'M')
    net, hist, best, teps, n_par, n_learn = train(df, sp, cfg, seed)
    out = {'config': cfg, 'kind': kind, 'seed': seed, 'history': hist, 'best_val_sharpe': best,
           'n_params': n_par, 'n_learned': n_learn, 'test': V.evaluate(net, teps), 'train_seconds': time.time() - t}
    if kind == 'wf': out['year'] = year
    pickle.dump(out, open(path, 'wb'))
    return job, round(time.time() - t), round(out['test']['metrics']['sharpe'], 3)


if __name__ == '__main__':
    n_proc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    jobs = [('curve', 'main', s) for s in range(1, 11)]
    jobs += [(c, 'main', s) for s in range(1, 11) for c in ('shuffle', 'head', 'small')]
    jobs += [('shuffle', 'wf', y, s) for y in sorted(RX.WF_YEARS, reverse=True) for s in range(1, 5)]
    print(len(jobs), 'jobs', flush=True)
    with Pool(n_proc, maxtasksperchild=1) as p:
        for r in p.imap_unordered(run_job, jobs):
            print(time.strftime('%H:%M:%S'), r, flush=True)
