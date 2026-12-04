"""Dựng lại các chương của thesis_v2 theo khung bài báo ID333 từ các tệp chương gốc (thesis/chapters)."""
import os, re
SRC = os.path.join(os.path.dirname(__file__), '..', 'thesis', 'chapters')
DST = os.path.join(os.path.dirname(__file__), 'chapters')
F = {k: open(os.path.join(SRC, k + '.tex'), encoding='utf-8').read().split('\n')
     for k in ('02_tongquan', '03_cosolythuyet', '04_dulieu_mohinh', '05_thucnghiem', '06_thaoluan', '07_ketluan', '08_phuluc')}
LEV = ['chapter', 'section', 'subsection', 'subsubsection', 'paragraph']


def L(f, a, b):
    return '\n'.join(F[f][a - 1:b]) + '\n'


def shift(t, n):
    def rep(m):
        i = LEV.index(m.group(1)) + n
        return '\\' + LEV[i] + m.group(2) + '{'
    return re.sub(r'\\(chapter|section|subsection|subsubsection)(\*?)\{', rep, t)


def write(name, parts):
    s = '\n'.join(parts)
    s = re.sub(r'\n{3,}', '\n\n', s)
    open(os.path.join(DST, name + '.tex'), 'w', encoding='utf-8').write(s)


# ───── Chương 2: Các nghiên cứu liên quan ─────
write('02_lienquan', [
    r'\chapter{CÁC NGHIÊN CỨU LIÊN QUAN}', r'\label{ch:tongquan}', '',
    r'Chương này tổng quan các hướng nghiên cứu liên quan, theo hai nhóm như trong bài báo \cite{tran2026dynamic}: các phương pháp học sâu và học tăng cường cho tối ưu hóa danh mục (Mục~\ref{sec:rw-dlrl}), và các phương pháp dựa trên đồ thị (Mục~\ref{sec:rw-graph}); cuối chương xác định khoảng trống nghiên cứu. Nền tảng lý thuyết của các phương pháp được trình bày ở Phụ lục~\ref{ch:lythuyet}.', '',
    r'\section{Học sâu và học tăng cường cho tối ưu hóa danh mục}', r'\label{sec:rw-dlrl}', '',
    shift(L('02_tongquan', 6, 37), 1), shift(L('02_tongquan', 48, 57), 1),
    r'\section{Tối ưu hóa danh mục dựa trên đồ thị}', r'\label{sec:rw-graph}', '',
    shift(L('02_tongquan', 38, 47), 1), shift(L('02_tongquan', 58, 99), 1),
])

# ───── Chương 3: Phương pháp ─────
write('03_phuongphap', [
    r'\chapter{PHƯƠNG PHÁP}', r'\label{ch:mohinh}', '',
    r'Chương này trình bày phương pháp theo bốn bước như trong bài báo \cite{tran2026dynamic}: phát biểu bài toán (Mục~\ref{sec:overview}), xây dựng đồ thị tương quan dài hạn cùng các bằng chứng dữ liệu cho lựa chọn này (Mục~\ref{sec:graph}), biểu diễn cổ phiếu bằng Transformer và mạng chú ý đồ thị (Mục~\ref{sec:repr}), và huấn luyện tác tử PPO với phần thưởng là tỷ số Sharpe vi phân (Mục~\ref{sec:ppo}). Dữ liệu và thiết lập thực nghiệm được mô tả ở Mục~\ref{sec:setup}; chi tiết tiền xử lý ở Phụ lục~\ref{app:data}.', '',
    r'\section{Phát biểu bài toán}', r'\label{sec:overview}', '',
    L('04_dulieu_mohinh', 8, 48), shift(L('04_dulieu_mohinh', 374, 409), 0),
    L('04_dulieu_mohinh', 218, 333),
    r'\section{Biểu diễn Transformer--GAT}', r'\label{sec:repr}', '',
    shift(L('04_dulieu_mohinh', 334, 370), 1),
    r'\section{Huấn luyện PPO với phần thưởng DSR}', r'\label{sec:ppo}', '',
    L('04_dulieu_mohinh', 410, 422), shift(L('04_dulieu_mohinh', 423, 490), 1),
])

# ───── Chương 4: Thực nghiệm ─────
write('04_thucnghiem', [
    r'\chapter{THỰC NGHIỆM}', r'\label{ch:thucnghiem}', '',
    r'Chương này đánh giá tính khả thi của mô hình. Mục~\ref{sec:setup} mô tả dữ liệu, giao thức đánh giá và các chiến lược đối chứng. Mục~\ref{sec:overall} trình bày kết quả tổng thể trên giai đoạn kiểm tra 2024--2025 và trong kiểm định cuốn chiếu 2020--2025. Mục~\ref{sec:ablation-all} phân tích vai trò của từng thành phần: đồ thị dài hạn, bộ mã hóa, và bước học tăng cường. Mục~\ref{sec:discussion} thảo luận độ vững, điều kiện áp dụng và đánh giá tổng hợp tính khả thi. Các phân tích phụ (quá trình huấn luyện, hành vi chính sách, các thí nghiệm cải tiến) được trình bày ở Phụ lục~\ref{app:extra}.', '',
    r'\section{Thiết lập thực nghiệm}', r'\label{sec:setup}', '',
    r'\subsection{Dữ liệu}', r'\label{sec:data}', '',
    L('04_dulieu_mohinh', 53, 72), L('04_dulieu_mohinh', 92, 157), L('04_dulieu_mohinh', 171, 193),
    L('05_thucnghiem', 9, 45),
    L('05_thucnghiem', 46, 75), shift(L('05_thucnghiem', 76, 109), 1), shift(L('05_thucnghiem', 247, 296), 1),
    r'\section{Phân tích loại bỏ thành phần}', r'\label{sec:ablation-all}', '',
    r'Mục này lần lượt xem xét vai trò của đồ thị tương quan dài hạn, của từng thành phần kiến trúc, của bước học tăng cường so với các phương án không dùng học tăng cường, và của quá trình huấn luyện (đường cong học, số tham số, đối chứng xáo trộn).', '',
    shift(L('05_thucnghiem', 110, 184), 1), shift(L('05_thucnghiem', 318, 358), 1), shift(L('05_thucnghiem', 436, 467), 1),
    r'\section{Thảo luận}', r'\label{sec:discussion}', '',
    r'Mục này kiểm tra các điều kiện mà kết quả còn đứng vững -- tập cổ phiếu thanh khoản tốt, ảnh hưởng của nhóm vốn hóa lớn, khoảng tin cậy bootstrap và chi phí giao dịch --, rồi tổng hợp đánh giá tính khả thi và diễn giải các kết quả chính.', '',
    shift(L('05_thucnghiem', 297, 317), 1), shift(L('05_thucnghiem', 359, 377), 1),
    r'\subsection{Khoảng tin cậy, chi phí giao dịch và ràng buộc danh mục}', r'\label{sec:robust2}', '',
    r'Ba kiểm tra dưới đây không đòi hỏi huấn luyện lại mô hình: khoảng tin cậy bootstrap cho các chênh lệch tỷ số Sharpe, độ nhạy theo chi phí giao dịch, và cách tính luân chuyển cùng các ràng buộc danh mục. Độ nhạy theo cửa sổ ước lượng và ngưỡng tương quan của đồ thị được trình bày ở Phụ lục~\ref{sec:sensgraph}.', '',
    shift(L('05_thucnghiem', 397, 428), 1),
    shift(L('06_thaoluan', 6, 34), 1),
    r'Phần phân loại chi tiết những kết luận còn đứng vững, những kết luận âm tính và những kết luận không được rút ra được trình bày ở Phụ lục~\ref{sec:robust-conclusions}.', '',
])

# ───── Chương 5: Kết luận ─────
write('05_ketluan', [
    r'\chapter{KẾT LUẬN}', r'\label{ch:ketluan}', '',
    r'\section{Kết luận}', '', L('07_ketluan', 6, 26),
    r'\section{Hạn chế}', r'\label{sec:hanche}', '', L('07_ketluan', 28, 30),
    r'Phân tích chi tiết từng hạn chế được trình bày ở Phụ lục~\ref{sec:hanche-detail}.', '',
    r'\section{Hướng nghiên cứu tiếp theo}', r'\label{sec:caitien}', '', L('07_ketluan', 32, 41),
])

# ───── Phụ lục ─────
th = '\n'.join(F['03_cosolythuyet'][:269])
th = th.replace('Chương này trình bày các nền tảng lý thuyết', 'Phụ lục này trình bày các nền tảng lý thuyết', 1)
data = [r'\chapter{CHI TIẾT DỮ LIỆU VÀ TIỀN XỬ LÝ}', r'\label{app:data}', '',
        r'Phụ lục này trình bày chi tiết các bước xử lý dữ liệu được tóm tắt ở Mục~\ref{sec:data}.', '',
        shift(L('04_dulieu_mohinh', 73, 91), -1), shift(L('04_dulieu_mohinh', 158, 170), -1),
        L('04_dulieu_mohinh', 194, 217), L('08_phuluc', 139, 162)]
sens = shift(L('05_thucnghiem', 383, 396), -1).replace(r'\section{Độ nhạy theo cửa sổ ước lượng và ngưỡng tương quan}',
                                                        r'\section{Độ nhạy theo cửa sổ ước lượng và ngưỡng tương quan}' + '\n' + r'\label{sec:sensgraph}')
detail = L('06_thaoluan', 88, 131).replace(r'\label{sec:hanche}', r'\label{sec:hanche-detail}').replace(
    r'\label{sec:caitien}', r'\label{sec:caitien-detail}')
extra = [r'\chapter{THÍ NGHIỆM VÀ PHÂN TÍCH BỔ SUNG}', r'\label{app:extra}', '',
         r'Phụ lục này trình bày các phân tích phụ được tóm tắt hoặc dẫn chiếu trong Chương~\ref{ch:thucnghiem} và Chương~\ref{ch:ketluan}.', '',
         L('05_thucnghiem', 185, 246), sens,
         r'\section{Diễn giải các kết quả chính}', r'\label{sec:interpret}', '', L('06_thaoluan', 37, 62),
         shift(L('06_thaoluan', 63, 75), -1), L('05_thucnghiem', 429, 435), L('08_phuluc', 179, 258),
         L('06_thaoluan', 76, 87), detail, L('08_phuluc', 163, 173)]
write('08_phuluc', [th, ''] + data + [''] + extra + ['', L('08_phuluc', 1, 135)])
import glob
for f in glob.glob(os.path.join(DST, '0[2-8]*.tex')):
    t = open(f, encoding='utf-8').read()
    t = t.replace(r'\ref{sec:agent}', r'\ref{sec:overview}').replace(r'Chương~\ref{ch:thaoluan}', r'Mục~\ref{sec:discussion}').replace(r'\ref{ch:thaoluan}', r'\ref{sec:discussion}').replace(r'Chương~\ref{ch:lythuyet}', r'Phụ lục~\ref{ch:lythuyet}').replace('theo ba khía cạnh đã đặt ra ở phần Mở đầu', 'theo các câu hỏi nghiên cứu đặt ra ở Chương~\\ref{ch:gioithieu}')
    t = t.replace(r'\section{Đồ thị tương quan dài hạn}', r'\section{Xây dựng đồ thị tương quan dài hạn}')
    open(f, 'w', encoding='utf-8').write(t)
print('ok')
