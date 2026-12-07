"""
Dựng bản Word (luanvan.docx) từ mã LaTeX, giữ bố cục gần giống bản PDF.

Cần: đã biên dịch main.pdf (để có main.aux, main.bbl), pandoc, python-docx, xelatex, pdftoppm.
Chạy:  cd thesis && python3 build_docx.py [thư_mục_tạm]
Kết quả: ../luanvan.docx
"""
import os, re, sys, shutil, subprocess, glob, copy
from docx import Document
from docx.shared import Pt, Cm, Twips
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '_docx_build'))
OUT = os.path.join(HERE, '..', 'luanvan_khung_baibao.docx')
FONT = 'Times New Roman'
TEXT_W = Cm(21 - 3.5 - 2)          # bề rộng vùng chữ
MARK = {}                          # đánh dấu dùng cho hậu xử lý

# ───────────────────────── 0. chuẩn bị thư mục ─────────────────────────
if os.path.exists(W):
    shutil.rmtree(W)
os.makedirs(W)
for x in ('main.tex', 'references.bib', 'chapters', 'tables', 'figures'):
    s = os.path.join(HERE, x)
    (shutil.copytree if os.path.isdir(s) else shutil.copy)(s, os.path.join(W, x))
run = lambda cmd, **k: subprocess.run(cmd, shell=True, check=True, cwd=W, **k)

# ───────────────────────── 1. số hiệu từ main.aux / main.bbl ─────────────────────────
aux = open(os.path.join(HERE, 'main.aux'), encoding='utf-8').read()
LABEL = dict(re.findall(r'\\newlabel\{([^}]+)\}\{\{([^}]*)\}', aux))
BIB = {k: i + 1 for i, k in enumerate(re.findall(r'\\entry\{([^}]+)\}',
                                                 open(os.path.join(HERE, 'main.bbl'), encoding='utf-8').read()))}


def brace(s, i):
    """s[i] == '{' -> chỉ số của '}' tương ứng."""
    d = 0
    for j in range(i, len(s)):
        if s[j] == '{' and s[j - 1] != '\\':
            d += 1
        elif s[j] == '}' and s[j - 1] != '\\':
            d -= 1
            if d == 0:
                return j
    raise ValueError('unbalanced')


def cite_nums(keys):
    n = sorted(BIB[k.strip()] for k in keys.split(',') if k.strip())
    out, i = [], 0
    while i < len(n):                       # nén dãy liên tiếp như numeric-comp
        j = i
        while j + 1 < len(n) and n[j + 1] == n[j] + 1:
            j += 1
        out.append(str(n[i]) if j == i else (f'{n[i]}, {n[j]}' if j == i + 1 else f'{n[i]}–{n[j]}'))
        i = j + 1
    return ', '.join(out)


# ───────────────────────── 2. hình tikz và thuật toán -> PNG ─────────────────────────
pre = (r'\documentclass[border=6pt]{standalone}\usepackage[fontsize=13pt]{scrextend}\usepackage{fontspec}'
       r'\usepackage{amsmath,amssymb}\usepackage{unicode-math}\setmainfont{TeX Gyre Termes}\setmathfont{TeX Gyre Termes Math}'
       r'\usepackage{tikz}\usetikzlibrary{arrows.meta,positioning,calc,fit,backgrounds}\usepackage{algorithm}'
       r'\usepackage[noend]{algpseudocode}\newcommand{\R}{\mathbb{R}}\newcommand{\T}{^{\top}}'
       r'\DeclareMathOperator{\Dir}{Dir}\DeclareMathOperator{\clip}{clip}'
       r'\renewcommand{\algorithmicrequire}{\textbf{Đầu vào:}}\renewcommand{\algorithmicensure}{\textbf{Đầu ra:}}')
ch4 = open(os.path.join(W, 'chapters', '03_phuongphap.tex'), encoding='utf-8').read()
tikz = re.search(r'\\begin\{tikzpicture\}\[font.*?\\end\{tikzpicture\}', ch4, re.S).group(0)
alg = re.search(r'\\begin\{algorithmic\}.*?\\end\{algorithmic\}', ch4, re.S).group(0)
alg = re.sub(r'\\eqref\{([^}]+)\}', lambda m: f'({LABEL[m.group(1)]})', alg)
open(os.path.join(W, 'pipe.tex'), 'w').write(pre + r'\begin{document}' + tikz + r'\end{document}')
open(os.path.join(W, 'alg.tex'), 'w').write(pre + r'\begin{document}\begin{minipage}{15cm}\small' + alg +
                                             r'\end{minipage}\end{document}')
for n, out in (('pipe', 'pipeline'), ('alg', 'algorithm')):
    run(f'xelatex -interaction=nonstopmode {n}.tex > /dev/null 2>&1 || true')
    run(f'pdftoppm -r 220 -png -singlefile {n}.pdf figures/{out}')
for f in glob.glob(os.path.join(W, 'figures', '*.pdf')):
    run(f'pdftoppm -r 200 -png -singlefile "{f}" "{f[:-4]}"')

# ───────────────────────── 3. tiền xử lý LaTeX ─────────────────────────
FILES = ['00_frontmatter', '00_kyhieu', '01_gioithieu', '02_lienquan', '03_phuongphap', '04_thucnghiem',
         '05_ketluan', '08_phuluc']
cnt = {'ch': 0, 'sec': 0, 'sub': 0, 'eq': 0, 'app': False}
eq_check = []


def number_headings(s, appendix):
    out, i = [], 0
    pat = re.compile(r'\\(chapter|section|subsection)(\*?)\{')
    while True:
        m = pat.search(s, i)
        if not m:
            out.append(s[i:]); break
        j = brace(s, m.end() - 1)
        title = s[m.end():j]
        out.append(s[i:m.start()])
        kind, star = m.group(1), m.group(2)
        if star:
            out.append(m.group(0) + title + '}')
        elif kind == 'chapter':
            cnt['ch'] += 1; cnt['sec'] = 0; cnt['eq'] = 0
            num = chr(64 + cnt['ch']) if appendix else str(cnt['ch'])
            cnt['chs'] = num
            word = 'PHỤ LỤC' if appendix else 'CHƯƠNG'
            out.append(r'\chapter*{' + f'{word} {num}. ' + title + '}')
        elif kind == 'section':
            cnt['sec'] += 1; cnt['sub'] = 0
            out.append(r'\section*{' + f"{cnt['chs']}.{cnt['sec']}. " + title + '}')
        else:
            cnt['sub'] += 1
            out.append(r'\subsection*{' + f"{cnt['chs']}.{cnt['sec']}.{cnt['sub']}. " + title + '}')
        i = j + 1
    return ''.join(out)


def number_equations(s):
    def rep(m):
        body = m.group(1)
        if 'chs' in cnt:
            cnt['eq'] += 1
            num = f"{cnt['chs']}.{cnt['eq']}"
        lab = re.search(r'\\label\{([^}]+)\}', body)
        if lab:
            eq_check.append((lab.group(1), num, LABEL.get(lab.group(1))))
        body = re.sub(r'\\label\{[^}]+\}', '', body).strip()
        return f'\n\n$$ {body} \\quad\\text{{EQNO{num}}} $$\n\nEQAFTER '
    # đánh số tuần tự theo thứ tự xuất hiện, cùng lúc với tiêu đề chương
    return re.sub(r'\\begin\{equation\}(.*?)\\end\{equation\}\s*', rep, s, flags=re.S)


SHORT = {}


def floats(s):
    """Gắn tiền tố 'Hình n.' / 'Bảng n.' / 'Thuật toán n.' vào chú thích."""
    def rep(m):
        env, body = m.group(1), m.group(2)
        lab = re.search(r'\\label\{([^}]+)\}', body)
        num = LABEL[lab.group(1)] if lab else '?'
        word = {'figure': 'Hình', 'table': 'Bảng', 'algorithm': 'Thuật toán', 'longtable': 'Bảng'}[env]
        mm = re.search(r'\\caption(\[([^]]*)\])?\{', body)
        if mm:
            k, j = mm.start(), brace(body, mm.end() - 1)
            cap = body[mm.end():j]
            short = mm.group(2) if mm.group(2) else re.sub(r'\$[^$]*\$', '', cap)
            SHORT[f'{word} {num}.'] = short.replace('--', '–').strip()
            body = body[:k] + r'\caption{\textbf{' + f'{word} {num}.' + '} ' + cap + '}' + body[j + 1:]
        if env == 'algorithm':
            cap = re.search(r'\\caption\{(.*)\}\s*\\label', body, re.S).group(1)
            return ('\n\nALGCAP ' + cap + '\n\n'
                    '\\includegraphics[width=\\textwidth]{algorithm.png}\n\n')
        return f'\\begin{{{env}}}' + body + f'\\end{{{env}}}'
    return re.sub(r'\\begin\{(figure|table|algorithm|longtable)\}(?:\[[^]]*\])?(.*?)\\end\{\1\}', rep, s, flags=re.S)


def refs(s):
    s = re.sub(r'\\eqref\{([^}]+)\}', lambda m: f'({LABEL[m.group(1)]})', s)
    s = re.sub(r'\\ref\{([^}]+)\}', lambda m: LABEL[m.group(1)], s)
    s = re.sub(r'\\cite\[([^]]*)\]\{([^}]+)\}', lambda m: f'[{cite_nums(m.group(2))}, {m.group(1)}]', s)
    s = re.sub(r'\\cite\{([^}]+)\}', lambda m: f'[{cite_nums(m.group(1))}]', s)
    return s


for name in FILES:
    if name == '08_phuluc':
        cnt['ch'] = 0
    p = os.path.join(W, 'chapters', name + '.tex')
    s = open(p, encoding='utf-8').read()
    s = re.sub(r'\\input\{tables/([^}]+)\}', lambda m: open(os.path.join(W, 'tables', m.group(1) + '.tex'),
                                                             encoding='utf-8').read(), s)
    s = re.sub(r'\\begin\{adjustbox\}\{[^}]*\}(.*?)\\end\{adjustbox\}', r'\1', s, flags=re.S)
    def tabx(m):
        spec = m.group(1)
        spec = re.sub(r'>\{[^{}]*\}', '', spec).replace('X', 'p{5cm}')
        return '\\begin{tabular}{' + spec + '}'
    s = re.sub(r'\\begin\{tabularx\}\{[^}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}', tabx, s)
    s = s.replace(r'\end{tabularx}', r'\end{tabular}')
    def clean_tab(m):
        t = m.group(0)
        t = re.sub(r'\\cmidrule(\([a-z]*\))?\{[^}]*\}', '', t)
        t = t.replace(r'\addlinespace', '')
        t = re.sub(r'\n\s*\n', '\n', t)
        t = re.sub(r'(\\multicolumn\{\d+\}\{)@\{\}', r'\1', t)
        k = t.find(r'\midrule')
        if k >= 0:
            t = t[:k + 8] + t[k + 8:].replace(r'\midrule', '')
        return t
    s = re.sub(r'\\begin\{(tabular|longtable)\}.*?\\end\{\1\}', clean_tab, s, flags=re.S)
    s = s.replace(tikz, r'\includegraphics[width=\textwidth]{pipeline.png}')
    s = re.sub(r'(\\includegraphics(\[[^]]*\])?\{[^}]+)\.pdf\}', r'\1.png}', s)
    if name == '00_frontmatter':
        s = re.sub(r'\\begin\{titlepage\}.*?\\end\{titlepage\}\s*', '', s, flags=re.S)
        s = 'COVERMARK\n\n' + s
        # khối chữ ký
        s = re.sub(r'\\begin\{flushright\}\s*\\begin\{minipage\}\{7cm\}\\centering\s*(.*?)\\end\{minipage\}\s*\\end\{flushright\}',
                   lambda m: '\n\n' + '\n\n'.join('SIGN' + x.strip() for x in re.split(r'\\\\(?:\[[^]]*\])?', m.group(1))) + '\n\n',
                   s, flags=re.S)
        s = s.replace(r'\vspace{1cm}', '')
    s = floats(s)
    # tiêu đề và công thức phải được đánh số theo đúng thứ tự xuất hiện: xử lý chung một lượt
    parts = re.split(r'(\\(?:chapter|section|subsection)\*?\{|\\begin\{equation\}.*?\\end\{equation\}\s*)', s, flags=re.S)
    s2, k = '', 0
    while k < len(parts):
        x = parts[k]
        if x.startswith('\\begin{equation}'):
            s2 += number_equations(x)
        elif re.match(r'\\(chapter|section|subsection)\*?\{$', x):
            rest = x + parts[k + 1]
            # ghép đủ tiêu đề (có thể chứa ngoặc lồng)
            while True:
                try:
                    brace(rest, len(x) - 1); break
                except ValueError:
                    k += 1; rest += parts[k + 1]
            s2 += number_headings(rest, appendix=(name == '08_phuluc'))
            k += 1
        else:
            s2 += x
        k += 1
    s = refs(s2)
    open(p, 'w', encoding='utf-8').write(s)

bad = [x for x in eq_check if x[1] != x[2]]
assert not bad, f'số công thức lệch: {bad}'

m = open(os.path.join(W, 'main.tex'), encoding='utf-8').read()
m = m.replace(r'\tableofcontents', '\\chapter*{MỤC LỤC}\n\nTOCMARK\n\n')
m = m.replace(r'\listoffigures', '\\chapter*{DANH MỤC HÌNH VẼ}\n\nLOFMARK\n\n')
m = m.replace(r'\listoftables', '\\chapter*{DANH MỤC BẢNG BIỂU}\n\nLOTMARK\n\n')
m = re.sub(r'\\addcontentsline\{[^}]*\}\{[^}]*\}\{[^}]*\}', '', m)
m = m.replace(r'\printbibliography', '\\chapter*{TÀI LIỆU THAM KHẢO}\n\nBIBMARK\n\n')
m = m.replace(r'\pagenumbering{roman}', 'SECTMARK\n\n').replace(r'\clearpage\pagenumbering{arabic}', 'SECTMARK\n\n')
open(os.path.join(W, 'main.tex'), 'w', encoding='utf-8').write(m)

# ───────────────────────── 4. tài liệu tham khảo (lấy nguyên văn từ PDF) ─────────────────────────
toc = open(os.path.join(HERE, 'main.toc'), encoding='utf-8').read()
txt = subprocess.run(['pdftotext', '-raw', os.path.join(HERE, 'main.pdf'), '-'], capture_output=True, text=True).stdout
a = txt.index('TÀI LIỆU THAM KHẢO\n[1]')
b = txt.index('PHỤ LỤC A', a)
bibtxt = re.sub(r'\n\d+\n?\f?', '\n', txt[a + len('TÀI LIỆU THAM KHẢO\n'):b])   # bỏ số trang
bibtxt = bibtxt.replace('\f', '')
words = set(re.findall(r'\w+', open(os.path.join(HERE, 'references.bib'), encoding='utf-8').read().lower()))


def join(lines):
    out = ''
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if out.endswith('-'):
            w1 = re.search(r'(\w+)-$', out); w2 = re.match(r'(\w+)', ln)
            if w1 and w2 and (w1.group(1) + w2.group(1)).lower() in words and \
                    (w1.group(1) + '-' + w2.group(1)).lower() not in open(os.path.join(HERE, 'references.bib'), encoding='utf-8').read().lower():
                out = out[:-1] + ln
            else:
                out += ln
        else:
            out += (' ' if out else '') + ln
    return out


entries = re.split(r'\n(?=\[\d+\] )', '\n' + bibtxt.strip())
BIBENTRIES = []
for e in entries:
    e = e.strip()
    if not e:
        continue
    mm = re.match(r'\[(\d+)\] (.*)', e, re.S)
    BIBENTRIES.append((mm.group(1), join(mm.group(2).split('\n'))))
assert len(BIBENTRIES) == len(BIB), (len(BIBENTRIES), len(BIB))
bibsrc = open(os.path.join(HERE, 'references.bib'), encoding='utf-8').read()
DOI = {}
for mm in re.finditer(r'@\w+\{([^,]+),(.*?)\n\}', bibsrc, re.S):
    d = re.search(r'\bdoi\s*=\s*\{([^}]*)\}', mm.group(2))
    if d: DOI[mm.group(1).strip()] = d.group(1).strip()
KEY = {v: k for k, v in BIB.items()}
for i, (n, e) in enumerate(BIBENTRIES):
    k = KEY[int(n)]
    ep = re.search(r'@\w+\{' + re.escape(k) + r',.*?eprint\s*=\s*\{([^}]*)\}', bibsrc, re.S)
    if ep and 'arXiv:' in e and ep.group(0).count('@') == 1:
        e = re.sub(r'arXiv:\s*[^\s]*(\s*\.)*', 'arXiv: ' + ep.group(1) + '.', e)
    if k in DOI and 'DOI:' in e:
        e = e[:e.index('DOI:')] + 'DOI: ' + DOI[k] + '.'
    BIBENTRIES[i] = (n, e)

# ───────────────────────── 5. reference.docx ─────────────────────────
run('pandoc -o ref.docx --print-default-data-file reference.docx')
ref = Document(os.path.join(W, 'ref.docx'))


def set_font(style, size=None, bold=None, italic=None, color=True):
    st = style
    st.font.name = FONT
    rpr = st.element.get_or_add_rPr()
    rf = rpr.find(qn('w:rFonts'))
    if rf is None:
        rf = OxmlElement('w:rFonts'); rpr.insert(0, rf)
    for k in list(rf.attrib):
        del rf.attrib[k]
    for k in ('w:ascii', 'w:hAnsi', 'w:cs', 'w:eastAsia'):
        rf.set(qn(k), FONT)
    if size: st.font.size = Pt(size)
    if bold is not None: st.font.bold = bold
    if italic is not None: st.font.italic = italic
    if color:
        c = rpr.find(qn('w:color'))
        if c is not None: rpr.remove(c)


def para(style, align=None, before=0, after=0, line=1.5, first=None, left=None, keep=None, pagebreak=None):
    pf = style.paragraph_format
    if align is not None: pf.alignment = align
    pf.space_before = Pt(before); pf.space_after = Pt(after)
    pf.line_spacing = line
    if first is not None: pf.first_line_indent = first
    if left is not None: pf.left_indent = left
    if keep is not None: pf.keep_with_next = keep
    if pagebreak is not None: pf.page_break_before = pagebreak


S = {st.name: st for st in ref.styles}
for nm in ('Normal', 'Body Text', 'First Paragraph', 'Compact', 'Block Text', 'Footnote Text', 'Bibliography'):
    try:
        st = S[nm]
    except KeyError:
        continue
    set_font(st, 13)
for nm in ('Body Text', 'First Paragraph'):
    para(S[nm], WD_ALIGN_PARAGRAPH.JUSTIFY, 0, 3, 1.5, Cm(1))
para(S['Normal'], None, 0, 0, 1.5)
para(S['Compact'], WD_ALIGN_PARAGRAPH.JUSTIFY, 0, 0, 1.5, Cm(0))
set_font(S['Footnote Text'], 11); para(S['Footnote Text'], None, 0, 0, 1.0)
for nm, sz, b, i, al, bf, af in (('Heading 1', 14, True, False, WD_ALIGN_PARAGRAPH.CENTER, 0, 24),
                                 ('Heading 2', 13.5, True, False, WD_ALIGN_PARAGRAPH.LEFT, 14, 6),
                                 ('Heading 3', 13, True, True, WD_ALIGN_PARAGRAPH.LEFT, 10, 4),
                                 ('Heading 4', 13, False, True, WD_ALIGN_PARAGRAPH.LEFT, 6, 2),
                                 ('Title', 16, True, False, WD_ALIGN_PARAGRAPH.CENTER, 0, 12)):
    set_font(S[nm], sz, b, i)
    para(S[nm], al, bf, af, 1.3, Cm(0), keep=True, pagebreak=(nm == 'Heading 1'))
for nm in ('Image Caption', 'Table Caption', 'Caption'):
    set_font(S[nm], 12, False, False)
    para(S[nm], WD_ALIGN_PARAGRAPH.CENTER, 4, 8, 1.15, Cm(0))
S['Table Caption'].paragraph_format.keep_with_next = True
try:
    set_font(S['Source Code'], 10); S['Source Code'].font.name = 'Courier New'
except KeyError:
    pass
for nm in ('TOC Heading',):
    try: set_font(S[nm], 14, True)
    except KeyError: pass
sec = ref.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin, sec.right_margin, sec.top_margin, sec.bottom_margin = Cm(3.5), Cm(2), Cm(3), Cm(3)
ref.save(os.path.join(W, 'ref.docx'))

# ───────────────────────── 6. pandoc ─────────────────────────
run('pandoc main.tex -f latex -o raw.docx --reference-doc=ref.docx --resource-path=.:figures')

# ───────────────────────── 7. hậu xử lý ─────────────────────────
doc = Document(os.path.join(W, 'raw.docx'))
body = doc.element.body


def new_p(text='', bold=False, size=13, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=0, italic=False, left=None,
          line=1.15):
    p = OxmlElement('w:p')
    from docx.text.paragraph import Paragraph
    P = Paragraph(p, doc._body)
    P.style = doc.styles['Normal']
    pf = P.paragraph_format
    pf.alignment = align; pf.space_before = Pt(before); pf.space_after = Pt(after); pf.line_spacing = line
    pf.first_line_indent = Cm(0)
    if left is not None: pf.left_indent = left
    for k, ln in enumerate(text.split('\n')):
        r = P.add_run(ln); r.bold = bold; r.italic = italic; r.font.size = Pt(size)
        if k < len(text.split('\n')) - 1:
            r.add_break()
    return p


def page_break_p():
    p = OxmlElement('w:p'); r = OxmlElement('w:r'); br = OxmlElement('w:br'); br.set(qn('w:type'), 'page')
    r.append(br); p.append(r); return p


def field_p(instr, placeholder):
    p = OxmlElement('w:p')
    def r_(child):
        r = OxmlElement('w:r'); r.append(child); p.append(r)
    fc = OxmlElement('w:fldChar'); fc.set(qn('w:fldCharType'), 'begin'); fc.set(qn('w:dirty'), 'true'); r_(fc)
    it = OxmlElement('w:instrText'); it.set(qn('xml:space'), 'preserve'); it.text = f' {instr} '; r_(it)
    fc = OxmlElement('w:fldChar'); fc.set(qn('w:fldCharType'), 'separate'); r_(fc)
    t = OxmlElement('w:t'); t.text = placeholder; r_(t)
    fc = OxmlElement('w:fldChar'); fc.set(qn('w:fldCharType'), 'end'); r_(fc)
    return p


def sect_pr(kind, border=False):
    """kind: None (không số trang) | 'roman' | 'decimal'"""
    sp = copy.deepcopy(body.find(qn('w:sectPr')))
    for tag in ('w:footerReference', 'w:headerReference', 'w:pgNumType', 'w:pgBorders', 'w:titlePg'):
        for e in sp.findall(qn(tag)):
            sp.remove(e)
    t = sp.find(qn('w:type'))
    if t is None:
        t = OxmlElement('w:type'); sp.insert(0, t)
    t.set(qn('w:val'), 'nextPage')
    if kind:
        sp.insert(0, footer_ref(kind))
        pn = OxmlElement('w:pgNumType'); pn.set(qn('w:start'), '1')
        pn.set(qn('w:fmt'), 'lowerRoman' if kind == 'roman' else 'decimal')
        pgmar = sp.find(qn('w:pgMar')); pgmar.addnext(pn)
    if border:
        pb = OxmlElement('w:pgBorders'); pb.set(qn('w:offsetFrom'), 'text')
        for side, space in (('top', 31), ('left', 22), ('bottom', 31), ('right', 20)):
            e = OxmlElement(f'w:{side}'); e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), '18')
            e.set(qn('w:space'), str(space)); e.set(qn('w:color'), '000000'); pb.append(e)
        sp.find(qn('w:pgMar')).addnext(pb)
    return sp


FOOTERS = {}


def footer_ref(kind):
    if kind not in FOOTERS:
        from docx.opc.constants import RELATIONSHIP_TYPE as RT
        from docx.opc.packuri import PackURI
        from docx.parts.hdrftr import FooterPart
        fp = FooterPart.new(doc.part.package)
        fp.partname = PackURI(f'/word/footer_{kind}.xml')
        ftr = fp.element
        p = OxmlElement('w:p'); ppr = OxmlElement('w:pPr'); jc = OxmlElement('w:jc'); jc.set(qn('w:val'), 'center')
        ppr.append(jc); p.append(ppr)
        for typ, txt in (('begin', None), (None, ' PAGE '), ('separate', None), (None, None), ('end', None)):
            r = OxmlElement('w:r'); rpr = OxmlElement('w:rPr'); rf = OxmlElement('w:rFonts')
            rf.set(qn('w:ascii'), FONT); rf.set(qn('w:hAnsi'), FONT); rpr.append(rf)
            sz = OxmlElement('w:sz'); sz.set(qn('w:val'), '26'); rpr.append(sz); r.append(rpr)
            if typ:
                fc = OxmlElement('w:fldChar'); fc.set(qn('w:fldCharType'), typ); r.append(fc)
            elif txt:
                it = OxmlElement('w:instrText'); it.set(qn('xml:space'), 'preserve'); it.text = txt; r.append(it)
            else:
                t = OxmlElement('w:t'); t.text = '1'; r.append(t)
            p.append(r)
        ftr.append(p)
        FOOTERS[kind] = doc.part.relate_to(fp, RT.FOOTER)
    fr = OxmlElement('w:footerReference'); fr.set(qn('w:type'), 'default'); fr.set(qn('r:id'), FOOTERS[kind])
    return fr


def ptext(p):
    return ''.join(t.text or '' for t in p.iter(qn('w:t')))


def end_section_before(p, sp):
    """Kết thúc section ngay trước đoạn p bằng sectPr sp."""
    prev = p.getprevious()
    holder = OxmlElement('w:p'); ppr = OxmlElement('w:pPr'); ppr.append(sp); holder.append(ppr)
    p.addprevious(holder)


def no_pagebreak(p):
    ppr = p.find(qn('w:pPr'))
    if ppr is None:
        ppr = OxmlElement('w:pPr'); p.insert(0, ppr)
    e = OxmlElement('w:pageBreakBefore'); e.set(qn('w:val'), '0')
    ppr.insert(1 if ppr.find(qn('w:pStyle')) is not None else 0, e)


# 7a. bìa chính và bìa phụ
cover = [p for p in body.iter(qn('w:p')) if ptext(p).strip() == 'COVERMARK'][0]
title = ('NGHIÊN CỨU MÔ HÌNH HỌC SÂU LAI TRONG TỐI ƯU HÓA DANH MỤC ĐẦU TƯ CHO NHÓM CỔ PHIẾU '
         'CÓ MỐI QUAN HỆ TƯƠNG QUAN DÀI HẠN TẠI THỊ TRƯỜNG VIỆT NAM')
els = [new_p('ĐẠI HỌC QUỐC GIA HÀ NỘI', size=14),
       new_p('TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN', bold=True, size=14),
       new_p('───────────', size=12),
       new_p('ĐINH HẢI LƯƠNG', bold=True, size=14, before=110),
       new_p(title, bold=True, size=16, before=70, line=1.4),
       new_p('LUẬN VĂN THẠC SĨ KHOA HỌC', bold=True, size=14, before=70),
       new_p('Hà Nội - 2026', bold=True, size=14, before=190),
       page_break_p(),
       new_p('ĐẠI HỌC QUỐC GIA HÀ NỘI', size=14),
       new_p('TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN', bold=True, size=14),
       new_p('───────────', size=12),
       new_p('ĐINH HẢI LƯƠNG', bold=True, size=14, before=75),
       new_p(title, bold=True, size=16, before=40, line=1.4),
       new_p('Chuyên ngành: Khoa học dữ liệu', size=14, align=WD_ALIGN_PARAGRAPH.LEFT, left=Cm(2), before=34),
       new_p('Mã học viên: 24007802', size=14, align=WD_ALIGN_PARAGRAPH.LEFT, left=Cm(2), before=6),
       new_p('LUẬN VĂN THẠC SĨ KHOA HỌC', bold=True, size=14, before=30),
       new_p('NGƯỜI HƯỚNG DẪN KHOA HỌC:', size=14, align=WD_ALIGN_PARAGRAPH.RIGHT, before=34, after=8),
       new_p('PGS. TS. Trần Trọng Hiếu', size=14, align=WD_ALIGN_PARAGRAPH.RIGHT),
       new_p('ThS. Nguyễn Thị Hồng Khánh', size=14, align=WD_ALIGN_PARAGRAPH.RIGHT),
       new_p('Hà Nội - 2026', bold=True, size=14, before=80)]
for e in els:
    cover.addprevious(e)
first_after = cover.getnext()
body.remove(cover)
end_section_before(first_after, sect_pr(None, border=True))
no_pagebreak(first_after)

# 7b. các section: tiền mục (không số) | mục lục... (số La Mã) | thân bài (số Ả Rập)
marks = [p for p in body.iter(qn('w:p')) if ptext(p).strip() == 'SECTMARK']
kinds = [None, 'roman']
for p, k in zip(marks, kinds):
    nxt = p.getnext()
    body.remove(p)
    end_section_before(nxt, sect_pr(k))
    no_pagebreak(nxt)
fs = body.find(qn('w:sectPr'))
newfs = sect_pr('decimal'); newfs.find(qn('w:type')).set(qn('w:val'), 'nextPage')
body.replace(fs, newfs)

# 7c. mục lục, danh mục hình, bảng; tài liệu tham khảo
for p in list(body.iter(qn('w:p'))):
    t = ptext(p).strip()
    if t == 'TOCMARK':
        p.addprevious(field_p('TOC \\o "1-3" \\h \\z \\u', 'Nhấn chuột phải → Update Field (hoặc F9) để hiển thị mục lục.'))
        body.remove(p)
    elif t == 'LOFMARK':
        p.addprevious(field_p('TOC \\h \\z \\f h', 'Nhấn F9 để cập nhật danh mục hình vẽ.'))
        body.remove(p)
    elif t == 'LOTMARK':
        p.addprevious(field_p('TOC \\h \\z \\f b', 'Nhấn F9 để cập nhật danh mục bảng biểu.'))
        body.remove(p)
    elif t == 'BIBMARK':
        for n, e in BIBENTRIES:
            q = new_p(f'[{n}]\t{e}', size=13, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=4, left=Cm(1.1), line=1.2)
            pf_ = q.find(qn('w:pPr'))
            ind = pf_.find(qn('w:ind')); ind.set(qn('w:hanging'), str(int(Cm(1.1).twips)))
            if ind.get(qn('w:firstLine')) is not None: del ind.attrib[qn('w:firstLine')]
            tabs = OxmlElement('w:tabs'); tb = OxmlElement('w:tab'); tb.set(qn('w:val'), 'left')
            tb.set(qn('w:pos'), str(int(Cm(1.1).twips))); tabs.append(tb); pf_.insert(1, tabs)
            p.addprevious(q)
        body.remove(p)

# 7d. công thức: số ở lề phải
CENTER, RIGHT = int(TEXT_W.twips / 2), int(TEXT_W.twips)
M = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
for mr in list(body.iter(f'{{{M}}}r')):
    t = ''.join(x.text or '' for x in mr.iter(f'{{{M}}}t'))
    if not t.startswith('EQNO'):
        continue
    num = t[4:]
    omath = mr.getparent()
    prev = mr.getprevious()
    if prev is not None and prev.tag == f'{{{M}}}r' and not ''.join(x.text or '' for x in prev.iter(f'{{{M}}}t')).strip():
        omath.remove(prev)
    omath.remove(mr)
    while omath.tag != f'{{{M}}}oMath':
        omath = omath.getparent()
    omp = omath.getparent()
    p = omp
    while p.tag != qn('w:p'):
        p = p.getparent()
    if omp.tag == f'{{{M}}}oMathPara':
        omp.addprevious(omath); omp.getparent().remove(omp)
    ppr = p.find(qn('w:pPr'))
    if ppr is None:
        ppr = OxmlElement('w:pPr'); p.insert(0, ppr)
    tabs = OxmlElement('w:tabs')
    for v, pos in (('center', CENTER), ('right', RIGHT)):
        tb = OxmlElement('w:tab'); tb.set(qn('w:val'), v); tb.set(qn('w:pos'), str(pos)); tabs.append(tb)
    ppr.append(tabs)
    ind = OxmlElement('w:ind'); ind.set(qn('w:firstLine'), '0'); ppr.append(ind)
    jc = OxmlElement('w:jc'); jc.set(qn('w:val'), 'left'); ppr.append(jc)
    def tabrun(text=None):
        r = OxmlElement('w:r'); r.append(OxmlElement('w:tab'))
        if text:
            tt = OxmlElement('w:t'); tt.text = text; r.append(tt)
        return r
    omath.addprevious(tabrun())
    omath.addnext(tabrun(f'({num})'))

# 7e. đoạn tiếp sau công thức: không thụt đầu dòng; đánh dấu chữ ký
for p in list(body.iter(qn('w:p'))):
    ts = list(p.iter(qn('w:t')))
    full = ''.join(t.text or '' for t in ts)
    for key in ('EQAFTER', 'SIGN', 'ALGCAP'):
        if full.lstrip().startswith(key):
            for t in ts:
                if t.text and key in t.text:
                    t.text = t.text.replace(key + ' ', '', 1).replace(key, '', 1); break
            ppr = p.find(qn('w:pPr'))
            if ppr is None:
                ppr = OxmlElement('w:pPr'); p.insert(0, ppr)
            if key == 'ALGCAP':
                ps_ = ppr.find(qn('w:pStyle'))
                if ps_ is None:
                    ps_ = OxmlElement('w:pStyle'); ppr.insert(0, ps_)
                ps_.set(qn('w:val'), 'TableCaption')
            elif key == 'EQAFTER':
                ind = OxmlElement('w:ind'); ind.set(qn('w:firstLine'), '0'); ppr.append(ind)
                if not ''.join(t.text or '' for t in ts).strip() and p.find(f'.//{{{M}}}oMath') is None:
                    p.getparent().remove(p)
            else:
                ind = OxmlElement('w:ind'); ind.set(qn('w:left'), str(int(Cm(8.5).twips))); ind.set(qn('w:firstLine'), '0')
                ppr.append(ind)
                jc = OxmlElement('w:jc'); jc.set(qn('w:val'), 'center'); ppr.append(jc)
                if 'Lương' in full:
                    sp = OxmlElement('w:spacing'); sp.set(qn('w:before'), str(int(Cm(2.2).twips))); ppr.append(sp)
                if 'Hà Nội, ngày' in full:
                    sp = OxmlElement('w:spacing'); sp.set(qn('w:before'), str(int(Cm(1).twips))); ppr.append(sp)

# 7f. bảng: viền kiểu booktabs, chữ 11pt, giãn dòng đơn; ảnh căn giữa
def border(tag, sz):
    e = OxmlElement(f'w:{tag}'); e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), str(sz)); e.set(qn('w:color'), '000000')
    return e


for tbl in doc.tables:
    t = tbl._tbl
    tpr = t.tblPr
    for e in tpr.findall(qn('w:tblBorders')):
        tpr.remove(e)
    bd = OxmlElement('w:tblBorders'); bd.append(border('top', 12)); bd.append(border('bottom', 12)); tpr.append(bd)
    jc = tpr.find(qn('w:jc'))
    if jc is None:
        jc = OxmlElement('w:jc'); tpr.append(jc)
    jc.set(qn('w:val'), 'center')
    texts = [''.join(x.text or '' for x in tc.iter(qn('w:t'))) for tc in t.iter(qn('w:tc'))]
    grid = t.find(qn('w:tblGrid')); cols = grid.findall(qn('w:gridCol')) if grid is not None else []
    if cols and (max(map(len, texts)) > 45 or len(cols) >= 6):
        ncol = len(cols); ml = [5] * ncol
        for tr in t.findall(qn('w:tr')):
            tcs = tr.findall(qn('w:tc'))
            if len(tcs) != ncol: continue
            for j, tc in enumerate(tcs):
                tx = ''.join(x.text or '' for x in tc.iter(qn('w:t')))
                lw = max([len(w_) for w_ in tx.split()] or [0])
                ml[j] = max(ml[j], lw + 2, min(len(tx), 34) * 0.5)
        ws = ml
        if any('Ký hiệu / viết tắt' in x for x in texts[:2]):
            ws = [1, 3.5]
        tot = sum(ws); new = [int(TEXT_W.twips * w_ / tot) for w_ in ws]
        for c, w_ in zip(cols, new): c.set(qn('w:w'), str(w_))
        tw = tpr.find(qn('w:tblW')); tw.set(qn('w:type'), 'pct'); tw.set(qn('w:w'), '5000')
        for tr in t.findall(qn('w:tr')):
            for tc, w_ in zip(tr.findall(qn('w:tc')), new):
                tcw = tc.get_or_add_tcPr().find(qn('w:tcW'))
                if tcw is not None and tc.get_or_add_tcPr().find(qn('w:gridSpan')) is None:
                    tcw.set(qn('w:type'), 'dxa'); tcw.set(qn('w:w'), str(w_))
    rows = t.findall(qn('w:tr'))
    if rows:
        for tc in rows[0].findall(qn('w:tc')):
            tcpr = tc.get_or_add_tcPr()
            b = OxmlElement('w:tcBorders'); b.append(border('bottom', 6)); tcpr.append(b)
    for p in t.iter(qn('w:p')):
        ppr = p.find(qn('w:pPr'))
        if ppr is None:
            ppr = OxmlElement('w:pPr'); p.insert(0, ppr)
        sp = OxmlElement('w:spacing'); sp.set(qn('w:before'), '20'); sp.set(qn('w:after'), '20')
        sp.set(qn('w:line'), '240'); sp.set(qn('w:lineRule'), 'auto'); ppr.append(sp)
        ind = OxmlElement('w:ind'); ind.set(qn('w:firstLine'), '0'); ppr.append(ind)
        for r in p.iter(qn('w:r')):
            rpr = r.find(qn('w:rPr'))
            if rpr is None:
                rpr = OxmlElement('w:rPr'); r.insert(0, rpr)
            for tag in ('w:sz', 'w:szCs'):
                s_ = OxmlElement(tag); s_.set(qn('w:val'), '22'); rpr.append(s_)
for p in body.iter(qn('w:p')):
    if p.find('.//' + qn('w:drawing')) is not None:
        ppr = p.find(qn('w:pPr'))
        if ppr is None:
            ppr = OxmlElement('w:pPr'); p.insert(0, ppr)
        jc = OxmlElement('w:jc'); jc.set(qn('w:val'), 'center'); ppr.append(jc)
        ind = OxmlElement('w:ind'); ind.set(qn('w:firstLine'), '0'); ppr.append(ind)
        kn = OxmlElement('w:keepNext'); ppr.insert(0, kn)

# 7g. ảnh không vượt quá bề rộng vùng chữ
from docx.shared import Emu
for inl in body.iter('{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}inline'):
    ext = inl.find('{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}extent')
    cx, cy = int(ext.get('cx')), int(ext.get('cy'))
    if cx > TEXT_W:
        f = TEXT_W / cx
        ext.set('cx', str(int(cx * f))); ext.set('cy', str(int(cy * f)))
        for e in inl.iter('{http://schemas.openxmlformats.org/drawingml/2006/main}ext'):
            e.set('cx', str(int(cx * f))); e.set('cy', str(int(cy * f)))

# 7g2. danh mục hình/bảng dùng tên ngắn: chèn trường TC ẩn vào mỗi chú thích
def tc_run(text, ident):
    rs = []
    for kind, val in (('begin', None), ('instr', f' TC "{text}" \\f {ident} \\l 1 '), ('separate', None), ('end', None)):
        r = OxmlElement('w:r')
        if kind == 'instr':
            e = OxmlElement('w:instrText'); e.set(qn('xml:space'), 'preserve'); e.text = val
        else:
            e = OxmlElement('w:fldChar'); e.set(qn('w:fldCharType'), kind)
        r.append(e); rs.append(r)
    return rs

done_tc = set()
for p in list(body.iter(qn('w:p'))):
    ps_ = p.find(qn('w:pPr') + '/' + qn('w:pStyle'))
    if ps_ is None or ps_.get(qn('w:val')) not in ('ImageCaption', 'TableCaption', 'Caption'):
        continue
    full = ''.join(t.text or '' for t in p.iter(qn('w:t'))).strip()
    for key, short in SHORT.items():
        if full.startswith(key + ' ') and key not in done_tc:
            ident = 'h' if key.startswith('Hình') else 'b'
            txt = (key + ' ' + short).replace('"', "'")
            for r in tc_run(txt, ident):
                p.append(r)
            done_tc.add(key)
            break
missing = set(SHORT) - done_tc
print('TC:', len(done_tc), 'thiếu:', sorted(missing))

# 7h. yêu cầu Word cập nhật trường (mục lục) khi mở; ngôn ngữ tiếng Việt
st = doc.settings.element
uf = OxmlElement('w:updateFields'); uf.set(qn('w:val'), 'true'); st.append(uf)
doc.core_properties.title = 'Luận văn thạc sĩ'
doc.core_properties.author = 'Đinh Hải Lương'
doc.save(OUT)
print('đã ghi', os.path.abspath(OUT))
