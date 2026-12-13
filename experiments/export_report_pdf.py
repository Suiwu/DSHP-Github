#!/usr/bin/env python3
"""
export_report_pdf.py
Publication-grade XeLaTeX PDF exporter for DSHP_Comprehensive_Statistical_Report.md.

Features:
  - JASA / Annals of Statistics monograph aesthetic (STIXTwoText + STIXTwoMath + Noto Serif/Sans CJK SC)
  - Cover title banner, structured metadata card, framed Executive Abstract, clickable TOC & PDF bookmarks
  - All 15 figures embedded directly as infinite-resolution vector PDFs (./figures/fig*.pdf)
  - All 17 tables individually engineered with booktabs three-line styling, subtle header shading,
    proportional tabularx / adjustbox fitting (zero margin overflow)
  - Bespoke vector TikZ diagram faithfully rendering the §5.2 DSHP 2.0 2-Round Modular Architecture
  - Zero missing glyphs (full Unicode symbol & circled numeral handling)
"""

from __future__ import annotations
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


PKG_ROOT = Path(__file__).resolve().parents[1]
ROOT_DIR = PKG_ROOT / "docs"
MD_PATH = PKG_ROOT / "docs" / "DSHP_Comprehensive_Statistical_Report.md"
BUILD_DIR = PKG_ROOT / "experiments" / "pdf_build"
TEX_PATH = BUILD_DIR / "DSHP_Comprehensive_Statistical_Report.tex"
OUT_PDF = PKG_ROOT / "docs" / "DSHP_Comprehensive_Statistical_Report.pdf"


# ------------------------------------------------------------------------------
# LaTeX Preamble (Oxford Navy / Slate Academic Monograph Theme)
# ------------------------------------------------------------------------------
LATEX_PREAMBLE = r"""\documentclass[a4paper,10pt,oneside]{article}

% --- CJK & Font Setup (TeX Live 2026 XeLaTeX) ---
\usepackage[UTF8,scheme=plain,heading=false,fontset=none]{ctex}
\usepackage{amsmath,amssymb,mathtools}
\usepackage{unicode-math}

\setmainfont{STIXTwoText}[
  Extension=.otf,
  UprightFont=*-Regular,
  BoldFont=*-Bold,
  ItalicFont=*-Italic,
  BoldItalicFont=*-BoldItalic
]
\setsansfont{Noto Sans}[Scale=0.96]
\setmonofont{DejaVu Sans Mono}[Scale=0.80]

\setCJKmainfont{Noto Serif CJK SC}[
  BoldFont=Noto Serif CJK SC Bold,
  AutoFakeSlant=0.18
]
\setCJKsansfont{Noto Sans CJK SC}[
  BoldFont=Noto Sans CJK SC Bold
]
\setCJKmonofont{Noto Sans Mono CJK SC}[Scale=0.80]
\setmathfont{STIXTwoMath-Regular.otf}

% --- Page Geometry ---
\usepackage[
  a4paper,
  top=21mm,
  bottom=21mm,
  left=18.5mm,
  right=18.5mm,
  headheight=20pt,
  headsep=7mm,
  footskip=9.5mm
]{geometry}

\linespread{1.28}\selectfont
\setlength{\parskip}{4.0pt}
\setlength{\parindent}{0pt}
\setlength{\emergencystretch}{3em}
\tolerance=1400
\clubpenalty=10000
\widowpenalty=10000
\displaywidowpenalty=10000

% --- Colors (Restrained Oxford Navy & Slate Palette) ---
\usepackage[table,dvipsnames,svgnames]{xcolor}
\definecolor{Navy}{HTML}{1B365D}
\definecolor{NavyDark}{HTML}{0F2342}
\definecolor{Steel}{HTML}{2B5B84}
\definecolor{TealAcc}{HTML}{0F766E}
\definecolor{EmeraldAcc}{HTML}{047857}
\definecolor{AmberAcc}{HTML}{B45309}
\definecolor{Ink}{HTML}{1E293B}
\definecolor{Muted}{HTML}{64748B}
\definecolor{RuleGray}{HTML}{CBD5E1}
\definecolor{TableHead}{HTML}{E8EFF7}
\definecolor{TableAlt}{HTML}{F8FAFC}
\definecolor{TintBg}{HTML}{F1F5F9}
\definecolor{WarmBg}{HTML}{F8FAFC}
\definecolor{CodeBg}{HTML}{F1F5F9}
\definecolor{CodeFg}{HTML}{0F2942}

\AtBeginDocument{\color{Ink}}

% --- Graphics, Tables, Boxes & TikZ ---
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{array}
\usepackage{adjustbox}
\usepackage{makecell}
\usepackage{float}
\usepackage{placeins}
\usepackage{caption}
\usepackage{enumitem}
\usepackage{needspace}
\usepackage{lastpage}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage{titletoc}
\usepackage[most]{tcolorbox}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,fit,backgrounds,shapes.geometric,calc}

% --- Hyperlinks & PDF Bookmarks ---
\usepackage[
  colorlinks=true,
  linkcolor=Navy,
  citecolor=Steel,
  urlcolor=Steel,
  bookmarks=true,
  bookmarksnumbered=false,
  bookmarksopen=true,
  bookmarksopenlevel=2,
  pdfstartview=FitH,
  pdftitle={分布式稀疏异质性追踪（DSHP）：统计理论架构、压力测试综合评析与推荐算法设计},
  pdfauthor={DSHP Statistical Methodology Audit & Synthesis},
  pdfsubject={Distributed Sparse Heterogeneity Pursuit (DSHP)}
]{hyperref}

% --- Column Helpers ---
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}
\newcolumntype{R}[1]{>{\raggedleft\arraybackslash}p{#1}}
\newcolumntype{M}[1]{>{\raggedright\arraybackslash}m{#1}}
\newcolumntype{K}[1]{>{\centering\arraybackslash}m{#1}}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\newcolumntype{Z}{>{\centering\arraybackslash}X}

% --- Running Headers & Footers ---
\pagestyle{fancy}
\fancyhf{}
\renewcommand{\sectionmark}[1]{\markboth{#1}{#1}}
\fancyhead[L]{\sffamily\footnotesize\color{Muted}分布式稀疏异质性追踪（DSHP）综合统计报告}
\fancyhead[R]{\sffamily\footnotesize\color{Muted}\nouppercase{\leftmark}}
\fancyfoot[C]{\sffamily\footnotesize\color{Muted}第~\thepage~页~/~共~\pageref{LastPage}~页}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\headrule}{\hbox to\headwidth{\color{RuleGray}\leaders\hrule height \headrulewidth\hfill}}
\renewcommand{\footrulewidth}{0pt}

% --- Section & Subsection Styling ---
\titleformat{\section}
  {\needspace{4\baselineskip}\sffamily\Large\bfseries\color{Navy}}
  {}{0pt}{}
  [\vspace{2.5pt}{\color{Navy}\titlerule[1.1pt]}]
\titlespacing*{\section}{0pt}{14pt plus 3pt minus 2pt}{8pt plus 2pt}

\titleformat{\subsection}
  {\needspace{3\baselineskip}\sffamily\large\bfseries\color{Steel}}
  {\textcolor{Steel}{\rule[-0.18em]{2.6pt}{1.05em}}\hspace{0.55em}}{0pt}{}
\titlespacing*{\subsection}{0pt}{12pt plus 2pt minus 2pt}{5pt plus 1pt}

\titleformat{\subsubsection}
  {\needspace{2.5\baselineskip}\sffamily\normalsize\bfseries\color{NavyDark}}
  {}{0pt}{}
\titlespacing*{\subsubsection}{0pt}{9pt plus 2pt minus 1pt}{3pt plus 1pt}

\titleformat{\paragraph}[runin]
  {\sffamily\normalsize\bfseries\color{Navy}}
  {}{0pt}{}
\titlespacing*{\paragraph}{0pt}{6pt}{0.6em}

% --- Table of Contents Styling ---
\setcounter{tocdepth}{2}
\renewcommand{\contentsname}{目\quad 录}
\renewcommand{\figurename}{图}
\renewcommand{\tablename}{表}
\titlecontents{section}[0em]
  {\addvspace{5.5pt}\sffamily\bfseries\color{Navy}\small}
  {}{}{\titlerule*[0.65pc]{.}\contentspage}
\titlecontents{subsection}[1.5em]
  {\addvspace{2pt}\sffamily\color{Ink}\footnotesize}
  {}{}{\titlerule*[0.65pc]{.}\contentspage}

% --- Lists ---
\setlist[itemize]{leftmargin=1.6em, itemsep=2.2pt, topsep=3pt, parsep=1pt, label=\textcolor{Steel}{\tiny$\blacksquare$}}
\setlist[enumerate]{leftmargin=1.8em, itemsep=2.5pt, topsep=3pt, parsep=1pt}

% --- Captions ---
\captionsetup{
  font={small,sf},
  labelfont={bf,color=Navy},
  textfont={color=Ink},
  justification=raggedright,
  singlelinecheck=false,
  skip=5pt
}

% --- Custom Semantic Macros ---
\newcommand{\code}[1]{%
  \begingroup%
  \ttfamily\color{CodeFg}#1%
  \endgroup%
}
\newcommand{\pathref}[1]{%
  \begingroup%
  \ttfamily\color{Steel}#1%
  \endgroup%
}
\newcommand{\circled}[1]{%
  \tikz[baseline=(char.base)]{%
    \node[shape=circle,fill=Navy,text=white,inner sep=0.8pt,font=\sffamily\bfseries\fontsize{6.8}{7}\selectfont] (char) {#1};%
  }%
}

% --- Callout Boxes ---
\newtcolorbox{metabox}{
  enhanced,
  colback=WarmBg,
  colframe=RuleGray,
  borderline west={3pt}{0pt}{Navy},
  boxrule=0.45pt,
  arc=2.5pt,
  left=8.5pt, right=8.5pt, top=5pt, bottom=5pt,
  fontupper=\footnotesize\linespread{1.18}\selectfont
}

\newtcolorbox{abstractbox}{
  enhanced,
  breakable,
  colback=TintBg,
  colframe=Steel!35,
  borderline north={2pt}{0pt}{Navy},
  boxrule=0.5pt,
  arc=2pt,
  left=9.5pt, right=9.5pt, top=6pt, bottom=6pt,
  title={\sffamily\bfseries\color{Navy}摘要（Executive Abstract）},
  attach title to upper={\par\vspace{2pt}},
  fontupper=\footnotesize\linespread{1.20}\selectfont\setlength{\parskip}{2.8pt}
}

\newtcolorbox{tablecapbar}{
  enhanced,
  colback=white,
  colframe=white,
  boxrule=0pt,
  left=0pt, right=0pt, top=2pt, bottom=2pt,
  fontupper=\sffamily\small\bfseries\color{Navy}
}

\newcommand{\tabletitle}[1]{%
  \par\needspace{6\baselineskip}\vspace{5pt}%
  {\sffamily\small\bfseries\color{Navy}#1}\par\vspace{2.5pt}%
}

\newcommand{\figcomment}[1]{%
  \par\vspace{2pt}{\small\color{Ink}#1}\par\vspace{5pt}%
}

\begin{document}
"""


# ------------------------------------------------------------------------------
# Bespoke Vector TikZ Architecture Diagram for §5.2 DSHP 2.0
# ------------------------------------------------------------------------------
DSHP2_TIKZ_FIGURE = r"""
\begin{figure}[H]
\centering
\begingroup
\thickmuskip=3.5mu\medmuskip=2.5mu\thinmuskip=2mu
\begin{adjustbox}{max width=\textwidth}
\begin{tikzpicture}[
  font=\sffamily\scriptsize,
  node distance=4.5mm and 5mm,
  >=Stealth,
  arrow/.style={->, thick, color=Navy!85, rounded corners=3pt},
  comm/.style={->, very thick, color=Steel, rounded corners=3pt},
  commLabel/.style={fill=white, inner sep=2pt, font=\sffamily\bfseries\fontsize{6.6}{7.5}\selectfont, text=Steel},
  box/.style={
    rectangle, rounded corners=2.8pt, draw=Navy!55, fill=white,
    line width=0.6pt, align=center, inner sep=4.5pt, text=Ink
  },
  inputBox/.style={
    rectangle, rounded corners=3.5pt, draw=Navy, fill=Navy,
    line width=0.8pt, align=center, inner sep=5.5pt, text=white, font=\sffamily\bfseries\scriptsize
  },
  decision/.style={
    rectangle, rounded corners=8pt, draw=Navy, fill=TableHead,
    line width=0.8pt, align=center, inner sep=4.5pt, text=Navy, font=\sffamily\bfseries\scriptsize
  },
  modeA/.style={
    rectangle, rounded corners=2.8pt, draw=Steel, fill=white,
    line width=0.7pt, align=left, inner sep=4.5pt, text=Ink
  },
  modeB/.style={
    rectangle, rounded corners=2.8pt, draw=AmberAcc, fill=AmberAcc!5,
    line width=0.7pt, align=left, inner sep=4.5pt, text=Ink
  },
  schurBox/.style={
    rectangle, rounded corners=2.8pt, draw=Navy, fill=Navy!7,
    line width=0.85pt, align=center, inner sep=5pt, text=NavyDark
  },
  outBox/.style={
    rectangle, rounded corners=3.5pt, draw=EmeraldAcc, fill=EmeraldAcc!10,
    line width=0.85pt, align=center, inner sep=5.5pt, text=NavyDark, font=\sffamily\bfseries\scriptsize
  },
  roundBanner/.style={
    font=\sffamily\bfseries\fontsize{7.2}{8.5}\selectfont, anchor=north west, inner sep=3.5pt
  }
]

% --- Top Input (centered at x=0) ---
\node[inputBox, text width=15.4cm] (IN) at (0, 0) {
  输入：分布在 $K$ 个研究中心的本地数据 $\{(X_k, y_k)\}_{k=1}^K$（原始数据严格留存本地）及可选重叠供体标识 \texttt{donor\_ids\_list}
};

% --- Round 1 Upload (Stage 1) - strictly symmetric around x=0 ---
\node[box, text width=7.25cm] (S1) at (-3.975, -1.85) {
  \textbf{Stage 1：各中心免调参 $L_0$-GIC 拼接 + OLS 重估}\\
  \texttt{abess\_mode}: \texttt{warm}（默认）/ \texttt{best\_of\_two}（超宽审计）\\
  强共线模式（$\rho\!\in\![0.6,0.8]$）：局部尺度 $p$ + \texttt{c\_max=4}
};
\node[box, text width=7.25cm] (V1) at (3.975, -1.85) {
  \textbf{方向归一化与本地支持留存}\\
  $v_k = \hat\beta_k^{(0)} / \|\hat\beta_k^{(0)}\|_2$（近零置零），留存 $A_k = \operatorname{supp}(\hat\beta_k^{(0)})$\\
  上行仅传单位稀疏方向 $(v_k, n_k)$
};
\draw[arrow] (S1) -- (V1);

% --- Round 1 Broadcast (Stage 2) - symmetric around x=0 ---
\node[box, text width=7.25cm] (S2A) at (-3.975, -4.10) {
  \textbf{Stage 2a：样本量加权共识正交分解}\\
  $A_w = c\,\tilde w^\top + A_\perp,\quad c = \sum_{k=1}^K w_k v_k$\\
  显式保护共识项 $c$ 永不被同号异质块劫持
};
\node[box, text width=7.25cm] (S2B) at (3.975, -4.10) {
  \textbf{Stage 2b：无谱间隙共识增强候选超集 $T$}\\
  $q_j > 1/p \;\land\; \text{active}_j \ge 2$（\texttt{r\_max=1} 或 \texttt{2}）\\
  允许空集；放弃脆弱的 Entry-gap 一步截断
};
\draw[arrow] (S2A) -- (S2B);

% --- Round 2 Upload (Stage 3a) - 3 columns symmetric around x=0 ---
\node[box, text width=4.65cm] (S3A1) at (-5.28, -6.35) {
  \textbf{Stage 3a-1：双重选择控制集}\\
  $D_k = (A_k \setminus T) \cup S_{k,X}$\\
  自由度截断优先保护 $S_{k,Y}$
};
\node[box, text width=4.65cm] (S3A2) at (0, -6.35) {
  \textbf{Stage 3a-2：列主元薄 QR 残差化}\\
  $\widetilde X_k = M_{D_k} X_{k,T},\; \widetilde y_k = M_{D_k} y_k$\\
  自动免疫秩亏设计（误差 $4\!\times\!10^{-16}$）
};
\node[box, text width=5.05cm] (S3A3) at (5.38, -6.35) {
  \textbf{Stage 3a-3：同轮摘要与哈希得分}\\
  上传 $(\widetilde\Sigma_k, \widetilde g_k, \widetilde\Omega_k^{\text{HC1}}, \widetilde\theta_k, \widehat{\mathrm{Var}}_k)$\\
  及加盐 SHA-256 供体得分 $\{\widetilde\psi_{k,d}\}$
};
\draw[arrow] (S3A1) -- (S3A2);
\draw[arrow] (S3A2) -- (S3A3);

% --- Round 2 Broadcast (Stage 3b) ---
\node[decision, text width=8.2cm] (ROUTE) at (0, -8.55) {
  Stage 3b 服务端零额外通信引擎：依据统计目标与队列结构自动路由
};

\node[modeA, text width=4.85cm] (GA1) at (-5.25, -10.25) {
  \textbf{\color{Navy}路径 A1：独立中心 / 强共线结构发现}\\
  三态变分 BIC 门控（禁用 GIC）：\\
  $Z_j^2 > \log N \;\land\; Q_j \le c_Q(K-1)\log N$\\
  常规 $c_Q=1.0$；强相关 $c_Q=0.5$（Exp C4）
};
\node[modeA, text width=4.85cm] (GA2) at (0, -10.25) {
  \textbf{\color{TealAcc}路径 A2：重叠供体队列结构发现}\\
  零通信 Hotelling-$F$ 聚类门控（Exp C3）：\\
  由影响向量 $\phi_{k,d}$ 构造 $(Q_{\mathrm{clu}}, Z_{\mathrm{clu}})$\\
  抑制纯零假阳性 8$\times$，自动拒 \texttt{TSPOAP1}
};
\node[modeB, text width=4.85cm] (GB) at (5.25, -10.25) {
  \textbf{\color{AmberAcc}路径 B：近似齐性风险最优估计}\\
  零通信不等样本 DerSimonian--Laird\\
  经验贝叶斯软池化（\texttt{DSHP-DL-EB-Soft}）\\
  全 $\tau$ 区间一致支配 \texttt{Local\_FWL}（Exp C5）
};

\node[schurBox, text width=10.1cm] (SCHUR) at (-2.625, -12.15) {
  \textbf{Proposition 1 有限样本精确 FWL Schur 补零重传重构（$L_k$ 变换）}\\
  无损重投影被拒异质集 $\widehat U$，闭式求解 $\widehat\beta_{g,S} = \widehat\Sigma_{\mathrm{agg}}^{-1}\widehat g_{\mathrm{agg}}$、HC1 / 供体聚类三明治协方差与零通信高斯乘子 95\% SCB
};

\draw[arrow] (ROUTE.south) -- ++(0,-2.6mm) -| (GA1.north);
\draw[arrow] (ROUTE.south) -- (GA2.north);
\draw[arrow, color=AmberAcc] (ROUTE.south) -- ++(0,-2.6mm) -| (GB.north);
\draw[arrow] (GA1.south) -- (GA1.south |- SCHUR.north);
\draw[arrow] (GA2.south) -- (GA2.south |- SCHUR.north);

% --- Stage 4 Local Finalization ---
\node[box, text width=15.4cm, fill=EmeraldAcc!4, draw=EmeraldAcc!70] (RES) at (0, -14.70) {
  \textbf{Stage 4 互斥残差构造：} $r_k = y_k - X_{k, \widehat S_g}\widehat\beta_{g, \widehat S_g}$，在补集 $\widehat S_g^c$ 拟合 $\widehat\delta_k$，严格强制 $\widehat\delta_{k, \widehat S_g} \equiv \mathbf{0}$
};

\node[box, text width=7.25cm, draw=EmeraldAcc!75] (S4SP) at (-3.975, -16.15) {
  \textbf{\color{EmeraldAcc}强稀疏无偏恢复模式（仿真 / 简洁标志物）}\\
  补集 $\widehat S_g^c$ 上免调参 $L_0$-GIC 精炼\\
  零收缩偏置，全中心误差紧贴 Oracle
};
\node[box, text width=7.25cm, draw=EmeraldAcc!75] (S4PG) at (3.975, -16.15) {
  \textbf{\color{EmeraldAcc}高维多基因预测模式（GTEx 等真实组学）}\\
  MOFA 去混杂 $\to$ \texttt{ElasticNetCV}（MSE 0.3608）\\
  原始未去混杂 / 极端尾 $\to$ \texttt{HuberCV\_L2} / \texttt{RidgeCV}
};

\node[outBox, text width=15.4cm] (OUT) at (0, -17.65) {
  最终输出：$\widehat\beta_k = \widehat\beta_g + \widehat\delta_k$、经审计共享集 $\widehat S_g$、有效边际 CI / 同时 SCB 及双路径 + Nadeau--Bengio 合规诊断
};

\draw[arrow] (RES.south) -- ++(0,-2.2mm) -| (S4SP.north);
\draw[arrow] (RES.south) -- ++(0,-2.2mm) -| (S4PG.north);
\draw[arrow] (S4SP.south) -- ++(0,-2.2mm) -| ($(OUT.north)+(-3.5cm,0)$);
\draw[arrow] (S4PG.south) -- ++(0,-2.2mm) -| ($(OUT.north)+(3.5cm,0)$);

% --- Background Round Containers with generous top banner headroom ---
\begin{scope}[on background layer]
  \coordinate (BG1top) at ($(S1.north)+(0,13pt)$);
  \coordinate (BG2top) at ($(S2A.north)+(0,13pt)$);
  \coordinate (BG3top) at ($(S3A1.north)+(0,13pt)$);
  \coordinate (BG4top) at ($(ROUTE.north)+(0,13pt)$);
  \coordinate (BG5top) at ($(RES.north)+(0,13pt)$);

  \node[fit=(S1)(V1)(BG1top), draw=Steel!60, fill=Steel!5, rounded corners=4pt, inner sep=4.5pt] (BG1) {};
  \node[roundBanner, text=Steel] at (BG1.north west) {Round 1 上行（客户端并行 · 通信 $O(p)$ 稀疏向量）};

  \node[fit=(S2A)(S2B)(BG2top), draw=Navy!55, fill=Navy!4, rounded corners=4pt, inner sep=4.5pt] (BG2) {};
  \node[roundBanner, text=Navy] at (BG2.north west) {Round 1 下行广播（服务端 · 通信 $O(\tilde m)$ 索引）};

  \node[fit=(S3A1)(S3A2)(S3A3)(BG3top), draw=TealAcc!65, fill=TealAcc!5, rounded corners=4pt, inner sep=4.5pt] (BG3) {};
  \node[roundBanner, text=TealAcc] at (BG3.north west) {Round 2 上行（客户端并行 · 通信 $O(\tilde m^2)$ 局部摘要）};

  \node[fit=(ROUTE)(GA1)(GA2)(GB)(SCHUR)(BG4top), draw=Navy!70, fill=TintBg, rounded corners=4pt, inner sep=5pt] (BG4) {};
  \node[roundBanner, text=NavyDark] at (BG4.north west) {Round 2 下行广播（服务端零额外通信推断与池化引擎）};

  \node[fit=(RES)(S4SP)(S4PG)(BG5top), draw=EmeraldAcc!65, fill=EmeraldAcc!4, rounded corners=4pt, inner sep=4.5pt] (BG5) {};
  \node[roundBanner, text=EmeraldAcc] at (BG5.north west) {本地终结阶段（客户端并行 · 零额外通信 · 严格互斥分解）};
\end{scope}

% --- Inter-Round Communication Arrows (cleanly vertical!) ---
\draw[comm] (IN.south) -- (IN.south |- BG1.north);
\draw[comm] (BG1.south) -- node[commLabel] {上传 $(v_k, n_k)$} (BG1.south |- BG2.north);
\draw[comm] (BG2.south) -- node[commLabel] {广播候选超集 $T$} (BG2.south |- BG3.north);
\draw[comm] (BG3.south) -- node[commLabel] {上传 FWL 摘要与供体得分} (BG3.south |- BG4.north);
\draw[comm] (SCHUR.south |- BG4.south) -- node[commLabel] {广播 $(\widehat S_g, \widehat\beta_{g, \widehat S_g})$} (SCHUR.south |- BG5.north);
\draw[comm, color=AmberAcc] (GB.south) -- node[commLabel, text=AmberAcc, pos=0.68] {广播各中心软池化估计} (GB.south |- BG5.north);

\end{tikzpicture}
\end{adjustbox}
\endgroup
\caption*{{\sffamily\bfseries\color{Navy}图 5.1：} DSHP 2.0 统一模块化两轮分布式算法架构（严格恒定 2 轮客户端-服务端通信预算，服务端零重传支持结构发现、重叠供体门控与经验贝叶斯软池化三路切换）。}
\label{fig:dshp2_arch}
\end{figure}
\FloatBarrier
"""


# ------------------------------------------------------------------------------
# Text & Inline Markdown -> LaTeX Conversion
# ------------------------------------------------------------------------------
def escape_latex_plain(text: str) -> str:
    """Escape plain prose text for LaTeX, preserving Unicode->LaTeX math/symbols."""
    # Order matters: backslash first
    repls = [
        ("\\", r"\textbackslash{}"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("#", r"\#"),
        ("$", r"\$"),
        ("%", r"\%"),
        ("&", r"\&"),
        ("_", r"\_"),
        ("^", r"\textasciicircum{}"),
        ("~", r"\textasciitilde{}"),
        # Special Unicode symbols not in STIXTwoText or better rendered via LaTeX
        ("①", r"\circled{1}"),
        ("②", r"\circled{2}"),
        ("③", r"\circled{3}"),
        ("④", r"\circled{4}"),
        ("→", r"\ensuremath{\to}"),
        ("≤", r"\ensuremath{\le}"),
        ("≥", r"\ensuremath{\ge}"),
        ("∈", r"\ensuremath{\in}"),
        ("≈", r"\ensuremath{\approx}"),
        ("×", r"\ensuremath{\times}"),
        ("ŷ", r"\ensuremath{\hat{y}}"),
        ("§", r"\S\,"),
        ("·", r"\textperiodcentered{}"),
    ]
    out = text
    for old, new in repls:
        out = out.replace(old, new)
    return out


def escape_latex_code(text: str) -> str:
    """Escape inline code text for \code{...} with graceful break points."""
    # Unescape markdown escaped pipes inside code spans (e.g. \|R-Py\|)
    text = text.replace(r"\|", "|")
    out_chars: List[str] = []
    for ch in text:
        if ch == "\\":
            out_chars.append(r"\textbackslash{}")
        elif ch == "{":
            out_chars.append(r"\{")
        elif ch == "}":
            out_chars.append(r"\}")
        elif ch == "#":
            out_chars.append(r"\#")
        elif ch == "$":
            out_chars.append(r"\$")
        elif ch == "%":
            out_chars.append(r"\%")
        elif ch == "&":
            out_chars.append(r"\&")
        elif ch == "_":
            out_chars.append(r"\_\allowbreak{}")
        elif ch == "/":
            out_chars.append(r"/\allowbreak{}")
        elif ch == "^":
            out_chars.append(r"\textasciicircum{}")
        elif ch == "~":
            out_chars.append(r"\textasciitilde{}")
        elif ch == "→":
            out_chars.append(r"\ensuremath{\to}")
        elif ch == "≤":
            out_chars.append(r"\ensuremath{\le}")
        elif ch == "≥":
            out_chars.append(r"\ensuremath{\ge}")
        elif ch == "∈":
            out_chars.append(r"\ensuremath{\in}")
        elif ch == "≈":
            out_chars.append(r"\ensuremath{\approx}")
        elif ch == "×":
            out_chars.append(r"\ensuremath{\times}")
        elif ch == "ŷ":
            out_chars.append(r"\ensuremath{\hat{y}}")
        else:
            out_chars.append(ch)
    return "".join(out_chars)


def convert_inline_markdown(s: str, in_table: bool = False) -> str:
    """
    Robust tokenizer for inline Markdown:
      - Preserves $...$ inline math verbatim (fixing table-escaped \|T\| -> |T|)
      - Handles `code`, [label](url), **bold**, *italic*, and <br> (in tables)
    """
    if in_table:
        s = s.replace(r"$\|T\|$", r"$|T|$").replace(r"$\lvert T \rvert$", r"$|T|$")

    # Tokenize protected regions first: math $...$, code `...`, markdown links [...](...)
    tokens: List[Tuple[str, str]] = []
    i = 0
    n = len(s)
    buf: List[str] = []

    def flush_buf():
        if buf:
            tokens.append(("TEXT", "".join(buf)))
            buf.clear()

    while i < n:
        ch = s[i]
        # 1) Inline code `...`
        if ch == "`":
            j = s.find("`", i + 1)
            if j != -1:
                flush_buf()
                tokens.append(("CODE", s[i + 1 : j]))
                i = j + 1
                continue
        # 2) Inline math $...$ (ignore escaped \$)
        if ch == "$" and (i == 0 or s[i - 1] != "\\"):
            j = i + 1
            while j < n:
                if s[j] == "$" and s[j - 1] != "\\":
                    break
                j += 1
            if j < n and s[j] == "$":
                flush_buf()
                tokens.append(("MATH", s[i : j + 1]))
                i = j + 1
                continue
        # 3) Markdown link [label](url) (not image ![...])
        if ch == "[" and (i == 0 or s[i - 1] != "!"):
            m = re.match(r"\[([^\]]+)\]\(([^)]+)\)", s[i:])
            if m:
                flush_buf()
                tokens.append(("LINK", m.group(1) + "\x00" + m.group(2)))
                i += len(m.group(0))
                continue
        # 4) <br> line break inside table cells
        if in_table and s[i : i + 4].lower() == "<br>":
            flush_buf()
            tokens.append(("BR", ""))
            i += 4
            continue
        buf.append(ch)
        i += 1
    flush_buf()

    # Replace protected tokens with unique sentinel placeholders, format bold/italic on plain text
    placeholders: Dict[str, str] = {}
    rebuilt: List[str] = []
    p_idx = 0

    for kind, val in tokens:
        if kind == "TEXT":
            rebuilt.append(val)
        else:
            key = f"\x01TOK{p_idx}\x02"
            p_idx += 1
            if kind == "MATH":
                placeholders[key] = val.replace(r"\boldsymbol\beta", r"\symbf{\beta}")
            elif kind == "CODE":
                placeholders[key] = r"\code{" + escape_latex_code(val) + "}"
            elif kind == "BR":
                placeholders[key] = r"\newline "
            elif kind == "LINK":
                lbl, url = val.split("\x00", 1)
                if url.startswith(("http://", "https://")):
                    placeholders[key] = r"\href{" + url + r"}{\texttt{" + escape_latex_code(lbl) + "}}"
                else:
                    # Clean standalone reference for local workspace paths
                    placeholders[key] = r"\pathref{" + escape_latex_code(lbl) + "}"
            rebuilt.append(key)

    merged = "".join(rebuilt)

    # Now parse **bold** and *italic* on merged string while keeping placeholders intact
    def format_emphasis(segment: str) -> str:
        # Handle **...** first
        out: List[str] = []
        pos = 0
        for m in re.finditer(r"\*\*(.+?)\*\*", segment):
            out.append(format_italic(segment[pos : m.start()]))
            out.append(r"\textbf{" + format_italic(m.group(1)) + "}")
            pos = m.end()
        out.append(format_italic(segment[pos:]))
        return "".join(out)

    def format_italic(segment: str) -> str:
        out: List[str] = []
        pos = 0
        # Match *...* only when not adjacent to spaces ambiguously
        for m in re.finditer(r"\*([^*\n]+?)\*", segment):
            out.append(escape_segment_with_placeholders(segment[pos : m.start()]))
            out.append(r"\textit{" + escape_segment_with_placeholders(m.group(1)) + "}")
            pos = m.end()
        out.append(escape_segment_with_placeholders(segment[pos:]))
        return "".join(out)

    def escape_segment_with_placeholders(seg: str) -> str:
        parts = re.split(r"(\x01TOK\d+\x02)", seg)
        res: List[str] = []
        for part in parts:
            if part.startswith("\x01TOK") and part.endswith("\x02"):
                res.append(placeholders[part])
            else:
                res.append(escape_latex_plain(part))
        return "".join(res)

    return format_emphasis(merged)


# ------------------------------------------------------------------------------
# Table Specifications (Individually Tuned for All 17 Tables -> Zero Overflow)
# ------------------------------------------------------------------------------
# Each entry: (mode, font_cmd, tabcolsep, colspec, default_title, valign_middle)
TABLE_PROFILES: Dict[int, Tuple[str, str, str, str, Optional[str], bool]] = {
    # Table 1: §1.2 两种公共性对比 (4 cols)
    1: ("tabularx", r"\footnotesize", "4pt", r"M{3.5cm} K{2.3cm} K{2.7cm} Y", "表 1.1：严格齐性公共支持集（New DSHP）与松弛共享支持集（Old DSHP）定义对照", True),
    # Table 2: §2.2 三模型二次损失 (6 cols)
    2: ("tabularx", r"\footnotesize", "3.5pt", r"M{2.8cm} M{2.4cm} K{1.1cm} M{3.6cm} K{1.5cm} Y", "表 2.1：候选坐标 $j \\in T$ 的三模型加权二次损失变分准则推导", True),
    # Table 3: §2.3 新旧 DSHP 全维度对照 (4 cols)
    3: ("tabularx", r"\footnotesize", "4pt", r"L{2.35cm} Y Y Y", "表 2.2：旧版原源码（`alg.py`）、内置旧对照与新版重构 DSHP 全维度架构对照", False),
    # Table 4: 表 3.1 Prop 1 机器零 (4 cols)
    4: ("tabularx", r"\footnotesize", "3.8pt", r"M{3.7cm} K{3.6cm} K{3.4cm} Y", None, True),
    # Table 5: 表 3.2 ST1 11 cols
    5: ("adjustbox", r"\scriptsize", "3.2pt", r"M{2.55cm} M{2.95cm} c c c c c c c c c", None, True),
    # Table 6: 表 3.3 gates.py 7 cols
    6: ("tabularx", r"\footnotesize", "3.2pt", r"M{3.2cm} c c c c c Y", None, True),
    # Table 7: 表 3.4 ST2A/2B 5 cols
    7: ("tabularx", r"\footnotesize", "3.8pt", r"M{2.4cm} M{3.3cm} K{2.4cm} K{1.7cm} Y", None, True),
    # Table 8: 表 3.5 ST3 & Exp C5 8 cols
    8: ("tabularx", r"\scriptsize", "2.8pt", r"M{2.85cm} K{2.15cm} K{2.15cm} K{2.35cm} K{1.45cm} K{1.65cm} K{1.35cm} Y", None, True),
    # Table 9: 表 3.6 Exp S1 11 cols
    9: ("adjustbox", r"\scriptsize", "3.4pt", r"l c c c c c c c c c c", None, True),
    # Table 10: 表 3.7 Exp S3C 10 cols
    10: ("adjustbox", r"\scriptsize", "3.2pt", r"l c c c c c c c c c", None, True),
    # Table 11: 表 3.8 Exp C4 8 cols
    11: ("tabularx", r"\scriptsize", "2.8pt", r"c M{3.25cm} K{1.65cm} K{1.95cm} K{1.45cm} K{1.45cm} K{2.55cm} Y", None, True),
    # Table 12: 表 3.9 Exp C3 8 cols
    12: ("tabularx", r"\scriptsize", "2.6pt", r"M{2.65cm} K{1.2cm} K{1.85cm} K{1.95cm} K{2.25cm} K{1.75cm} K{2.05cm} Y", None, True),
    # Table 13: 表 3.10 GTEx MOFA 6 cols
    13: ("tabularx", r"\footnotesize", "3.2pt", r"M{3.7cm} K{2.15cm} K{1.15cm} K{1.25cm} Y Y", None, True),
    # Table 14: 表 3.11 Exp C1 原始 GTEx 9 cols
    14: ("tabularx", r"\scriptsize", "2.8pt", r"M{3.15cm} c c c c c c c Y", None, True),
    # Table 15: 表 3.12 Exp C2 ABESS 5 cols
    15: ("tabularx", r"\footnotesize", "3.5pt", r"M{3.55cm} K{2.5cm} K{2.5cm} K{2.5cm} Y", None, True),
    # Table 16: §4.1 三层严格方法学结论 (3 cols)
    16: ("tabularx", r"\footnotesize", "4.5pt", r"L{2.8cm} L{3.1cm} Y", "表 4.1：DSHP 方法学三层严格结论体系（无条件代数定理、条件渐近规律与经验失效边界）", False),
    # Table 17: 表 5.1 DSHP 2.0 决策矩阵 (5 cols)
    17: ("tabularx", r"\scriptsize", "3.2pt", r"L{2.65cm} L{2.85cm} L{3.25cm} L{2.65cm} Y", None, False),
}


def split_md_row(line: str) -> List[str]:
    """Split a Markdown table row on unescaped pipes only."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]
    parts = re.split(r"(?<!\\)\|", s)
    return [p.strip() for p in parts]


def render_table(table_idx: int, header: List[str], rows: List[List[str]], title_text: Optional[str]) -> str:
    mode, font_cmd, tabcolsep, colspec, default_title, valign_middle = TABLE_PROFILES[table_idx]
    ncols = len(header)
    final_title = title_text or default_title

    out: List[str] = []
    # Keep title and table cleanly grouped without breaking across page awkwardly
    out.append(r"\begin{center}")
    if final_title:
        out.append(r"\needspace{8\baselineskip}")
        out.append(r"{\sffamily\small\bfseries\color{Navy}" + convert_inline_markdown(final_title) + r"}\par\vspace{3pt}")
    else:
        out.append(r"\needspace{7\baselineskip}")

    out.append(r"\begingroup")
    out.append(font_cmd)
    out.append(r"\renewcommand{\arraystretch}{1.26}")
    out.append(rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}")
    if valign_middle and mode == "tabularx":
        out.append(r"\renewcommand{\tabularxcolumn}[1]{m{#1}}")

    if mode == "adjustbox":
        out.append(r"\begin{adjustbox}{max width=\textwidth}")
        out.append(rf"\begin{{tabular}}{{{colspec}}}")
    else:
        out.append(rf"\begin{{tabularx}}{{\textwidth}}{{{colspec}}}")

    out.append(r"\toprule[1.1pt]")
    # Header row
    h_cells = [r"\textbf{\sffamily\color{Navy}" + convert_inline_markdown(c, in_table=True) + "}" for c in header]
    out.append(r"\rowcolor{TableHead} " + " & ".join(h_cells) + r" \\")
    out.append(r"\midrule[0.6pt]")

    # Body rows with subtle alternating shading & sub-banner detection (Table 14)
    for r_i, row in enumerate(rows):
        # Pad or trim if needed
        if len(row) < ncols:
            row = row + [""] * (ncols - len(row))
        elif len(row) > ncols:
            row = row[:ncols]

        # Check if sub-group banner row (only col 0 non-empty, as in Table 14 top10_f3 / screened_f3)
        non_empty = [c for c in row[1:] if c.strip() != ""]
        if len(non_empty) == 0 and row[0].strip() != "":
            if r_i > 0:
                out.append(r"\midrule[0.4pt]")
            banner_cell = convert_inline_markdown(row[0], in_table=True)
            out.append(rf"\rowcolor{{Navy!7}} \multicolumn{{{ncols}}}{{l}}{{\sffamily\bfseries\color{{Navy}}{banner_cell}}} \\")
            out.append(r"\midrule[0.35pt]")
            continue

        row_bg = r"\rowcolor{TableAlt} " if (r_i % 2 == 1) else ""
        # Add subtle divider in Table 5 between p=300, p=1000, and paired 5-method groups
        if table_idx == 5 and r_i in (3, 6):
            out.append(r"\midrule[0.4pt]")
        if table_idx == 11 and r_i in (2, 3, 4):
            out.append(r"\midrule[0.3pt]")
        if table_idx == 7 and r_i == 2:
            out.append(r"\midrule[0.35pt]")

        cells = [convert_inline_markdown(c, in_table=True) for c in row]
        out.append(row_bg + " & ".join(cells) + r" \\")

    out.append(r"\bottomrule[1.1pt]")
    if mode == "adjustbox":
        out.append(r"\end{tabular}")
        out.append(r"\end{adjustbox}")
    else:
        out.append(r"\end{tabularx}")

    out.append(r"\endgroup")
    out.append(r"\end{center}")
    out.append(r"\vspace{2pt}")
    return "\n".join(out)


# ------------------------------------------------------------------------------
# Main Document Parser (Markdown -> Publication-Grade LaTeX)
# ------------------------------------------------------------------------------
def plain_bookmark_text(s: str) -> str:
    """Create a clean, LaTeX-safe plain Unicode string for PDF bookmarks."""
    t = s.replace("`", "")
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = t.replace(r"\sqrt{\mathrm{VIF}}", "sqrt(VIF)")
    t = t.replace(r"\gg", ">>")
    t = t.replace(r"\text{clu}", "clu")
    t = t.replace(r"\mathrm{clu}", "clu")
    t = t.replace("$", "")
    t = t.replace("_", "")
    t = t.replace("{", "").replace("}", "")
    t = t.replace("\\", "")
    t = t.replace("&", " and ")
    return t


def build_latex_document(md_text: str) -> str:
    lines = md_text.splitlines()
    n = len(lines)
    i = 0

    body_parts: List[str] = []

    # --- 1) Parse Title (# ...) and top metadata blockquote (> ...) ---
    title_line = ""
    meta_lines: List[str] = []
    if i < n and lines[i].startswith("# "):
        title_line = lines[i][2:].strip()
        i += 1
    while i < n and (lines[i].strip() == "" or lines[i].startswith(">")):
        if lines[i].startswith(">"):
            meta_lines.append(lines[i][1:].strip())
        i += 1
    if i < n and lines[i].strip() == "---":
        i += 1

    # Cover Header Banner (Page 1) with prominent clickable GitHub Repository URL
    body_parts.append(r"""
\thispagestyle{empty}
\begin{tcolorbox}[
  enhanced,
  colback=Navy,
  colframe=Navy,
  boxrule=0pt,
  arc=3pt,
  left=13pt, right=13pt, top=10pt, bottom=10pt
]
  {\sffamily\fontsize{8.0}{9.5}\selectfont\color{white!75}\textbf{STATISTICAL METHODOLOGY MONOGRAPH \quad|\quad JASA T\&M / ANNALS STANDARD AUDIT}}\\[4pt]
  {\sffamily\fontsize{16.0}{20.5}\selectfont\bfseries\color{white}""" + convert_inline_markdown(title_line) + r"""}\\[4pt]
  {\sffamily\fontsize{8.8}{11.5}\selectfont\color{white!85}Distributed Sparse Heterogeneity Pursuit (DSHP): Statistical Theory, Adversarial Stress Tests, Multi-Agent Consensus Verification, and Unified 2-Round Modular Architecture}\\[5pt]
  {\sffamily\fontsize{8.6}{10.5}\selectfont\color{white}\textbf{GitHub Open-Source Repository:}\;\href{https://github.com/Suiwu/DSHP-Github}{\textcolor{white}{\underline{\texttt{https://github.com/Suiwu/DSHP-Github}}}}}
\end{tcolorbox}
\vspace{2.5pt}
""")

    # Metadata box
    meta_tex_lines: List[str] = []
    for ml in meta_lines:
        if ml == "":
            meta_tex_lines.append(r"\vspace{3pt}")
        else:
            meta_tex_lines.append(convert_inline_markdown(ml) + r"\\")
    if meta_tex_lines and meta_tex_lines[-1].endswith(r"\\"):
        meta_tex_lines[-1] = meta_tex_lines[-1][:-2]

    body_parts.append(r"\begin{metabox}")
    body_parts.extend(meta_tex_lines)
    body_parts.append(r"\end{metabox}")
    body_parts.append(r"\vspace{4pt}")

    # --- 2) Parse Executive Abstract (## 摘要...) into framed abstractbox ---
    while i < n and lines[i].strip() == "":
        i += 1
    if i < n and lines[i].startswith("## 摘要"):
        i += 1
        abs_lines: List[str] = []
        while i < n and not lines[i].startswith("## "):
            if lines[i].strip() == "---":
                i += 1
                break
            abs_lines.append(lines[i])
            i += 1
        body_parts.append(r"\begin{abstractbox}")
        body_parts.append(r"\setlist[enumerate]{leftmargin=1.6em, itemsep=1.5pt, topsep=2pt, parsep=0.5pt}")
        body_parts.append(r"\setlist[itemize]{leftmargin=1.4em, itemsep=1.0pt, topsep=1.5pt, parsep=0.5pt, label=\textcolor{Steel}{\tiny$\blacksquare$}}")
        body_parts.append(convert_body_block(abs_lines, table_counter_ref=[0], fig_counter_ref=[0]))
        body_parts.append(r"\end{abstractbox}")
        body_parts.append(r"\clearpage")
        body_parts.append(r"\tableofcontents")
        body_parts.append(r"\vspace{8pt}{\color{RuleGray}\hrule height 0.5pt}")
        body_parts.append(r"\clearpage")

    # --- 3) Parse Remaining Chapters ---
    table_counter = [0]
    fig_counter = [0]
    body_parts.append(convert_body_block(lines[i:], table_counter_ref=table_counter, fig_counter_ref=fig_counter))

    return LATEX_PREAMBLE + "\n".join(body_parts) + "\n\\end{document}\n"


def convert_body_block(lines: List[str], table_counter_ref: List[int], fig_counter_ref: List[int]) -> str:
    out: List[str] = []
    n = len(lines)
    i = 0

    def is_list_item(line: str) -> Tuple[Optional[str], int, str]:
        m_ul = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        if m_ul:
            return ("itemize", len(m_ul.group(1)), m_ul.group(2))
        m_ol = re.match(r"^(\s*)\d+\.\s+(.*)$", line)
        if m_ol:
            return ("enumerate", len(m_ol.group(1)), m_ol.group(2))
        return (None, 0, "")

    pending_table_title: Optional[str] = None
    first_chapter_seen = False

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Skip blank lines and horizontal rules
        if stripped == "":
            i += 1
            continue
        if stripped == "---":
            i += 1
            continue

        # 1) Display math $$ ... $$
        if stripped == "$$":
            j = i + 1
            math_lines = []
            while j < n and lines[j].strip() != "$$":
                math_lines.append(lines[j])
                j += 1
            out.append(r"\[")
            out.append("\n".join(math_lines))
            out.append(r"\]")
            i = j + 1
            continue

        # 2) Fenced code block (```mermaid ... ``` -> TikZ diagram!)
        if stripped.startswith("```"):
            lang = stripped[3:].strip().lower()
            j = i + 1
            code_lines = []
            while j < n and not lines[j].strip().startswith("```"):
                code_lines.append(lines[j])
                j += 1
            if lang == "mermaid":
                out.append(DSHP2_TIKZ_FIGURE)
            else:
                out.append(r"\begin{verbatim}")
                out.append("\n".join(code_lines))
                out.append(r"\end{verbatim}")
            i = j + 1
            continue

        # 3) Headings (use \texorpdfstring so PDF bookmarks are clean Unicode!)
        if stripped.startswith("## "):
            heading = stripped[3:].strip()
            if first_chapter_seen:
                out.append(r"\FloatBarrier\clearpage")
            first_chapter_seen = True
            tex_h = convert_inline_markdown(heading)
            pdf_h = plain_bookmark_text(heading)
            out.append(rf"\section{{\texorpdfstring{{{tex_h}}}{{{pdf_h}}}}}")
            i += 1
            continue
        if stripped.startswith("### "):
            heading = stripped[4:].strip()
            tex_h = convert_inline_markdown(heading)
            pdf_h = plain_bookmark_text(heading)
            out.append(r"\FloatBarrier")
            # Keep 5.2 DSHP 2.0 Architecture diagram right under its heading on a clean page!
            if heading.startswith("5.2 "):
                out.append(r"\clearpage")
            out.append(rf"\subsection{{\texorpdfstring{{{tex_h}}}{{{pdf_h}}}}}")
            i += 1
            continue
        if stripped.startswith("#### "):
            heading = stripped[5:].strip()
            tex_h = convert_inline_markdown(heading)
            pdf_h = plain_bookmark_text(heading)
            out.append(rf"\subsubsection{{\texorpdfstring{{{tex_h}}}{{{pdf_h}}}}}")
            i += 1
            continue

        # 4) Standalone table caption line (**表 X.Y：...**) preceding a Markdown table
        if re.match(r"^\*\*表 \d+\.\d+：.*\*\*$", stripped):
            # Look ahead to confirm next non-blank line is a table
            k = i + 1
            while k < n and lines[k].strip() == "":
                k += 1
            if k < n and lines[k].strip().startswith("|"):
                pending_table_title = stripped[2:-2]
                i = k
                continue

        # 5) Markdown Table
        if stripped.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]:
            table_counter_ref[0] += 1
            header = split_md_row(lines[i])
            j = i + 2
            rows: List[List[str]] = []
            while j < n and lines[j].strip().startswith("|"):
                rows.append(split_md_row(lines[j]))
                j += 1
            out.append(render_table(table_counter_ref[0], header, rows, pending_table_title))
            pending_table_title = None
            i = j
            continue

        # 6) Image (![alt](./figures/figX.png)) -> embed crisp vector .pdf!
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            alt_text, rel_path = m_img.group(1), m_img.group(2)
            fig_counter_ref[0] += 1
            # Prefer vector .pdf sibling if it exists!
            img_path = (MD_PATH.parent / rel_path).resolve()
            pdf_sibling = img_path.with_suffix(".pdf")
            chosen = pdf_sibling if pdf_sibling.exists() else img_path
            # Clean figure number prefix for caption
            cap_tex = convert_inline_markdown(alt_text)
            out.append(r"\begin{figure}[htbp]")
            out.append(r"\centering")
            out.append(
                r"\includegraphics[width=0.98\textwidth,height=0.385\textheight,keepaspectratio]{"
                + str(chosen)
                + "}"
            )
            out.append(rf"\caption*{{{{\sffamily\bfseries\color{{Navy}}图 3.{fig_counter_ref[0]}：}} {cap_tex}}}")
            out.append(r"\end{figure}")
            # Prevent figure commentary from printing BEFORE the figure itself!
            nxt_k = i + 1
            while nxt_k < n and lines[nxt_k].strip() == "":
                nxt_k += 1
            if nxt_k < n and lines[nxt_k].strip().startswith("**图 "):
                out.append(r"\FloatBarrier")
            i += 1
            continue

        # 7) Lists (supports 1 level of nested sublists & multi-line display equations inside items!)
        ltype, lindent, lcontent = is_list_item(line)
        if ltype is not None:
            list_tex, next_i = parse_list(lines, i, base_indent=lindent, list_type=ltype)
            out.append(list_tex)
            i = next_i
            continue

        # 8) Regular Paragraph (consume consecutive plain lines)
        para_lines = [stripped]
        j = i + 1
        while j < n:
            nxt = lines[j]
            ns = nxt.strip()
            if (
                ns == ""
                or ns == "---"
                or ns == "$$"
                or ns.startswith("#")
                or ns.startswith("```")
                or ns.startswith("|")
                or ns.startswith("![")
                or re.match(r"^\*\*表 \d+\.\d+：.*\*\*$", ns)
                or is_list_item(nxt)[0] is not None
            ):
                break
            para_lines.append(ns)
            j += 1
        para_text = " ".join(para_lines)
        # Prevent orphaned bold lead-ins (e.g., "**核心统计启示**：") at page bottoms
        if re.match(r"^\*\*[^*]+\*\*[：:]\s*$", para_text):
            out.append(r"\needspace{4\baselineskip}")
        out.append(convert_inline_markdown(para_text) + "\n")
        i = j

    return "\n".join(out)


def parse_list(lines: List[str], start_i: int, base_indent: int, list_type: str) -> Tuple[str, int]:
    """Parse nested bullet / numbered lists including indented display math $$...$$."""
    n = len(lines)
    i = start_i
    out: List[str] = [rf"\begin{{{list_type}}}"]

    def match_item(line: str) -> Tuple[Optional[str], int, str]:
        m_ul = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        if m_ul:
            return ("itemize", len(m_ul.group(1)), m_ul.group(2))
        m_ol = re.match(r"^(\s*)\d+\.\s+(.*)$", line)
        if m_ol:
            return ("enumerate", len(m_ol.group(1)), m_ol.group(2))
        return (None, 0, "")

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if stripped == "":
            # Peek ahead: if next non-blank line continues the same list or nested list, keep going
            k = i + 1
            while k < n and lines[k].strip() == "":
                k += 1
            if k < n:
                nt, ni, _ = match_item(lines[k])
                if nt is not None and ni >= base_indent and (ni > base_indent or nt == list_type):
                    i = k
                    continue
                if lines[k].startswith(" " * (base_indent + 2)):
                    i = k
                    continue
            break

        lt, li, lc = match_item(line)
        if lt == list_type and li == base_indent:
            out.append(r"\item " + convert_inline_markdown(lc))
            i += 1
            # Consume indented continuations, display equations, and nested sublists
            while i < n:
                nl = lines[i]
                ns = nl.strip()
                if ns == "":
                    # Check if nested content follows
                    k = i + 1
                    while k < n and lines[k].strip() == "":
                        k += 1
                    if k < n and (lines[k].startswith(" " * (base_indent + 2))):
                        i = k
                        continue
                    break
                nlt, nli, _ = match_item(nl)
                if nlt is not None and nli <= base_indent:
                    break
                if nlt is not None and nli > base_indent:
                    sub_tex, next_i = parse_list(lines, i, base_indent=nli, list_type=nlt)
                    out.append(sub_tex)
                    i = next_i
                    continue
                if ns == "$$":
                    j = i + 1
                    m_lines = []
                    while j < n and lines[j].strip() != "$$":
                        m_lines.append(lines[j])
                        j += 1
                    out.append(r"\[")
                    out.append("\n".join(m_lines))
                    out.append(r"\]")
                    i = j + 1
                    continue
                if nl.startswith(" " * (base_indent + 2)):
                    out.append(convert_inline_markdown(ns))
                    i += 1
                    continue
                break
        else:
            break

    out.append(rf"\end{{{list_type}}}")
    return "\n".join(out), i


def compile_pdf() -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    md_text = MD_PATH.read_text(encoding="utf-8")
    tex_source = build_latex_document(md_text)
    TEX_PATH.write_text(tex_source, encoding="utf-8")
    print(f"Wrote LaTeX source: {TEX_PATH} ({len(tex_source):,} chars)")

    # Run XeLaTeX three times so TOC pagination and LastPage converge 100% identically
    for run_idx in (1, 2, 3):
        print(f"Running XeLaTeX pass {run_idx}/3 ...")
        proc = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error", TEX_PATH.name],
            cwd=str(BUILD_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        log_path = BUILD_DIR / f"xelatex_pass{run_idx}.log"
        log_path.write_text(proc.stdout, encoding="utf-8")
        if proc.returncode != 0:
            print(f"XeLaTeX pass {run_idx} FAILED! Tail of log:")
            print("\n".join(proc.stdout.splitlines()[-50:]))
            sys.exit(1)

    built_pdf = BUILD_DIR / (TEX_PATH.stem + ".pdf")
    shutil.copy2(built_pdf, OUT_PDF)
    print(f"Successfully exported PDF: {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")

    # Audit XeLaTeX log for missing characters or severe overfull hboxes
    log_text = (BUILD_DIR / "xelatex_pass3.log").read_text(encoding="utf-8")
    missing_chars = [l for l in log_text.splitlines() if "Missing character" in l]
    overfull = [l for l in log_text.splitlines() if "Overfull \\hbox" in l]
    print(f"Audit -> Missing characters: {len(missing_chars)}, Overfull hboxes: {len(overfull)}")
    for mc in missing_chars[:10]:
        print("  MISSING CHAR:", mc)
    for ov in overfull[:15]:
        print("  OVERFULL:", ov)


if __name__ == "__main__":
    compile_pdf()
