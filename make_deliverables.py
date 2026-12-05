import os
import re
import html
import shutil
import subprocess

os.makedirs("deliverables", exist_ok=True)
BT = "`" * 3

# --- 1) FİGÜR 4'TEKİ UZUN REACTOME ETİKETİNİ KISALT VE YENİDEN ÇİZ ---
pkg_file = "build_publication_package.py"
if os.path.exists(pkg_file):
    src = open(pkg_file, "r", encoding="utf-8").read()
    old_line = r'short = re.sub(r"\s*R-HSA-\d+|\s*\(GO:\d+\)", "", pname).strip()'
    new_line = (
        old_line + "\n"
        '            if len(short) > 46:\n'
        '                short = "Respiratory Electron Transport & ATP Synthesis" if "respiratory electron" in short.lower() else short[:44] + "..."'
    )
    if old_line in src and "len(short) > 46" not in src:
        src = src.replace(old_line, new_line)
        src = src.replace('subprocess.run(["open", fig4_path], check=False)', "pass")
        open(pkg_file, "w", encoding="utf-8").write(src)
        subprocess.run(["python", pkg_file], check=True)
        print("1) Figür 4 etiketi dengelendi ve yeniden kaydedildi.")

# --- 2) AKADEMİK GİTHUB VİTRİNİ (README.md) ---
readme_md = """# Sanal Hücre — Transcriptome-Guided Discovery of Asymmetric Sequential Drug Traps

[![Dataset](https://img.shields.io/badge/Dataset-Tahoe--100M-2563eb)](#)
[![Validation](https://img.shields.io/badge/Pan--Cancer-7%2F7%20%26%206%2F6%20Replicated-16a34a)](#)
[![Status](https://img.shields.io/badge/Status-Preprint%20%26%20Wet--Lab%20Ready-0f766e)](#)

Systematic *in-silico* discovery and cross-organ external validation of **order-dependent ("one-two punch") sequential cancer therapies** ($A \\to B$) that trap adaptive transcriptional escape programs across multiple solid tumors while sparing non-malignant human cells (`hTERT-HPNE`).

---

## Key Scientific Findings (Plate 3, 5.0 µM — Zero DrugComb Prior History)

Using a zero-noise, ribosome/housekeeping-depleted pipeline (`baseMean >= 15`, `padj < 0.05`, effect-size LFC scoring, `N = 2,000` permutation FDR) trained on `PANC-1` and `A549` and externally validated on up to **5 unseen cancer lines across 4 organs** (`CFPAC-1`, `MIA PaCa-2`, `NCI-H460`, `SW480`, `KATO III`) against healthy human pancreatic ductal cells (`hTERT-HPNE`), two mTOR/p70S6K-primed traps achieved **100% pan-cancer replication**:

| Sequential Trap ($A \\to B$) | Clinical Status | Cancer Replication | Mean Cancer $T(A \\to B)$ | Reverse $T(B \\to A)$ | Healthy `hTERT-HPNE` | Exact Asymmetry $p$ | Cancer > HPNE $p$ | Conserved Escape Mechanism |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`LY-2584702` $\\to$ `PH-797804`** | Phase I $\\to$ Phase II | **7 / 7** (4 organs) | `+0.232` | `+0.069` | **`-0.237`** | **`0.0078`** | **`0.0078`** | Mitochondrial **OXPHOS** (KEGG `adj. p = 2.3e-16`) + **`GPX4/GPX1`** ferroptosis shield |
| **`AZD-8055` $\\to$ `Abemaciclib`** | Phase I $\\to$ **FDA Approved** | **6 / 6** (3/3 PDAC) | `+0.142` | `-0.0001` | **`-0.121`** | **`0.0156`** | **`0.0156`** | **`OPTN`** selective autophagy (6/6) + **`JAK1/STAT5B`** survival (Reactome `adj. p = 0.030`) |

---

## Publication Figures

### Figure 1 — Zero-Noise Discovery & Healthy-Tissue Selectivity
![Figure 1](results/figures/clean_signaling_discovery.png)

### Figure 2 — External Validation Across 4 Organs vs. Healthy `hTERT-HPNE`
![Figure 2](results/figures/external_validation_fda_traps.png)

### Figure 3 — Directional Asymmetry ($A \\to B > B \\to A$) & Conserved Core Escape Genes
![Figure 3](results/figures/fig3_pancancer_mechanism_and_asymmetry.png)

### Figure 4 — Enrichr Pathway Enrichment & Mechanistic Core Gene Map
![Figure 4](results/figures/fig4_mechanistic_pathways.png)

---

## Deliverables & Reproduction

- **Manuscript Draft (IMRaD, English):** [`PAPER_DRAFT.md`](PAPER_DRAFT.md) | `deliverables/PAPER_DRAFT.pdf`
- **Wet-Lab (*In Vitro*) Validation Protocol (1-Page, Turkish):** [`WETLAB_PROTOCOL.md`](WETLAB_PROTOCOL.md) | `deliverables/WETLAB_PROTOCOL.pdf`

__BT__bash
# Re-run full discovery, external validation, mechanistic enrichment, and figure generation
python clean_scan.py
python clean_signaling.py
python external_validate.py
python mechanistic_proof.py
python build_publication_package.py
__BT__

*Note: All findings are computational hypotheses derived from single-agent Tahoe-100M transcriptomic perturbations and require physical sequential in-vitro verification.*
""".replace("__BT__", BT)

with open("README.md", "w", encoding="utf-8") as f:
    f.write(readme_md.strip() + "\n")
print("2) Profesyonel GitHub vitrini oluşturuldu: README.md")

# --- 3) MARKDOWN -> ŞIK HTML -> PDF DÖNÜŞTÜRÜCÜ ---
def inline_fmt(text):
    text = html.escape(text)
    repls = [
        (r"\to", "→"), (r"\ge", "≥"), (r"\le", "≤"), (r"\times", "×"),
        (r"\cdot", "·"), (r"\Delta_{\text{asym}}", "Δ_asym"),
        (r"\text{LFC}_A(g)", "LFC_A(g)"), (r"\text{LFC}_B(g)", "LFC_B(g)"),
        (r"\frac{1}{|E_A|}", "1/|E_A|"), (r"\sum_{g \in E_A}", "Σ_(g∈E_A)"),
        (r"\mathrm", ""),
    ]
    for k, v in repls:
        text = text.replace(k, v)
    text = re.sub(r"\$([^$]+)\$", r"<span class='math'>\1</span>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
    return text

def md_to_html(md_text):
    lines = md_text.splitlines()
    out = []
    in_ul, in_ol, in_table = False, False, False
    table_rows = []

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    def flush_table():
        nonlocal in_table, table_rows
        if not in_table or not table_rows:
            return
        out.append("<table>")
        for idx, row in enumerate(table_rows):
            cells = [c.strip() for c in row.strip().strip("|").split("|")]
            if idx == 1 and all(re.match(r"^:?-{2,}:?$", c.replace(" ", "")) for c in cells):
                continue
            tag = "th" if idx == 0 else "td"
            if idx == 0:
                out.append("<thead><tr>" + "".join(f"<{tag}>{inline_fmt(c)}</{tag}>" for c in cells) + "</tr></thead><tbody>")
            else:
                out.append("<tr>" + "".join(f"<{tag}>{inline_fmt(c)}</{tag}>" for c in cells) + "</tr>")
        out.append("</tbody></table>")
        in_table = False
        table_rows = []

    for raw in lines:
        s = raw.strip()
        if s.startswith("|") and s.endswith("|"):
            close_lists()
            in_table = True
            table_rows.append(s)
            continue
        elif in_table:
            flush_table()

        if not s:
            close_lists()
            continue
        if s == "---":
            close_lists()
            out.append("<hr/>")
        elif s.startswith("$$") and s.endswith("$$"):
            close_lists()
            out.append(f"<div class='eq'>{inline_fmt(s.strip('$'))}</div>")
        elif s.startswith("### "):
            close_lists()
            out.append(f"<h3>{inline_fmt(s[4:])}</h3>")
        elif s.startswith("## "):
            close_lists()
            out.append(f"<h2>{inline_fmt(s[3:])}</h2>")
        elif s.startswith("# "):
            close_lists()
            out.append(f"<h1>{inline_fmt(s[2:])}</h1>")
        elif re.match(r"^[-*] ", s):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{inline_fmt(s[2:])}</li>")
        elif re.match(r"^\d+\. ", s):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{inline_fmt(re.sub(r'^\d+\.\s+', '', s))}</li>")
        else:
            close_lists()
            out.append(f"<p>{inline_fmt(s)}</p>")

    close_lists()
    flush_table()
    return "\n".join(out)

CSS = """
@page { size: A4; margin: 16mm 15mm; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; color: #111827; font-size: 10.2pt; line-height: 1.5; max-width: 820px; margin: 0 auto; }
h1 { font-size: 16pt; color: #0f172a; border-bottom: 2px solid #0f766e; padding-bottom: 6px; margin-top: 0; }
h2 { font-size: 12.5pt; color: #0f766e; margin-top: 18px; margin-bottom: 6px; page-break-after: avoid; }
h3 { font-size: 10.8pt; color: #1e293b; margin-top: 12px; margin-bottom: 4px; page-break-after: avoid; }
p { margin: 6px 0; text-align: justify; }
ul, ol { margin: 6px 0 8px 18px; padding: 0; }
li { margin-bottom: 4px; }
code { background: #f1f5f9; padding: 1px 4px; border-radius: 3px; font-family: Menlo, monospace; font-size: 8.8pt; color: #0f172a; }
.math { font-style: italic; font-weight: 500; }
.eq { background: #f8fafc; border-left: 3px solid #0f766e; padding: 8px 12px; margin: 10px 0; font-family: Georgia, serif; font-size: 10.5pt; text-align: center; }
table { width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 8.4pt; page-break-inside: avoid; }
th { background: #0f766e; color: white; text-align: left; padding: 5px 6px; font-weight: 600; }
td { border-bottom: 1px solid #cbd5e1; padding: 4.5px 6px; vertical-align: top; }
tr:nth-child(even) td { background: #f8fafc; }
hr { border: none; border-top: 1px solid #cbd5e1; margin: 12px 0; }
.fig-box { page-break-inside: avoid; margin: 14px 0; text-align: center; border: 1px solid #e2e8f0; border-radius: 6px; padding: 8px; background: #ffffff; }
.fig-box img { max-width: 100%; height: auto; display: block; margin: 0 auto; }
.fig-cap { font-size: 8.6pt; color: #334155; margin-top: 6px; text-align: left; }
"""

FIGURES_HTML = """
<div style="page-break-before: always;"></div>
<h2>Main Figures</h2>
<div class="fig-box">
  <img src="{f1}"/>
  <div class="fig-cap"><strong>Figure 1.</strong> Zero-noise, ribosome-free sequential trap discovery in PANC-1 and A549 benchmarked against non-malignant human pancreatic ductal cells (hTERT-HPNE) at uniform 5.0 µM concentration.</div>
</div>
<div class="fig-box">
  <img src="{f2}"/>
  <div class="fig-cap"><strong>Figure 2.</strong> Full-transcriptome external validation across unseen cancer lines spanning four organs versus healthy hTERT-HPNE control.</div>
</div>
<div class="fig-box">
  <img src="{f3}"/>
  <div class="fig-cap"><strong>Figure 3.</strong> Directional order asymmetry (A→B vs. B→A) exact permutation statistics and conserved pan-cancer escape gene signatures for LY-2584702 → PH-797804 (7/7 lines, p = 0.0078) and AZD-8055 → Abemaciclib (6/6 lines, p = 0.0156).</div>
</div>
<div class="fig-box">
  <img src="{f4}"/>
  <div class="fig-cap"><strong>Figure 4.</strong> Enrichr pathway enrichment highlighting OXPHOS/GPX4 ferroptosis shielding (KEGG adj. p = 2.3×10⁻¹⁶) and JAK1/STAT5B–OPTN autophagy axes, alongside single-gene tumor vs. healthy hTERT-HPNE selectivity.</div>
</div>
""".format(
    f1="file://" + os.path.abspath("results/figures/clean_signaling_discovery.png"),
    f2="file://" + os.path.abspath("results/figures/external_validation_fda_traps.png"),
    f3="file://" + os.path.abspath("results/figures/fig3_pancancer_mechanism_and_asymmetry.png"),
    f4="file://" + os.path.abspath("results/figures/fig4_mechanistic_pathways.png"),
)

WETLAB_FIG_HTML = """
<div style="page-break-before: always;"></div>
<h2>Ek: Hesaplamalı Doğrulama ve Mekanizma Özeti</h2>
<div class="fig-box">
  <img src="{f2}"/>
  <div class="fig-cap"><strong>Şekil A.</strong> Bağımsız kanser hatları vs. sağlıklı hTERT-HPNE seçicilik haritası (Plate 3, 5.0 µM).</div>
</div>
<div class="fig-box">
  <img src="{f4}"/>
  <div class="fig-cap"><strong>Şekil B.</strong> Korunmuş kaçış yolakları (OXPHOS/GPX4 & JAK1/STAT5B–OPTN) ve mekanistik çekirdek gen haritası.</div>
</div>
""".format(
    f2="file://" + os.path.abspath("results/figures/external_validation_fda_traps.png"),
    f4="file://" + os.path.abspath("results/figures/fig4_mechanistic_pathways.png"),
)

chrome_candidates = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    shutil.which("google-chrome"),
    shutil.which("chromium"),
]
CHROME_BIN = next((c for c in chrome_candidates if c and os.path.exists(c)), None)

def build_pdf(md_path, out_stem, append_html=""):
    body = md_to_html(open(md_path, "r", encoding="utf-8").read()) + append_html
    full_html = f"<!DOCTYPE html><html lang='tr'><head><meta charset='utf-8'><title>{out_stem}</title><style>{CSS}</style></head><body>{body}</body></html>"
    html_path = os.path.abspath(f"deliverables/{out_stem}.html")
    pdf_path = os.path.abspath(f"deliverables/{out_stem}.pdf")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(full_html)
    if CHROME_BIN:
        subprocess.run(
            [CHROME_BIN, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", f"file://{html_path}"],
            check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if os.path.exists(pdf_path) and os.path.getsize(pdf_path) > 5000:
            print(f"3) PDF oluşturuldu: deliverables/{out_stem}.pdf ({os.path.getsize(pdf_path)//1024} KB)")
            return pdf_path
    print(f"3) Yazdırmaya hazır HTML oluşturuldu: deliverables/{out_stem}.html")
    return html_path

p_paper = build_pdf("PAPER_DRAFT.md", "PAPER_DRAFT", append_html=FIGURES_HTML)
p_wetlab = build_pdf("WETLAB_PROTOCOL.md", "WETLAB_PROTOCOL", append_html=WETLAB_FIG_HTML)

subprocess.run(["open", p_wetlab], check=False)
subprocess.run(["open", p_paper], check=False)