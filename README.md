# 单晶硅光伏组件碳足迹完整项目包 v5.7

本项目从作者上传的 `v5_6_complete_project.zip` 建立独立副本。论文以其中 `paper/` 的黑字最新版为内容底稿；v5.7 不改写论文内容，只整理单文件 LaTeX 的章节结构、让一级章节和参考文献分别另起一页，并修复正式 PDF、TeXPage、说明和校验和之间的版本对齐。

## 目录

- `paper/`：v5.7 正式单文件 XeLaTeX 源文件、PDF和构建日志。
- `texpage/`：TeXPage 最小导入目录，包含主 TeX 和5张正文 PDF。
- `figures_publication_v5_4/`：论文实际引用的5张正式图。
- `figures/`：核心模型可重新生成的完整图形输出。
- `code/`：模型、情景、Monte Carlo、绘图及验收代码。
- `data_input/`、`data_raw/`、`data_processed/`：输入、原始数据、模型结果和审计资料。
- `docs/`：v5.6上传包核验、v5.7章节分页说明、验收结果及历史资料。

## Data sources
本仓库仅提供研究程序和论文图件。组件清单与工艺电力来源于IEA PVPS Task 12，省级电力因子来源于生态环境部和国家统计局，太阳辐照数据来源于NASA POWER，材料排放因子通过openLCA查询ecoinvent 3.9.1 Cutoff获得。
由于数据库许可和项目授权限制，原始数据、材料因子工作簿及中间计算结果未上传。

## 论文编译

```bash
cd paper
xelatex -interaction=nonstopmode -halt-on-error single_si_pv_carbon_footprint_paper_v5_7.tex
xelatex -interaction=nonstopmode -halt-on-error single_si_pv_carbon_footprint_paper_v5_7.tex
```

编译器必须选择 XeLaTeX。参考文献已经写在主 TeX 中，不需要 `.bib` 或 `.bst`。

标题、摘要和关键词保持连续。引言、数据来源与研究边界、方法、制造端模型参数、结果与分析、讨论、结论以及参考文献均从新页开始；小节不强制分页。

## TeXPage

上传 `texpage/` 中的主 TeX 和 `figures/`，将 `single_si_pv_carbon_footprint_paper_v5_7.tex` 设置为主文件，选择 XeLaTeX并连续编译两遍。

## 核心模型复现

在项目根目录运行：

```bash
python code/build_pv_cf_model.py
python code/advanced_lca_scenarios.py
python code/render_figures_reportlab.py --final --output-dir figures --dpi 300
```

日常完整性验收使用：

```bash
python code/validate_v5_7_package.py
```

`validate_v4_rng_stabilized.py`、`run_rng_reproducibility_tests.py` 和 `validate_v5_4_package.py` 是历史迁移审计脚本，分别依赖包外旧版本目录或旧主文件名；为保持历史审计逻辑，本版不改写这些脚本，也不把它们作为 v5.7 的独立验收入口。

## 内容保持原则

- 当前 `paper/` 主 TeX 是唯一权威来源。
- v5.7 的新增注释和 `\clearpage` 只改变源码可读性与章节分页。
- 论文文字、数字、图表、公式和引用内容与作者当前 v5.6 主 TeX一致。
- `\showadditionsfalse` 保持启用，现有 `\vadd{}` 内容以黑色输出。
