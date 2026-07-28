# AIMS v4 逐程序运行与复核指南

## 1. 运行前准备

建议使用Python 3.12（兼容3.11），并至少预留1 GB磁盘空间。所有命令从公开仓库根目录运行。为避免虚拟环境和Python字节码写入项目，推荐将虚拟环境放在项目外，并在运行前禁止生成源码目录下的 `__pycache__`：

```bash
AIMS_PROJECT="/你的路径/single-si-pv-lca"
AIMS_VENV="/独立路径/aims_v3_py312"

python3.12 -m venv "$AIMS_VENV"
source "$AIMS_VENV/bin/activate"
export PYTHONDONTWRITEBYTECODE=1

python -m pip install --upgrade pip
python -m pip install -r "$AIMS_PROJECT/requirements-lock.txt"

cd "$AIMS_PROJECT"
AIMS_RUN="$AIMS_PROJECT/runs/manual_review"
python code/preflight.py --run-dir "$AIMS_RUN"
```

Windows PowerShell 激活命令为：

```powershell
.\.venv\Scripts\Activate.ps1
```

公开仓库因许可原因不提供材料因子工作簿。拥有授权的用户必须先将已验收工作簿放到：

```text
inputs/single_si_pv_material_emission_factors.xlsx
```

没有该文件时，预检在材料工作簿检查处失败是预期行为，不应继续计算。授权工作簿就位后，预检应显示6/6通过，包括13项材料因子、31份NASA缓存、随机流注册表、依赖和磁盘空间。

## 2. 按顺序手动运行

### 第1步：基础制造端模型

```bash
python code/build_pv_cf_model.py --run-dir runs/manual_review
```

作用：读取材料因子Excel，生成基础BOM、材料贡献、工艺电力、省级电力因子和通用19.5%参考组件结果。

主要输出：`runs/manual_review/data_processed/pv_cf_scenario_results.csv`。正常应为31行，全国结果为约494.3792 kgCO2e/kWp。预计约1秒。

### 第2步：技术路线和Monte Carlo

```bash
python code/advanced_lca_scenarios.py --run-dir runs/manual_review
```

作用：生成PERC、TOPCon、HJT与三套情景的9组确定性结果，并按固定种子42和PCG64注册表运行9×20,000次Monte Carlo。

主要输出：

- `advanced_deterministic_technology_factor_results.csv`：9行；
- `monte_carlo_uncertainty_summary_canonical.csv`：9行；
- `monte_carlo_samples_v4/mc_inputs_*.csv`：9个文件，每个20,000行数据；
- `monte_carlo_samples_v4/mc_samples_*.csv`：9个文件，每个2,500行审阅样本。

预计约5秒。使用锁定依赖时不应出现NumPy版本警告。

### 第3步：区域发电和生产—使用矩阵

```bash
python code/collect_extended_datasets.py \
  --run-dir runs/manual_review \
  --offline
```

作用：使用包内31份NASA POWER缓存，生成31地发电量、30×31共930个生产—使用组合、同省结果、效率—绿电组合及发电碳强度不确定性。

主要输出：

- `province_pv_yield_nasa_power_summary.csv`：31行；
- `production_use_lifecycle_carbon_intensity_matrix.csv`：930行；
- `efficiency_green_power_scenarios.csv`：620行。

默认不得联网。只有确实要重新下载缺失NASA数据时才使用 `--allow-network`。预计约1秒。

### 第4步：龙卷图与Spearman复核

```bash
python code/sensitivity_tornado.py --run-dir runs/manual_review
```

作用：先确认确定性算式能复现9组结果，再生成OAT龙卷表、Spearman相关表和龙卷图。

主要输出：

- `data_processed/tornado_perc_ecoinvent.csv`：16行；
- `data_processed/tornado_spearman_perc_ecoinvent.csv`：30行；
- `figures/manuscript/advanced_tornado_sensitivity.pdf`。

首次运行可能因字体缓存需要10—30秒，之后通常更快。

### 第5步：生成5张验收样式正文图

```bash
python code/render_verified_manuscript_figures.py \
  --run-dir runs/manual_review \
  --pdf-only
```

作用：生成综合图、生产—使用气泡图、效率—绿电热图、材料热点图和减排瀑布图。它们与第4步龙卷图合计6张英文正文图。预计1秒内。

### 可选：生成全部14张分析图

```bash
python code/render_figures_reportlab.py \
  --run-dir runs/manual_review \
  --final \
  --pdf-only
```

这些图用于分析和补充材料，不会自动替换投稿图片。

### 最后：验证重算结果

```bash
python code/validate_reproduction.py --run-dir runs/manual_review
```

应显示23/23通过。验证内容包括关键CSV、13项材料、9组MC、每组20,000条输入、31地、930矩阵、620效率—绿电组合、6张图及参考结果完整性。

## 3. 一键模拟第三方复现

```bash
python run_pipeline.py \
  --run-dir runs/full_review \
  --offline
```

如需14张补充图：

```bash
python run_pipeline.py \
  --run-dir runs/full_review_all_figures \
  --offline \
  --include-all-figures
```

每一步日志保存在对应运行目录的 `logs/`。

## 4. 常见问题

- `ModuleNotFoundError`：没有激活 `.venv`，或未安装锁定依赖。
- 材料因子Excel缺失：公开仓库按许可要求没有附带该文件；只有拥有授权的用户才能将验收工作簿放入规定路径。
- NASA缓存缺失：先重新解压；不要为了绕过文件损坏直接使用 `--allow-network`。
- 找不到上一步CSV：必须按第1—5步顺序运行，且所有命令使用同一个 `--run-dir`。
- PDF哈希不同：PDF容器元数据会受库版本影响，验证器比较固定分辨率下的可见渲染，并同时核对图源CSV。
- 想重新开始：换一个新的运行目录名称，例如 `runs/manual_review_2`，不要删除参考结果。
- 源码目录出现 `__pycache__`：说明没有执行 `export PYTHONDONTWRITEBYTECODE=1`；缓存不影响结果，但严格隔离复核应在新的解压副本中设置该变量后再运行。

`factor_data.py`、`project_utils.py`、`random_stream_registry.py`、`scenario_ordering.py`和`runtime_paths.py`是共享模块，不应直接运行，也不能删除。

英文投稿稿件、TeXPage文件和AIMS投稿验证程序独立保存，不属于本公开计算仓库。
