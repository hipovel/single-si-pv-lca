# 公开仓库隔离手动复现操作单

## 三层隔离

1. 克隆GitHub仓库或复制一份全新的测试副本；
2. 将Python 3.12虚拟环境建立在项目目录之外；
3. 每次计算使用新的`runs/`子目录。

示例：

```bash
PROJECT="/你的路径/single-si-pv-lca"
VENV="/你的独立环境路径/single_si_pv_lca_py312"
RUN="$PROJECT/runs/manual_review_01"

python3.12 -m venv "$VENV"
source "$VENV/bin/activate"
export PYTHONDONTWRITEBYTECODE=1

cd "$PROJECT"
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
```

## 授权输入

公开仓库不再分发ecoinvent派生材料因子工作簿。拥有合法访问权限的复现者应把经过核验的工作簿复制到：

```text
inputs/single_si_pv_material_emission_factors.xlsx
```

工作簿未就位时，`preflight.py`失败是预期行为，不应绕过检查。

## 运行

```bash
python code/preflight.py --run-dir "$RUN"

python code/build_pv_cf_model.py --run-dir "$RUN"
python code/advanced_lca_scenarios.py --run-dir "$RUN"
python code/collect_extended_datasets.py --run-dir "$RUN" --offline
python code/sensitivity_tornado.py --run-dir "$RUN"
python code/render_verified_manuscript_figures.py --run-dir "$RUN" --pdf-only
python code/render_figures_reportlab.py --run-dir "$RUN" --final --pdf-only
python code/validate_reproduction.py --run-dir "$RUN"
```

完整授权复现的预期结果为预检`6/6`和结果验证`23/23`。所有新文件只能出现在`$RUN`中。

第二次复现请换用新目录，例如：

```bash
RUN="$PROJECT/runs/manual_review_02"
```

不要覆盖第一次结果，也不要把`runs/`生成内容提交到Git。
