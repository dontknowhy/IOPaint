# scripts/

仓库自带的一次性脚本。产品路径在 `iopaint/`，这里只有工具：健康检查、环境搭建、打包、性能探针、
模型格式转换。

| 脚本 | 干什么 |
| --- | --- |
| `check.sh` | 交接前的整树健康检查（见 `docs/agents/type-check.md` / AGENTS.md → Health check） |
| `check_types.py` | 只检查新增行的 mypy 门，和 `ci.yml` 的 `backend` 作业同一条命令 |
| `setup_conda.sh` | 用根目录 `environment.yml` 创建/更新 conda 环境 |
| `pack.sh` / `pack.bat` | 用 conda-pack 打可分发的压缩包 |
| `perf_webui.py` | Playwright 跨内核 WebUI 性能基准 |
| `spike_jpeg_dct.py` | JPEG DCT 系数域局部替换的测量脚本 |
| `convert_vae_pt_to_diffusers.py` | VAE 权重转 diffusers 格式 |
| `tool.py` | 上游 diffusers 的 checkpoint 合并/导出脚本 |
| `environment.yaml` | **过期残留，不要用**（历史原因见 `docs/agents/torch-and-env.md`） |
| `user_scripts/` | 打进去的 Windows 批处理入口 |

## check.sh — 交接前的健康检查

和 `.github/workflows/ci.yml` 跑同一套命令，顺序固定（前端先构建，`test_webui` 才跑得起来）：

1. `cd web_app && npm run lint`
2. `npm run test`（vitest）
3. `npm run build`，产物拷进 `iopaint/web_app`（gitignore 的构建输出）
4. `pytest -m "not slow" -q`（当前：939 passed / 308 deselected，约 2 分钟；缺 playwright 时 `test_webui`
   自己跳过）
5. `python scripts/check_types.py`；mypy 没装就打印跳过提示后继续

只想跑「不起 Node 的后端快测」就直接 `pytest -m "not slow" -q`。解释器可用 `PYTHON=` 覆盖。

## check_types.py — 只盯新增行

diff 里新增的行上出现 mypy 报错才失败；旧行的错误只打印、不算失败。mypy 取自运行它的解释器
（`sys.executable -m mypy`，`MYPY=/path/to/mypy` 可覆盖），所以要用装了运行时依赖的那个环境跑。
详见 `docs/agents/type-check.md`。

```bash
python scripts/check_types.py            # vs origin/main
python scripts/check_types.py HEAD       # vs 上一次提交
```

## 环境与打包

- `setup_conda.sh` 读的是**仓库根目录的 `environment.yml`**，`scripts/environment.yaml` 是
  lama-cleaner 时代的残留，没有本项目的依赖，别拿它建环境。
- `pack.sh`（`pack.bat`）用 `conda install -c conda-forge conda-pack` → `conda env create` →
  `conda pack` → 把 `user_scripts/*.bat` 拷进去再打成 zip。里面几处路径（BUILD_DIST/BUILD_ENV、
  `~/miniconda3`）仍旧是 lama-cleaner 时代的默认值，跑之前先改。
- `user_scripts/*.bat` 是打进包里的 Windows 启动入口：先 `installer\Scripts\activate.bat`，
  再 `conda-unpack`、装 torch、装/更新 iopaint，最后启服务或配置页。注意里面的 torch 版本
  （2.1.2 / cu118）是按打包时的目标机写的，改不改看你要支持的机器。

## 性能探针（本地，不进 CI）

- `perf_webui.py`：Playwright 在 chromium / firefox / webkit 上各跑同一组场景（load、open_image、
  stroke、滑块拖动、resize、idle），指标一律越小越好；React commit 数通过注入
  `__REACT_DEVTOOLS_GLOBAL_HOOK__` 采集，不给生产代码塞探针。`--json` / `--baseline` 存-比；
  `--url` 可复用已启动的服务，否则自己起一个随机端口的服务。**需要已构建的 `iopaint/web_app`**
  和已安装的内核，缺哪个跳哪个。
- `spike_jpeg_dct.py`：纯 Python JPEG 系数域局部替换的实测（往返一致、区域外逐像素一致、
  progressive 的 fallback、12MP 编解码耗时）。只做测量，不进产品路径。

## 模型格式转换

- `convert_vae_pt_to_diffusers.py`：`.vae.pt` → diffusers `AutoencoderKL`，默认路径还是
  lama-cleaner 的示例路径，用时显式传 `--vae_pt_path` / `--dump_path`。
- `tool.py`：上游 diffusers 的 checkpoint 合并/导出示例，硬编码了模型 id，只作参考脚本。