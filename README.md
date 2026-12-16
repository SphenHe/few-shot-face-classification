# Few-Shot Face Classification

从 `data/raw/` 中识别包含目标人物的照片，并把结果导出到 `data/results/`。

## 环境配置

直接运行配置脚本：

```bash
python3 setup_env.py
```

脚本会在安装 `facenet-pytorch` 前先安装 PyTorch。Linux/Windows 默认使用
PyTorch CPU 专用索引，因此会按当前 Python 版本自动选择兼容的 CPU 版
`torch`/`torchvision`，不会下载 CUDA 运行时依赖。macOS 没有 CUDA 构建，脚本使用默认
PyPI 索引安装兼容版本。

脚本会优先从内网镜像下载 `facenet_pytorch-3.0.0-py3-none-any.whl`。镜像不可用时，会尝试从
[GitHub Actions 构建记录](https://github.com/SphenHe/facenet-pytorch/actions/runs/29685412234)
下载 `facenet-pytorch-wheel` artifact；该步骤需要已登录的 `gh`，或环境变量
`GH_TOKEN`/`GITHUB_TOKEN`。artifact 仍不可用时，才从固定的 GitHub commit 构建。

已有本地 wheel 时可跳过上述 wheel 下载顺序：

```bash
python3 setup_env.py --facenet-wheel /path/to/facenet_pytorch-3.0.0-py3-none-any.whl
```

如果使用 Conda，环境创建后激活：

```bash
conda activate few-shot-face-classification
```

也可以先用 Conda 配置文件创建基础环境，再安装 CPU PyTorch、wheel 和本项目。Linux/Windows：

```bash
conda env create -f environment.yml
conda activate few-shot-face-classification
python -m pip install "torch>=2.4,<2.10" "torchvision>=0.19,<0.25" --index-url https://download.pytorch.org/whl/cpu
python -m pip install /path/to/facenet_pytorch-3.0.0-py3-none-any.whl
python -m pip install -e .
```

macOS：

```bash
conda env create -f environment.yml
conda activate few-shot-face-classification
python -m pip install "torch>=2.4,<2.10" "torchvision>=0.19,<0.25"
python -m pip install /path/to/facenet_pytorch-3.0.0-py3-none-any.whl
python -m pip install -e .
```

强制使用 Python venv：

```bash
python3 setup_env.py --env-manager venv
source .venv/bin/activate
```

Windows PowerShell 激活 venv：

```powershell
.\.venv\Scripts\Activate.ps1
```

已有环境时先安装 CPU PyTorch，再安装 wheel 和本项目。Linux/Windows：

```bash
python -m pip install "torch>=2.4,<2.10" "torchvision>=0.19,<0.25" --index-url https://download.pytorch.org/whl/cpu
python -m pip install /path/to/facenet_pytorch-3.0.0-py3-none-any.whl
python -m pip install -e .
```

macOS：

```bash
python -m pip install "torch>=2.4,<2.10" "torchvision>=0.19,<0.25"
python -m pip install /path/to/facenet_pytorch-3.0.0-py3-none-any.whl
python -m pip install -e .
```

依赖环境需要 Python 3.9 到 3.14。项目固定使用自维护的
[`facenet-pytorch` 3.0.0](https://github.com/SphenHe/facenet-pytorch)，支持 NumPy 2.x
及较新的 PyTorch/Python 版本。

验证安装：

```bash
python -c "from few_shot_face_classification import detect_and_export; print('OK')"
```

## 数据目录

所有数据统一放在 `data/`：

```text
data/
├── labeled/
├── raw/
├── results/              # 脚本生成
└── embeddings_cache.pkl  # 脚本生成
```

`data/labeled/` 中每张图片应只包含一个人脸，文件名格式为 `姓名_编号.jpg`，例如：

```text
data/labeled/
├── sheldon_1.jpg
├── sheldon_2.jpg
├── penny_1.jpg
└── none_1.jpg
```

`none_*.jpg` 表示非目标人物，可用于减少误识别。

`data/raw/` 中放待分类图片，可以包含多人、单人或无人脸。

## 运行

```bash
python run_classification.py
```

结果会写入 `data/results/`，每个识别到的人物一个子目录。

统计照片上的人数：

```bash
python count_people.py data/raw
```

也可以统计单张照片，并可导出 CSV：

```bash
python count_people.py data/raw/group1.jpeg --csv data/people_count.csv
```

摄像头测试：

```bash
python test_cv.py
```

实时识别：

```bash
python video_realtime.py
```

## 实时自动签到

签到程序左侧显示实时摄像头和识别框，右侧显示完整名单：已到为绿色，未到为红色。默认在最近 5 次模型推理中至少 3 次识别为同一人后自动签到，避免单帧误识别。

先准备 UTF-8 编码的 `data/roster.csv`，表头可以是 `姓名` 或 `name`：

```csv
姓名
张三
李四
```

名单中的姓名必须唯一。标注照片统一使用 `姓名_序号.jpg` 格式：

```text
data/labeled/
├── 张三_1.jpg
├── 张三_2.jpg
├── 李四_1.jpg
└── none_1.jpg
```

横线分隔、姓名后直接接数字或哈希文件名无法可靠对应名单，会在签到程序中被忽略并提示。请先将有效照片重命名；`none_序号.jpg` 仍可作为非目标人物样本。

启动签到：

```bash
python attendance_app.py
```

使用 GPU 或其他摄像头：

```bash
python attendance_app.py --device cuda --camera 1
```

常用参数：

```bash
python attendance_app.py \
  --roster data/roster.csv \
  --labeled data/labeled \
  --threshold 1.0 \
  --confirm-hits 3 \
  --confirm-window 5
```

签到状态会实时写入：

```text
data/attendance/
├── current.csv  # 当前名单状态和签到时间
├── events.csv   # 自动签到、人工补签和撤销记录
└── archive/     # 点击“新建签到”后归档的旧记录
```

程序重启会恢复 `current.csv`。右侧选择或双击学生可以人工补签；撤销已签到状态时会要求确认，所有修改都会写入事件日志。“新建签到”会先归档当前记录，再生成一份全员未到的新名单。

清理结果：

```bash
python clean.py --results
```

清理结果和缓存：

```bash
python clean.py --all
```

## Python API

批量识别并导出：

```python
from pathlib import Path
from few_shot_face_classification import detect_and_export

detect_and_export(
    raw_f=Path("data/raw"),
    labeled_f=Path("data/labeled"),
    write_f=Path("data/results"),
    device="cuda",
)
```

默认 `conflict=Conflict.MOVE`，标注图片无效时会移动到 `data/error_data/` 后继续处理；目录不存在时会自动创建，重名时会自动保留两份文件。
如果希望遇到无效标注图片时直接停止且不移动或删除 `data/labeled/` 中的文件，可显式传入 `conflict=Conflict.CRASH`。

批量识别、单张识别和实时识别可以共用同一个 embedding cache。需要预先构建缓存时，可调用：

```python
from pathlib import Path
from few_shot_face_classification import build_embeddings_cache

build_embeddings_cache(
    labeled_folder=Path("data/labeled"),
    cache_file=Path("data/embeddings_cache.pkl"),
    device="cuda",  # 没有 CUDA 环境时使用 "cpu"，或使用 "auto" 自动选择
)
```

### 仅使用向量缓存识别

将可信的 `data/embeddings_cache.pkl` 复制到另一台机器即可，无需复制标注照片。`data/labeled/` 不存在或没有受支持的图片时，批量识别、单张识别、视频和考勤会只读使用缓存中的全部身份。批量识别仍需将待识别图片放入 `data/raw/`，再运行 `python run_classification.py`。如果已有查询向量，可直接比较，无需加载模型权重：

```python
from few_shot_face_classification import FaceMatcher, load_embeddings_cache

paths, vectors = load_embeddings_cache("data/embeddings_cache.pkl")
matcher = FaceMatcher(paths, vectors)  # 每次加载或更新向量库后创建一次
names = matcher.match([query_vector])  # 后续查询复用 matcher，向量需来自同一模型
```

缓存包含敏感的人脸向量，且 pickle 反序列化可执行代码，请只加载可信文件。部署前如曾删除身份，请用完整且最新的标注目录重新建库，否则缓存可能仍包含已删除的身份。有部分本地标注图时，自动模式会按本地目录同步；要忽略本地目录，请使用上面的只读接口。

统计单张或整个文件夹照片中的人数：

```python
from pathlib import Path
from few_shot_face_classification import count_people, count_people_in_folder

print(count_people(Path("data/raw/group1.jpeg")))

counts = count_people_in_folder(Path("data/raw"))
for path, people_count in counts.items():
    print(path, people_count)
```

cache 会按标注图片文件清单、修改时间和文件大小判断是否可复用。删除图片时只在内存中过滤，不会改写 cache；新增或修改图片时只补算对应图片的 embedding，并保留未变化图片的已有 cache。

仅比较向量时无需导入 PyTorch 或 FaceNet。视频、考勤和批量导出会在加载标注后预计算各身份的阈值和中心向量，而不是逐帧重算。

`run_classification.py` 在 CPU 上默认使用一个模型进程、最多 4 个 PyTorch 线程，每批最多提取 8 张人脸的特征。内存紧张时可降低人脸批量；单核机器可固定一个线程：

```bash
FSFC_TORCH_THREADS=1 FSFC_FACE_BATCH_SIZE=4 python3 run_classification.py
```

直接调用库函数时，未指定的 worker 数仍按可用 CPU、cgroup 限额和内存估算。每个进程各自载入模型，内存充足的服务器可手动增加进程数：

```bash
FSFC_NUM_WORKERS=8 FSFC_TORCH_THREADS=1 python3 run_classification.py
```

画框流程会复用首次检测得到的人脸框和 embedding，不再进行二次模型推理。如果不需要输出图片上的人脸框和名字，仍可跳过绘图和图片重编码以进一步提速：

```bash
FSFC_DRAW_BOXES=0 python3 run_classification.py
```

使用 GPU 前需要安装 CUDA 版 PyTorch，并确认当前环境能访问 CUDA：

```bash
python3 -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

如果输出 `False`，请按 PyTorch 官网安装页面选择与你机器匹配的 CUDA 版本重新安装 `torch`、`torchvision` 和 `torchaudio`。例如 CUDA 12.8 的 pip wheel：

```bash
python3 -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

实时识别使用 GPU：

```bash
python video_realtime.py --device cuda
```

识别单张图片：

```python
from pathlib import Path
from few_shot_face_classification import recognise

classes = recognise(
    path=Path("data/raw/example.jpg"),
    labeled_f=Path("data/labeled"),
    cache_file=Path("data/embeddings_cache.pkl"),
    device="cuda",
)
print(classes)
```

添加非目标人物：

```python
from pathlib import Path
from few_shot_face_classification import add_none

add_none(
    path=Path("data/raw/example.jpg"),
    labeled_f=Path("data/labeled"),
)
```

## 常见问题

某些人没有被识别出来：给该人物在 `data/labeled/` 中增加更多不同角度、光照、表情的单人脸照片。

误识别较多：把容易被误识别的人脸加入 `none_*.jpg`，或使用 `add_none()` 从图片中提取非目标人脸。

第一次运行较慢：首次运行会下载预训练模型，之后会使用缓存。
