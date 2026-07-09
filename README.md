# 车牌检测与识别系统

这是一个面向视频场景的中文车牌检测与识别项目，结合了 `Flask`、`OpenCV`、`MTCNN`、`DeepSORT` 和 `LPRNet`，支持对视频文件夹进行批量处理，也支持网页预览模式。

## 项目简介

本项目的目标是完成“车牌检测 + 车牌识别 + 结果保存 + 可视化展示”的完整流程，适合课程设计、毕业设计和答辩展示。

当前版本重点做了以下优化：

- 车牌检测流程更稳定，支持检测结果平滑处理
- 车牌识别增加了多帧一致性判断，减少误识别
- 支持视频文件夹批量识别，自动生成结果视频和日志
- 输出画面增加车牌框、识别文本和置信度显示
- 对结果进行去重，避免重复写入 CSV 和图片

## 功能特点

- 支持中文车牌检测与识别
- 支持视频批量处理
- 支持网页预览模式
- 支持本地 OCR 识别
- 支持结果视频输出
- 支持识别日志和 CSV 记录
- 支持轻量跟踪，提升展示效果

## 环境依赖

建议使用 Python 3.10 或 3.11，并安装以下依赖：

```powershell
pip install -r requirements.txt
```

如果你使用的是本地虚拟环境，先激活环境再安装依赖。

## 运行方式

### 1. 批量处理视频文件夹

将视频放入 `static/images/`，然后运行：

```powershell
python .\app.py --mode batch --input-dir ".\static\images" --output-dir ".\output\batch"
```

处理完成后，结果会输出到：

- `output/batch/*_result.mp4`
- `output/batch/*/results.csv`
- `output/batch/*/logs/process.log`
- `output/batch/*/plates/`

### 2. 网页预览模式

启动 Flask 预览服务：

```powershell
python .\app.py --mode serve
```

然后在浏览器打开：

```text
http://127.0.0.1:40/
```

## 配置说明

主要配置文件是 `configs/license_plate.yaml`，其中包含：

- 检测后端选择
- OCR 后端选择
- 帧间隔和处理速度
- 识别置信度阈值
- 多帧一致性参数
- 输出显示参数

如果你想提升答辩展示效果，可以优先调整：

- `frame_skip`
- `max_proc_width`
- `ocr_interval`
- `ocr_consensus_frames`
- `ocr_min_confidence`
- `max_visible_plates`

## 目录结构

```text
D:\Traffic
├── app.py
├── camera.py
├── video_processor.py
├── detector.py
├── license_processor.py
├── result_logger.py
├── simple_tracker.py
├── overlay_utils.py
├── configs/
├── processors/
├── deep_sort/
├── Licensee/
├── templates/
└── static/
```

## 结果说明

批量处理后会自动生成：

- 带识别结果的视频
- 每一帧的识别日志
- 车牌裁剪图
- CSV 格式结果文件

这些结果适合直接用于演示和答辩展示。

## 注意事项

- 仓库中已经尽量排除了虚拟环境、输出视频和临时文件，便于上传 GitHub。
- 如果你的本地样例视频不在 `static/images/`，需要手动放入后再运行批处理。
- 当前识别效果和视频清晰度、车牌大小、拍摄角度有很大关系，清晰视频的展示效果会更好。
- 如果你想进一步提升答辩效果，建议使用清晰的正面车流视频作为演示素材。

## 适合答辩展示的亮点

- 车牌检测和识别流程完整
- 支持视频批处理，展示效果直观
- 支持结果保存和可追溯日志
- 使用多帧一致性减少误识别
- 支持本地运行，不依赖云端服务

## 许可与说明

本项目用于学习、研究和课程/毕业设计展示。如果你要继续扩展，可以在当前基础上加入更强的检测模型、车牌角度矫正和更高精度的识别模型。
