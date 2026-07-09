# 车牌检测与识别系统

这是一个面向视频场景的中文车牌检测与识别项目，支持批量处理视频文件夹、网页预览和结果导出，适合课程设计、毕业设计和答辩展示。

## 项目亮点

- 支持中文车牌检测与识别
- 支持视频文件夹批量处理
- 支持网页预览模式
- 支持本地 OCR 识别，不依赖云端服务
- 支持多帧一致性判断，减少误识别
- 支持结果视频、CSV 和日志输出
- 支持轻量跟踪，提升展示稳定性

## 快速开始

安装依赖：

```powershell
pip install -r requirements.txt
```

批量处理视频文件夹：

```powershell
python .\app.py --mode batch --input-dir ".\static\images" --output-dir ".\output\batch"
```

启动网页预览：

```powershell
python .\app.py --mode serve
```

浏览器访问：

```text
http://127.0.0.1:40/
```

## 项目文档

如果你想查看更完整的项目说明、架构设计、配置解释和答辩讲稿建议，请阅读：

- [详细项目文档](docs/项目文档.md)
- [车牌检测升级说明](docs/plate_detection_upgrade.md)

## 目录概览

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

## 运行结果

批量处理后会在 `output/` 下生成：

- 结果视频
- `results.csv`
- `process.log`
- 车牌裁剪图

## 说明

- 当前配置默认优先使用本地 LPRNet OCR。
- 检测后端会根据配置和权重文件自动选择，缺少现代模型时会回退到内置 MTCNN。
- 仓库已尽量排除虚拟环境、输出视频和临时文件，便于 GitHub 上传。
