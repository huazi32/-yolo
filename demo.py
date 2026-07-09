import argparse
from pathlib import Path

import cv2

from processors.plate_recognizer import LicensePlateRecognizer

VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.mpg', '.mpeg', '.webm'}
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}


def is_video_file(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTS


def resolve_output_path(input_path: Path, output_arg: str | None, is_video: bool) -> Path:
    if output_arg:
        output_path = Path(output_arg)
    else:
        suffix = '.mp4' if is_video else '.png'
        output_path = input_path.with_name(f'{input_path.stem}_output{suffix}')

    if is_video and output_path.suffix.lower() not in VIDEO_EXTS:
        output_path = output_path.with_suffix('.mp4')
    if not is_video and output_path.suffix.lower() not in IMAGE_EXTS:
        output_path = output_path.with_suffix('.png')

    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def format_result_text(plate_number: str, confidence: float) -> str:
    if plate_number:
        return f'车牌: {plate_number} 置信度: {confidence:.2f}'
    return '车牌: 未识别'


def annotate_frame(frame, text: str) -> None:
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)


def process_image(image_path: Path, recognizer: LicensePlateRecognizer, output_path: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        print(f'错误: 无法读取图像 {image_path}')
        return

    plate_number, confidence = recognizer.recognize(image)
    result_text = format_result_text(plate_number, confidence)
    print(result_text)

    display_image = image.copy()
    annotate_frame(display_image, result_text)

    if not cv2.imwrite(str(output_path), display_image):
        print(f'错误: 无法写入输出文件 {output_path}')
        return
    print(f'图像结果已保存至 {output_path}')


def process_video(video_path: Path, recognizer: LicensePlateRecognizer, output_path: Path) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f'错误: 无法打开视频 {video_path}')
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') if output_path.suffix.lower() in {'.mp4', '.m4v'} else cv2.VideoWriter_fourcc(*'XVID')
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    if not writer.isOpened():
        print(f'错误: 无法创建视频写入器 {output_path}')
        cap.release()
        return

    frame_index = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        plate_number, confidence = recognizer.recognize(frame)
        result_text = format_result_text(plate_number, confidence)
        annotate_frame(frame, result_text)
        writer.write(frame)
        frame_index += 1

    cap.release()
    writer.release()
    print(f'视频处理完成: {frame_index} 帧已写入 {output_path}')


def main():
    parser = argparse.ArgumentParser(description='车牌识别演示')
    parser.add_argument('--input', type=str, required=True, help='输入图像或视频路径')
    parser.add_argument('--no-gpu', action='store_true', help='不使用GPU，强制CPU模式')
    parser.add_argument('--output', type=str, default=None, help='输出文件路径')
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f'错误: 输入文件不存在 {input_path}')
        return

    is_video = is_video_file(input_path)
    output_path = resolve_output_path(input_path, args.output, is_video)

    recognizer = LicensePlateRecognizer(use_gpu=not args.no_gpu)

    if is_video:
        process_video(input_path, recognizer, output_path)
    else:
        process_image(input_path, recognizer, output_path)


if __name__ == '__main__':
    main()
