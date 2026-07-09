import os
import torch

from deep_sort.deep.model import Net

# 创建与 DeepSort 兼容的 checkpoint
def main():
    output_dir = os.path.join(os.path.dirname(__file__), 'deep_sort', 'deep', 'checkpoint')
    os.makedirs(output_dir, exist_ok=True)

    model = Net(reid=True)
    checkpoint = {
        'net_dict': model.state_dict(),
        'acc': 0.0,
        'epoch': 0,
    }

    output_path = os.path.join(output_dir, 'ckpt.t7')
    torch.save(checkpoint, output_path)
    print(f"✅ 模型文件已生成：{output_path}")

if __name__ == '__main__':
    main()
