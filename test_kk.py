import torch

from nets.yolo4_tiny import YoloBody

model=YoloBody(3,20)

examples=torch.rand(1,3,416,416)
model.load_state_dict(torch.load(r"D:\Target_project\flask_face_detection-master\flask_face_detection-master\mode1.pth"))
torchs=torch.jit.trace(model,examples)
torchs.save("mode1.pt")

# state=torch.load(r"D:\Target_project\flask_face_detection-master\flask_face_detection-master\mode1.pt")
# model.load_state_dict(state['mode1'])
# print(state)

# examples=torch.ones(1,3,128,128)
#
# model=model.eval()
#
# trachj=torch.jit.trace(model,examples)
# output=trachj(examples)
# print(trachj)
#
# trachj.save("new1.pt")