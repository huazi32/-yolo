#model_ft=


import torch
import torchvision.models as models
import os
import json
import torch.nn as nn
dataset_dir = r"../input/car_data/car_data/train"
import PIL.Image as Image
import torchvision.transforms as transforms
from IPython.display import display
import cv2
from Car_resnet34.detectCar.modelsh import shufflenet_v2_x1_0
class detectCar(object):

    def __init__(self):
        self.classes=self.readclasses()
        self.device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model=models.resnet34()
        #self.model=shufflenet_v2_x1_0()
        #self.model=models.resnet50()
        num_ftrs=self.model.fc.in_features
        self.model.fc = nn.Linear(num_ftrs, 4)
        self.model = self.model.to(self.device)
        #self.model.to(self.device)
        self.model.eval()
        self.model.load_state_dict(torch.load("./resNet34.pth"))
        #self.model.load_state_dict(torch.load(r"D:\Target_project\flask_face_detection-master\flask_face_detection-master\Car_resnet34\detectCar\carClassify.pth"))
        #self.model.load_state_dict(torch.load(r"D:\Target_project\flask_face_detection-master\flask_face_detection-master\model-229.pth"))
        self.loader = transforms.Compose([transforms.Resize((400, 400)),
                                    transforms.ToTensor(),
                                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    #找到文件夹中定义的类别
    def find_classes(self,dir=dataset_dir):
        #print(dataset_dir)
        classes=os.listdir(dir)
        classes.sort()
        class_to_idx={classes[i]:i for i in range(len(classes))}
        return classes,class_to_idx

    def detect(self,img):
        img2=img.copy()
        image = Image.fromarray(cv2.cvtColor(img2,cv2.COLOR_BGR2RGB))
        image = self.loader(image).float()
        image = torch.autograd.Variable(image,requires_grad=True)
        image = image.unsqueeze(0)
        image = image.to(self.device)
        output = self.model(image)
        conf,predicted = torch.max(output.data,1)
        #display(Image.open(dataset_dir+"/Car/00255.jpg"))
        return self.classes[predicted.item()]

    def writeclasses(self):
        classes,c_to_idx=cc.find_classes()
        with open("classes.json","w") as f:
            json.dump(classes,f)

    def readclasses(self):
        with open(r"./Car_resnet34/detectCar/classes.json","r") as f:
            classes=json.load(f)
        return classes

if __name__=='__main__':
    cc=detectCar()
    cc.find_classes()
    cc.writeclasses()
    cc.readclasses()
    # img=cv2.imread("./Car_resnet34/input/car_data/car_data/train/Suv/00099.jpg")
    # cv2.imshow("suv",img)
    # cv2.waitKey(0)

    # if cc.detect(img)=="Suv":
    #     cv2.putText(img,"Suv",(10,30),cv2.FONT_HERSHEY_DUPLEX,2,(0,0,255),1)
    #     cv2.imshow("Suv",img)
    #
    # elif cc.detect(img)=="Bus":
    #     cv2.putText(img,"Bus",(10,30),cv2.FONT_HERSHEY_DUPLEX,2,(0,0,255),1)
    #     cv2.imshow("Bus",img)
    #
    # elif cc.detect(img)=="Person":
    #     cv2.putText(img,"Person",(10,50),cv2.FONT_HERSHEY_DUPLEX,2,(0,0,255),3)
    #     cv2.imshow("Person",img)
    #
    # elif cc.detect(img)=="Trucks":
    #     cv2.putText(img,"Trucks",(10,30),cv2.FONT_HERSHEY_DUPLEX,2,(0,0,255),1)
    #     cv2.imshow("Trucks",img)
    #
    # elif cc.detect(img) == "Car":
    #     cv2.putText(img, "Car", (10, 30), cv2.FONT_HERSHEY_DUPLEX, 2, (0, 0, 255), 1)
    #     cv2.imshow("Car", img)
    #
    # cv2.waitKey(0)


