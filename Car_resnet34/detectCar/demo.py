import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
from Car_resnet34.detectCar.modelsh import shufflenet_v2_x1_0
#from Car_resnet34.detectCar.modelsh import shufflenet_v2_x1_0
import time
import os
import PIL.Image as Image
from IPython.display import display
#from efficientnet.model import EfficientNet
#from Evaluation.map_eval_pil import compute_map

# def make_labels_and_compute_map(infos, classes, input_dir, save_err_miss=False):
#     out_lines,gt_lines = [],[]
#     out_path = 'Evaluation/out.txt'
#     gt_path = 'Evaluation/true.txt'
#     foutw = open(out_path, 'w')
#     fgtw = open(gt_path, 'w')
#     for info in infos:
#         out, gt, shapes = info
#         for i, images in enumerate(out):
#             for box in images:
#                 bbx = [box[0]*shapes[i][1], box[1]*shapes[i][0], box[2]*shapes[i][1], box[3]*shapes[i][0]]
#                 bbx = str(bbx)
#                 cls = classes[int(box[6])]
#                 prob = str(box[4])
#                 img_name = os.path.split(shapes[i][2])[-1]
#                 line = '\t'.join([img_name, 'Out:', cls, prob, bbx])+'\n'
#                 out_lines.append(line)
#
#         for i, images in enumerate(gt):
#             for box in images:
#                 bbx = str(box.tolist()[0:4])
#                 cls = classes[int(box[4])]
#                 img_name = os.path.split(shapes[i][2])[-1]
#                 line = '\t'.join([img_name, 'Out:', cls, '1.0', bbx])+'\n'
#                 gt_lines.append(line)
#
#     foutw.writelines(out_lines)
#     fgtw.writelines(gt_lines)
#     foutw.close()
#     fgtw.close()
#
#     args = EasyDict()
#     args.annotation_file = 'Evaluation/true.txt'
#     args.detection_file = 'Evaluation/out.txt'
#     args.detect_subclass = False
#     args.confidence = 0.2
#     args.iou = 0.3
#     args.record_mistake = True
#     args.draw_full_img = save_err_miss
#     args.draw_cut_box = False
#     args.input_dir = input_dir
#     args.out_dir = 'out_dir'
#     Map = compute_map(args)
#     print(Map)
#     return Map



def train_model(model, criterion, optimizer, scheduler, n_epochs = 5):
    losses = []
    accuracies = []
    test_accuracies = []
    # set the model to train mode initially
    model.train()
    for epoch in range(n_epochs):
        since = time.time()
        running_loss = 0.0
        running_correct = 0.0
        for i, data in enumerate(trainloader, 0):

            # get the inputs and assign them to cuda
            inputs, labels = data
            #inputs = inputs.to(device).half() # uncomment for half precision model
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            
            # forward + backward + optimize
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            # calculate the loss/acc later
            running_loss += loss.item()
            running_correct += (labels==predicted).sum().item()
            epoch_acc = torch.mean(torch.eq(torch.argmax(outputs, dim=1), labels).float()).item()

        epoch_duration = time.time()-since
        epoch_loss = running_loss/len(trainloader)
        #epoch_acc = 100/32*running_correct/len(trainloader)
        print("Epoch %s, duration: %d s, loss: %.4f, acc: %.4f" % (epoch+1, epoch_duration, epoch_loss, epoch_acc))
        
        losses.append(epoch_loss)
        accuracies.append(epoch_acc)
        
        # switch the model to eval mode to evaluate on test data
        model.eval()
        test_acc = eval_model(model)
        test_accuracies.append(test_acc)
        
        # re-set the model to train mode after validating
        model.train()
        scheduler.step(test_acc)
        since = time.time()
    print('Finished Training')
    return model, losses, accuracies, test_accuracies


def eval_model(model):
    correct = 0.0
    total = 0.0
    with torch.no_grad():
        for i, data in enumerate(testloader, 0):
            images, labels = data
            #images = images.to(device).half() # uncomment for half precision model
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model_ft(images)
            _, predicted = torch.max(outputs.data, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    test_acc = 100.0 * correct / total
    print('Accuracy of the network on the test images: %d %%' % (
        test_acc))
    return test_acc


if __name__=='__main__':

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(device)
    print(torch.cuda.get_device_name(device))

    dataset_dir = "../input/car_data/car_data/"

    train_tfms = transforms.Compose([transforms.Resize((400, 400)),
                                     transforms.CenterCrop(224),
                                    transforms.RandomHorizontalFlip(p=0.5),
                                     transforms.RandomVerticalFlip(p=0.5),
                                     transforms.ColorJitter(brightness=0.2, contrast=0.1, saturation=0.1, hue=0.1),
                                    transforms.RandomRotation(15),
                                    transforms.ToTensor(),
                                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    test_tfms = transforms.Compose([transforms.Resize((400, 400)),
                                    transforms.CenterCrop(224),
                                    transforms.ToTensor(),
                                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    dataset = torchvision.datasets.ImageFolder(root=dataset_dir+"train", transform = train_tfms)
    trainloader = torch.utils.data.DataLoader(dataset, batch_size = 16, shuffle=True, num_workers = 2)

    dataset2 = torchvision.datasets.ImageFolder(root=dataset_dir+"test", transform = test_tfms)
    testloader = torch.utils.data.DataLoader(dataset2, batch_size = 16, shuffle=False, num_workers = 2)


    #model_ft = models.resnet50(pretrained=True)
    #model_ft = models.resnet34(pretrained=True)
    #model_ft = shufflenet_v2_x1_0()
    #model_ft = EfficientNet()
    #model_ft = models.shufflenet_v2_x1_0(pretrained=True)
    model_ft = models.resnet34(pretrained=True)
    num_ftrs = model_ft.fc.in_features
    model_ft.fc = nn.Linear(num_ftrs, 4)
    model_ft = model_ft.to(device)
    criterion = nn.CrossEntropyLoss()



    optimizer = optim.Adam(model_ft.parameters(), lr=0.01)

    lrscheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, threshold = 0.9)

    model_ft, training_losses, training_accs, test_accs = train_model(model_ft, criterion, optimizer, lrscheduler, n_epochs=3)


    # plot the stats

    f, axarr = plt.subplots(2,2, figsize = (12, 8))
    axarr[0, 0].plot(training_losses)
    axarr[0, 0].set_title("Training loss")
    axarr[0, 1].plot(training_accs)
    axarr[0, 1].set_title("Training acc")
    axarr[1, 0].plot(test_accs)
    axarr[1, 0].set_title("Test acc")

    torch.save(model_ft.state_dict(),"carClassify.pth")
    plt.show()

