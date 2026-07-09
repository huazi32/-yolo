import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont
from collections import deque
import time
import torch
import os
import json
from Car_resnet34.detectCar.modelsh import shufflenet_v2_x1_0
from Car_resnet34.detectCar.demo import *
from Car_resnet34.detectCar.test import *
import torchvision.models as models
import math
palette = (2 ** 11 - 1, 2 ** 15 - 1, 2 ** 20 - 1)
pts=[deque(maxlen=30)for _ in range(99999)]
dist = {}
v_dist = {}

###排队
stop_car_list0, stop_car_list1, stop_car_list2 = [], [], []
id_num1, id_num2, id_num3 = [], [], []
x11, x22, y11, y22 = 0, 0, 0, 0
x01, x02, y01, y02 = 0, 0, 0, 0
x31, x32, y31, y32 = 0, 0, 0, 0
frame_number = 0
top_left_point = []
stop_car_list = []
box_dict = {}
old_time = {}
final_time = {}
motor_vehicle = {}
id_speed = []
bbox_list = []
stop_car_juxing0, stop_car_juxing1, stop_car_juxing2 = [], [], []
id_cell = []
car_messages = []


def compute_color_for_labels(label):
    """
    Simple function that adds fixed color depending on the class
    """
    color = [int((p * (label ** 2 - label + 1)) % 255) for p in palette]
    return tuple(color)

def Lane_Divide(point1, point2, y_car, xxx, yyy):
    k = (point1[3] - point1[1]) / (point1[2] - point1[0])
    b = k * point1[2] - point1[3]
    x1 = (y_car - b) / k
    k = (point2[3] - point2[1]) / (point2[2] - point2[0])
    b = k * point2[2] - point2[3]
    x2 = (y_car - b) / k
    return [int(x1) - xxx, int(y_car), int(x2) - yyy, int(y_car)]

# def Lane_Divide0(point1, point2, y_car):
#     k = (point1[3] - point1[1]) / (point1[2] - point1[0])
#     b = k * point1[2] - point1[3]
#     x1 = (y_car - b) / k
#     k = (point2[3] - point2[1]) / (point2[2] - point2[0])
#     b = k * point2[2] - point2[3]
#     x2 = (y_car - b) / k
#     return [int(x1), int(y_car), int(x2), int(y_car)]
#
# def Lane_Divide2(point1, point2, y_car):
#     k = (point1[3] - point1[1]) / (point1[2] - point1[0])
#     b = k * point1[2] - point1[3]
#     x1 = (y_car - b) / k
#     k = (point2[3] - point2[1]) / (point2[2] - point2[0])
#     b = k * point2[2] - point2[3]
#     x2 = (y_car - b) / k
#     return [int(x1) - 150, int(y_car), int(x2) - 200, int(y_car)]

def traffic_flow(img, pts, id, id_num, num1, contours, box, point1, point2, lane, xxx,yyy,bboxes=None, stop_car_list=None,
                 stop_car_juxing=None):
    global top_left_point, old_time, final_time, box_dict, car_messages
    for j in range(1, len(pts[id])):
        if pts[id][j - 1] is None or pts[id][j] is None:
            continue
        dist = cv2.pointPolygonTest(contours, pts[id][j][:2], True)
        if dist > 0:

            # **********************************排队长度****************************************
            if (pts[id][j - 2][1] == pts[id][j][1] and pts[id][j][1] == pts[id][j - 1][1]):
                if id in stop_car_list:
                    cv2.putText(img, str(8 * len(stop_car_list))+"m",
                                (int(stop_car_juxing[0] + stop_car_juxing[2] / 2), int(stop_car_juxing[1])),
                                cv2.FONT_HERSHEY_SIMPLEX, 3, [36, 43, 236], 5)
                    contours = np.array([[[point1[2], point1[3]], [stop_car_juxing[0], stop_car_juxing[1]],
                                          [stop_car_juxing[2], stop_car_juxing[3]], [point2[2], point2[3]]]])

                    #cv2.drawContours(img, contours, -1, (255, 192, 203), cv2.FILLED)
                    new_img = np.zeros(img.shape, np.uint8)
                    cv2.drawContours(new_img, contours, -1, (50, 0, 10),cv2.FILLED)
                    cv2.add(img, new_img, img)
                    cv2.drawContours(img, contours, -1, (200, 0, 40), 3)
                    # if (pts[stop_car_list[0]][j][1] > img.shape[0] - 100 and pts[stop_car_list[0]][j - 2][1] <
                    #         img.shape[0] - 100):
                    #     stop_car_list = []
                else:
                    stop_car_list.append(id)
                    top_left_point.append([pts[id][j][1]])
                    stop_car_juxing = Lane_Divide(point1, point2, box_dict[id][1], xxx, yyy)

    return num1, img, stop_car_juxing, stop_car_list


# def draw_boxes(img, bbox, identities=None, carSpeed={},offset=(0,0),id_num=None,cound=None):
#     for i,box in enumerate(bbox):
#         x1,y1,x2,y2 = [int(i) for i in box]
#         id = int(identities[i]) if identities is not None else 0
#         color = compute_color_for_labels(id)
#         label = 'ID: %d, SPEED: %d KM/h'%(id,carSpeed.get(id,0))
#         #print(label)
#         t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_PLAIN, 2 , 2)[0]
#         cv2.rectangle(img,(x1, y1),(x2,y2),color,3)
#         cv2.rectangle(img,(x1, y1),(x1+t_size[0]+3,y1+t_size[1]+4), color,-1)
#         cv2.putText(img,label,(x1,y1+t_size[1]+4), cv2.FONT_HERSHEY_PLAIN, 2, [255,255,255], 2)
#
#         center = ((round((x1 + x2) / 2), round((y1 + y2) / 2)))
#         pts[id].append(center)
#         #cound = 0
#         # cv2.putText(img, "cound:" + str(cound), (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0))
#         for j in range(1, len(pts[id])):
#             if pts[id][j - 1] is None or pts[id][j] is None:
#                 continue
#             thickness = int(np.sqrt(64 / float(j + 1)) * 2)
#             #追踪线
#             #cv2.line(img, (pts[id][j - 1]), (pts[id][j]), color, thickness)
#             # 计数
#             if pts[id][j - 2][1] < img.shape[0] // 2 and pts[id][j][1] > img.shape[0] // 2:
#                 if id in id_num:
#                     continue
#                 else:
#                     #print('1111111111111111111111111111111111111',cound)
#                     cound += 1
#                     #print('2222222222222222222222222222222222222',cound)
#                     id_num.append(id)
#                     #cv2.putText(img, "cound:" + str(cound), (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0))
#
#     print("cound:", cound)
#     return img,cound

from torchvision.models import resnet34
def draw_boxes(img, bbox, identities=None, carSpeed={},offset=(0,0),id_num=0,cound=None,fps=0,first=True,num1=None,num2=None,num3=None,bboxes=None):
    #排队
    ###################################
    global x11, x22, y11, y22, box_dict, x01, x02, y01, y02, x31, y31, x32, y32, id_num1, id_num2, id_num3, car_messages
    global frame_number,stop_car_juxing0, stop_car_juxing1, stop_car_juxing2, stop_car_list0, stop_car_list1, stop_car_list2
    frame_number += 1
    car_messages = []
    point0 = [2, 1020, 1, 1536]
    point1 = [560, 1020, 850, 1536]
    point2 = [1150, 970, 1880, 1536]
    point3 = [1680, 900, 2045, 1080]

    #cv2.rectangle(img, (0, img.shape[0] // 2 - 50), (img.shape[1], img.shape[0]), (255, 204, 204), 8)
    if len(bbox) > 0 and first == True:
        x11, y11, x22, y22 = Lane_Divide(point1, point2, bbox[0][3], 0, 180)
        x01, y01, x02, y02 = Lane_Divide(point0, point1, bbox[0][3], 100, 0)
        x31, y31, x32, y32 = Lane_Divide(point2, point3, bbox[0][3], 150, 200)
        first = False
    contours = np.array([[[point1[2], point1[3]], [x11, y11], [x22, y22], [point2[2], point2[3]]]])
    contours0 = np.array([[[point0[2], point0[3]], [x01, y01], [x02, y02], [point1[2], point1[3]]]])
    contours2 = np.array([[[point2[2], point2[3]], [x31, y31], [x32, y32], [point3[2], point3[3]]]])

    cv2.drawContours(img, contours, -1, (0, 0, 255), 3)
    cv2.drawContours(img, contours0, -1, (0, 255, 0), 3)
    cv2.drawContours(img, contours2, -1, (255, 0, 0), 3)



    for i,box in enumerate(bbox):
        x1,y1,x2,y2 = [int(i) for i in box]
        id = int(identities[i]) if identities is not None else 0
        if str(id) not in dist:
            dist[str(id)] = []
        color = compute_color_for_labels(id)
        center = ((round((x1 + x2) / 2), round((y1 + y2) / 2)))
        cv2.circle(img, center, 2, (0, 0, 255))
        pts[id].append(center)

        # 排队****************
        ###################################################################################################
        box_dict[id] = box
        # cv2.circle(img, (round((x1 + x2) / 2), round((y1 + y2) / 2)), 1, color, 5)

        num2, img, stop_car_juxing1, stop_car_list1 = traffic_flow(img, pts, id, id_num2, num2, contours, box,
                                                                   point1,
                                                                   point2, lane=2, bboxes=bboxes,
                                                                   stop_car_juxing=stop_car_juxing1,
                                                                   stop_car_list=stop_car_list1, xxx=0, yyy=180)
        num1, img, stop_car_juxing0, stop_car_list0 = traffic_flow(img, pts, id, id_num1, num1, contours0, box,
                                                                   point0,
                                                                   point1, lane=1, bboxes=bboxes,
                                                                   stop_car_juxing=stop_car_juxing0,
                                                                   stop_car_list=stop_car_list0, xxx=0, yyy=0)
        num3, img, stop_car_juxing2, stop_car_list2 = traffic_flow(img, pts, id, id_num3, num3, contours2, box,
                                                                   point2,
                                                                   point3, lane=3, bboxes=bboxes,
                                                                   stop_car_juxing=stop_car_juxing2,
                                                                   stop_car_list=stop_car_list2, xxx=200,
                                                                   yyy=200)

        #####################################################################################################
        #label = 'ID: %d, SPEED: %d KM/h'%(id,carSpeed.get(id,0))
        #print(label)

        # #分类信息#######################################
        # roi_img = cv2.getRectSubPix(img, (y2 - y1, x2 - x1), ((x1 + x2) // 2, (y1 + y2) // 2))
        # #cv2.imshow("01",roi_img)
        # cc = detectCar()
        # cc.detect(roi_img)
        # #classes_id = class_indict[predicted.item()]
        # classes_id = cc.detect(roi_img)
        # ###############################################
        #
        #
        # #print("11111111111",classes_id)
        # label = 'vehicle model: %s,ID: %d, SPEED: %d KM/h' % (str(classes_id),id,carSpeed.get(id,0))
        # t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_PLAIN, 2 , 2)[0]
        # cv2.rectangle(img,(x1, y1),(x2,y2),color,3)
        # cv2.rectangle(img,(x1, y1),(x1+t_size[0]+3,y1+t_size[1]+4), color,-1)
        # cv2.putText(img,label,(x1,y1+t_size[1]+4), cv2.FONT_HERSHEY_PLAIN, 2, [255,255,255], 2)
        #
        # center = ((round((x1 + x2) / 2), round((y1 + y2) / 2)))
        # cv2.circle(img,center,2,(0,0,255))
        # pts[id].append(center)
        #
        # #排队****************
        # ###################################################################################################
        # box_dict[id] = box
        # #cv2.circle(img, (round((x1 + x2) / 2), round((y1 + y2) / 2)), 1, color, 5)
        #
        # num2, img, stop_car_juxing1, stop_car_list1 = traffic_flow(img, pts, id, id_num2, num2, contours, box, point1,
        #                                                            point2, lane=2, bboxes=bboxes,
        #                                                            stop_car_juxing=stop_car_juxing1,
        #                                                            stop_car_list=stop_car_list1,xxx=0,yyy=180)
        # num1, img, stop_car_juxing0, stop_car_list0 = traffic_flow(img, pts, id, id_num1, num1, contours0, box, point0,
        #                                                            point1, lane=1, bboxes=bboxes,
        #                                                            stop_car_juxing=stop_car_juxing0,
        #                                                            stop_car_list=stop_car_list0,xxx=0,yyy=0)
        # num3, img, stop_car_juxing2, stop_car_list2 = traffic_flow(img, pts, id, id_num3, num3, contours2, box, point2,
        #                                                            point3, lane=3, bboxes=bboxes,
        #                                                            stop_car_juxing=stop_car_juxing2,
        #                                                            stop_car_list=stop_car_list2,xxx=200,yyy=200)
        # #####################################################################################################

        #############################################计数#######################################################
        #cound = 0
        # cv2.putText(img, "cound:" + str(cound), (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0))
        for j in range(1, len(pts[id])):
            if pts[id][j - 1] is None or pts[id][j] is None:
                continue

            # 追踪线
            thickness = int(np.sqrt(64 / float(j + 1)) * 2)
            #cv2.line(img, (pts[id][j - 1]), (pts[id][j]), color, thickness)

            # 计数
            cv2.rectangle(img, (30, img.shape[0] // 2-50), (img.shape[1]-30, img.shape[0]), (175,60,192), 8)
            #cv2.line(img, (0, img.shape[0] // 2+100), (img.shape[1], img.shape[0] // 2+100), (0, 255, 0), 3)

            if pts[id][j - 2][1] < img.shape[0] // 2 and pts[id][j][1] > img.shape[0] // 2:
                #############################################################################

                # 分类信息#######################################
                roi_img = cv2.getRectSubPix(img, (y2 - y1, x2 - x1), ((x1 + x2) // 2, (y1 + y2) // 2))
                # cv2.imshow("01",roi_img)
                cc = detectCar()
                cc.detect(roi_img)
                # classes_id = class_indict[predicted.item()]
                classes_id = cc.detect(roi_img)
                ###############################################

                print("11111111111",classes_id)
                # label = 'vehicle model: %s,ID: %d, SPEED: %d KM/h' % (str(classes_id), id, carSpeed.get(id, 0))
                # t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_PLAIN, 2, 2)[0]
                # cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                #
                # cv2.rectangle(img, (x1, y1), (x1 + t_size[0] + 3, y1 + t_size[1] + 4), color, -1)
                # cv2.putText(img, label, (x1, y1 + t_size[1] + 4), cv2.FONT_HERSHEY_PLAIN, 3, [255, 255, 255], 3)

                label = 'ID: %d' % (id)
                label1 = 'vehicle model: %s' % (str(classes_id))
                label2 = 'SPEED: %d KM/h' % (carSpeed.get(id, 0))
                t_size = cv2.getTextSize(label1, cv2.FONT_HERSHEY_PLAIN, 2, 2)[0]
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)

                #cv2.rectangle(img, (x1, y1), (x1 + 500, y1 + t_size[1] - 180), color, -1)
                cv2.putText(img, label, (x1, y1 + t_size[1]-120), cv2.FONT_HERSHEY_PLAIN, 3, [255, 255, 255], 3)
                cv2.putText(img, label1, (x1, y1 + t_size[1]-80), cv2.FONT_HERSHEY_PLAIN, 3, [255, 255, 255], 3)
                cv2.putText(img, label2, (x1, y1 + t_size[1]-40), cv2.FONT_HERSHEY_PLAIN, 3, [255, 255, 255], 3)




                #######################################################################

                if id in id_num:
                    continue
                else:
                    #print('1111111111111111111111111111111111111',cound)
                    cound += 1
                    #print('2222222222222222222222222222222222222',cound)
                    id_num.append(id)
            ###############################速度计算####################################
            # if (id not in id_speed) and (
            #         pts[id][j][1] > img.shape[1] // 2 - 600) and (id not in list(old_time.keys())):
            #     old_time[id] = frame_number
            #     id_speed.append(id)
            #     id_cell.append(id)
            #     print('5555555555555555555555555555555555555555555555555555555555555',old_time)
            # elif (id in id_speed) and (
            #         pts[id][j][1] > img.shape[1] // 2 - 300):
            #     final_time[id] = (frame_number - old_time[id]) / 5
            #     id_speed.remove(id)
            #     print('6666666666666666666666666666666666666666666666666666666666', final_time)
            # if (pts[id][j - 2][1] < img.shape[1] // 2 + 300 and pts[id][j][1] > img.shape[1] // 2 + 300) and (
            #         id in id_cell):
            #     del final_time[id]
            #     id_cell.remove(id)
            #
            #         # cv2.putText(img, 'speed:' + str(60 / final_time[id]).split('.')[0] + '.' +
            #         #             str(80 / final_time[id]).split('.')[1][:2] + 'KM/H',
            #         #             (int(box[0] + (box[2] - box[0])), int(box[1] + 20)),
            #         #             cv2.FONT_HERSHEY_PLAIN, 3, [0, 0, 255], 3)

                ###################################################################

                    #cv2.putText(img, "cound:" + str(cound), (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0))

                # image = temp.copy()
                # s = math.sqrt(pow((pts[id][j - 1][1]-pts[id][j][1]),2))/40
                # v = s*24
                # print(np.round(v))
                # image = temp.copy()
                # s = math.sqrt(pow((pts[id][j - 1][1] - pts[id][j][1]), 2)) / 40
                # v = (s * 24) * 3.6
                # print(np.round(v))
                # cv2.putText(, )
        # dist[str(id)].append(center[1])
        # print("123", dist)
        # stop_car_list.append(id)
        # if id in stop_car_list:

        # print("许久一大哥",final_time)
        # v = 60 / final_time[id]
        # print("###############", v)
        # print("id",str(id))
        # print("dist",dist)
        # print("id_dist",dist[str(id)])
        # print("1",center[1])

        #v = 60 / final_time[id]
        # print(v)
        # print("hhhhhhhhhhasdfasdfasdfasdf", id)
        #v = int(abs(600 * 0.008 / (1 / fps * 4) * 3.6))

        #+ '.' +str(80 / final_time[id]).split('.')[1][:2]


        #sum = len(dist[str(id)])
    #     if sum % 4 == 0:
    #         v = int(abs(dist[str(id)][-1] - dist[str(id)][sum - 4]) * 0.008 / (1 / fps * 4) * 3.6)
    #         print("1",dist[str(id)][-1])
    #         print("8",dist[str(id)][sum-4])
    #         v_dist[str(id)] = v
    # print("cound:", cound)
    return img,cound,first



# def pil_draw_box(im,bbox,identities=None,carSpeed={},carLicence={},carLabel={},carDirection={},font=""):
#     # 1.读取图片
#     #im = Image.open(img_path)
#     # 2.获取边框坐标
#     # 边框格式　bbox = [xl, yl, xr, yr]
#     label1=""
#     img=Image.fromarray(im)
#     draw = ImageDraw.Draw(img)
#     for i,bbox1 in enumerate(bbox):
#         #bbox1=bbox[i]
#         id = int(identities[i]) if identities is not None else 0
#         label1 = 'ID: %d, SPEED: %d KM/h '%(id,carSpeed.get(id,0))
#
#         label1+=(carLicence.get(id,'')+' '+carDirection.get(id,''))
#         label_size1 = draw.textsize(label1, font)
#         text_origin1 = np.array([bbox1[0], bbox1[1]])
#         labelList=carLabel[id].split()
#         carlabel0=labelList[0]
#         carlabel1=labelList[1]
#         carlabel2=labelList[2]
#         carlabel_size0 = draw.textsize(carlabel0, font)
#         carlabel_size1 = draw.textsize(carlabel1, font)
#         carlabel_size2 = draw.textsize(carlabel2, font)
#         cartext_origin0 = np.array([bbox1[2], bbox1[1]+carlabel_size0[1]])
#         cartext_origin1 = np.array([bbox1[2], bbox1[1]+2*carlabel_size0[1]])
#         cartext_origin2 = np.array([bbox1[2], bbox1[1]+3*carlabel_size1[1]])
#         # 绘制矩形框，加入label文本
#         draw.rectangle([bbox1[0], bbox1[1], bbox1[2], bbox1[3]],outline='red',width=2)
#         draw.rectangle([tuple(text_origin1), tuple(text_origin1 + label_size1)], fill='red')
#         draw.rectangle([tuple(cartext_origin0), tuple(cartext_origin0 + carlabel_size0)], fill='red')
#         draw.rectangle([tuple(cartext_origin1), tuple(cartext_origin1 + carlabel_size1)], fill='red')
#         draw.rectangle([tuple(cartext_origin2), tuple(cartext_origin2 + carlabel_size2)], fill='red')
#
#
#         draw.text(text_origin1, str(label1), fill=(255, 255, 255), font=font)
#         draw.text(cartext_origin0, str(carlabel0), fill=(255, 255, 255), font=font)
#         draw.text(cartext_origin1, str(carlabel1), fill=(255, 255, 255), font=font)
#         draw.text(cartext_origin2, str(carlabel2), fill=(255, 255, 255), font=font)
#
#         # 计数
#     del draw
#
#     #im.save("PIL_img.jpg")
#     imgg=np.asarray(img)
#     return imgg
#
# def pil_draw_box_2(im,bbox1,label,font=""):
#     # 1.读取图片
#     #im = Image.open(img_path)
#
#     # 2.获取边框坐标
#     # 边框格式　bbox = [xl, yl, xr, yr]
#     img=Image.fromarray(im)
#     draw = ImageDraw.Draw(img)
#     text_origin1 = np.array([bbox1[0], bbox1[1]])
#     carlabel0=label
#     carlabel_size0 = draw.textsize(carlabel0, font)
#     cartext_origin0 = np.array([bbox1[0], bbox1[1]+carlabel_size0[1]])
#     # 绘制矩形框，加入label文本
#     draw.rectangle([bbox1[0], bbox1[1], bbox1[2], bbox1[3]],outline='blue',width=2)
#     draw.rectangle([tuple(cartext_origin0), tuple(cartext_origin0 + carlabel_size0)], fill='blue')
#     draw.text(cartext_origin0, str(carlabel0), fill=(255, 255, 255), font=font)
#     del draw
#
#     #im.save("PIL_img.jpg")
#     imgg=np.asarray(img)
#     return imgg

if __name__ == '__main__':
    for i in range(82):
        print(compute_color_for_labels(i))
