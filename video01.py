# -*- coding: utf-8 -*-

###相关头文件
from flask import Flask,render_template,request,redirect,url_for,make_response,jsonify, Response
from werkzeug.utils import secure_filename
import os,cv2,time
from datetime import timedelta
from base_camera import BaseCamera
from PIL import Image
from yolo import YOLO###目标检测包
import numpy as np
import sys
from collections import deque
pts=[deque(maxlen=30)for _ in range(99999)]
sys.path.append('./LPRNet')##车牌的文字识别路径
sys.path.append('./MTCNN')###车牌的检测路径
from Licensee.main import *
from Licensee.LPRNet.LPRNet_Test import *
from Licensee.MTCNN import *
from Licensee.MTCNN.MTCNN import create_mtcnn_net
import argparse
import torch
from detector import *

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")###选择gpu和cpu
yolo=YOLO()####目标检测对象的建立
img_size=[100,100]
last_frame=None
video_alive=False
upload_path=''
#设置允许的文件格式
ALLOWED_EXTENSIONS = {'png', 'jpg', 'JPG', 'PNG', 'bmp','mp4','ts','mkv'}

def gen():
    i=1
    while i<10:
        yield (b'--frame\r\n'
            b'Content-Type: text/plain\r\n\r\n'+str(i)+b'\r\n')
        i+=1

####速度计算函数
def calculateSpeed(fps,location1, location2, cnt, flag=0):

    x11, y11, x12, y12 = location1
    x21, y21, x22, y22 = location2

    w1 = x12 - x11
    h1 = y12 - y11
    w2 = x22 - x21
    h2 = y22 - y21

    cx1, cy1 = x11 + w1 / 2, y11 + h1 / 2
    cx2, cy2 = x21 + w2 / 2, y21 + h2 / 2
    dis = math.sqrt(pow(abs(cx2 - cx1), 2) + pow(abs(cy2 - cy1), 2))
    h = (h1 + h2) / 2
    w = (w1 + w2) / 2
    if w1 / h1 >= 2 or w2 / h2 >= 2 or flag == 1:
        dpix = 1.8 / h
        dis = dis * dpix
        v = dis * 3.6 / cnt * fps
        return v

    dpix = 7.6 / w
    dis = dis * dpix
    v = dis * 3.6 / cnt * (fps*7)
    return v

contours=np.array([[[550,250], [2000,720], [3000,400], [880,80]]])

###获取每一帧的图像数据
def get_frame(upload_path):
    camera_port=0
    ramp_frames=100
    #camera=cv2.VideoCapture(camera_port) #this makes a web cam object
    #camera = cv2.VideoCapture('E:/lixueqian/2019/new_method/video_streaming_with_flask_example-master/problem.ts')
    #camera = cv2.VideoCapture(r'E:\lixueqian\openCV\ship.mp4')

    args1 = parse_args()
    vv=VideoTracker(args1, video_path=upload_path)
    # ret=vv.ret
    vdo=vv.vdo
    argss=vv.args
    ret,f=vdo.read()
    detector=vv.detector
    deepsort=vv.deepsort
    writer=vv.writer
    save_results_path=vv.save_results_path
    logger=vv.logger
    first=True
    results = []
    id_num = []
    cound = 0
    idx_frame = vv.idx_frame
    # size = (int(camera.get(cv2.CAP_PROP_FRAME_WIDTH) / 2), int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT) / 2))
    fps = vv.fps

    ###测速####
    carLocation1=vv.carLocation1
    inCar=vv.inCar = set()
    outCar=vv.outCar = set()
    carLocation2=vv.carLocation2 = {}
    carSpeed=vv.carSpeed = {}
    carPre=vv.carPre = {}
    virtureLine=vv.virtureLine = [[0, 0], [0, 0]]
    carSpeed=vv.carSpeed

    ####抓取视频帧
    while vdo.grab():

        idx_frame += 1
        if idx_frame % argss.frame_interval:
            continue

        start = time.time()
        ref, ori_im = vdo.retrieve()
        ori_02=ori_im.copy()
        cv2.drawContours(ori_02,contours,-1,(0,0,255),thickness=-1)
        if ref is True:
            t1 = time.time()
            # im = cv2.resize(im, (0, 0), fx=args.scale, fy=args.scale, interpolation=cv2.INTER_CUBIC)
 ##########车牌的检测
            bboxes = create_mtcnn_net(ori_im, args.mini_lp, device,
                                      p_model_path=r'./Licensee/MTCNN/weights/pnet_Weights',
                                      o_model_path=r'./Licensee/MTCNN/weights/onet_Weights')



            virtureLine = [0, int(ori_im.shape[0] / 2), int(ori_im.shape[1]), int(ori_im.shape[0] / 2)]
            fps = (fps + (1. / (time.time() - t1))) / 2
            print("fps= %.2f" % (fps))
            ori_im = cv2.putText(ori_im, "fps= %.2f" % (fps), (70, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 5)

            im = cv2.cvtColor(ori_im, cv2.COLOR_BGR2RGB)
            im02=cv2.cvtColor(ori_02,cv2.COLOR_BGR2RGB)
            # ----- do detection
            frame = Image.fromarray(np.uint8(im))
            frame1 = Image.fromarray(np.uint8(im02))
            # print(yolo.detect_image(frame))
            # if yolo.detect_image((frame))=="Car":

            # cv2.imshow("Suv", frame)
########将每帧的图片传到yolov4的inference.py,检测得到的box，置信度，id返回
            bbox_xywh, cls_conf, cls_ids = detector.new_detect(frame1)  ###检测位置信息、置信度和
            # cv2.line(ori_im, (0, ori_im.shape[0] // 2), (ori_im.shape[1], ori_im.shape[0] // 2), (0, 255, 0), 3)
            # cv2.line(ori_im, (0, ori_im.shape[0] // 4), (ori_im.shape[1], ori_im.shape[0] // 4), (0, 0, 255), 3)
            print(ori_im.shape[0] // 2)
            cv2.putText(ori_im, "count:" + str(cound), (1100, 255), cv2.FONT_HERSHEY_SIMPLEX, 6, (10, 255, 10),8)
            if cls_conf is not None:
                # -----copy
                list_fin = []
                for i in bbox_xywh:
                    temp = []
                    temp.append(i[0])
                    temp.append(i[1])
                    temp.append(i[2] * 1.)
                    temp.append(i[3] * 1.)
                    list_fin.append(temp)
                new_bbox = np.array(list_fin).astype(np.float32)
                # -----#-----mask processing filter the useless part
                mask = [0, 1, 2, 3, 5, 7]  # keep specific classes the indexes are corresponded to coco_classes
                mask_filter = []
                for i in cls_ids:
                    if i in mask:
                        mask_filter.append(1)
                    else:
                        mask_filter.append(0)
                new_cls_conf = []
                new_new_bbox = []
                new_cls_ids = []
                for i in range(len(mask_filter)):
                    if mask_filter[i] == 1:
                        new_cls_conf.append(cls_conf[i])
                        new_new_bbox.append(new_bbox[i])
                        new_cls_ids.append(cls_ids[i])
                new_bbox = np.array(new_new_bbox).astype(np.float32)
                cls_conf = np.array(new_cls_conf).astype(np.float32)
                cls_ids = np.array(new_cls_ids).astype(np.float32)
                # -----#----
################进行目标的跟踪
                # do tracking
                outputs = deepsort.update(new_bbox, cls_conf, im)
                # draw boxes for visualization
                if len(outputs) > 0:
                    bbox_tlwh = []
                    bbox_xyxy = outputs[:, :4]
                    identities = outputs[:, -1]
                    ori_im, cound,first = draw_boxes(ori_im, bbox_xyxy, identities,carSpeed=carSpeed, id_num=id_num, cound=cound,fps=fps,first=first)
                    for bb_xyxy in bbox_xyxy:
                        bbox_tlwh.append(deepsort._xyxy_to_tlwh(bb_xyxy))
                    results.append((idx_frame - 1, bbox_tlwh, identities))

########id###车速
                    for i, bbox in enumerate(bbox_xyxy):
                        x1, y1, x2, y2 = bbox_xyxy[i]

                        id = int(identities[i]) if identities is not None else 0
                        if (carPre.get(id, 0) == 0):
                            carPre[id] = idx_frame
                            carLocation1[id] = [x1, y1, x2, y2]
                        elif (idx_frame - carPre[id]) >= 12:
                            carLocation2[id] = [x1, y1, x2, y2]
                            if carLocation1[id][3] <= virtureLine[1] and y2 >= virtureLine[1]:
                                inCar.add(id)
                            elif carLocation1[id][1] >= virtureLine[1] and y1 <= virtureLine[1]:
                                outCar.add(id)
                            carSpeed[id] = calculateSpeed(fps,carLocation1[id], carLocation2[id],

                                                                idx_frame - carPre[id])

                        center = ((round((x1 + x2) / 2), round((y1 + y2) / 2)))
                        #cv2.circle(ori_im, center, 2, (0, 0, 255))
                        pts[id].append(center)
                        for j in range(1, len(pts[id])):
                            if pts[id][j - 1] is None or pts[id][j] is None:
                                continue
                            if pts[id][j - 2][1] < ori_im.shape[0] // 2 and pts[id][j][1] > ori_im.shape[0] // 2:
                                ##################车牌检测#######################
                                for i in range(bboxes.shape[0]):
                                    bbox = bboxes[i, :4]
                                    x1, y1, x2, y2 = [int(bbox[j]) for j in range(4)]
                                    w = int(x2 - x1 + 1.0)
                                    h = int(y2 - y1 + 1.0)
                                    img_box = np.zeros((h, w, 3))
                                    img_box = ori_im[y1:y2 + 1, x1:x2 + 1, :]
                                    im1 = cv2.resize(img_box, (94, 24), interpolation=cv2.INTER_CUBIC)
                                    im1 = (np.transpose(np.float32(im1), (2, 0, 1)) - 127.5) * 0.0078125
                                    data = torch.from_numpy(im1).float().unsqueeze(0).to(device)  # torch.Size([1, 3, 24, 94])
                                    transfer = STN(data)
                                    preds = lprnet(transfer)
                                    preds = preds.cpu().detach().numpy()  # (1, 68, 18)
                                    labels, pred_labels = decode(preds, CHARS)

                                    cv2.rectangle(ori_im, (x1, y1), (x2, y2), (0, 0, 255), 1)
                                    ori_im = cv2ImgAddText(ori_im, labels[0], (x1, y1 - 50),
                                                           textColor=(0, 255, 255), textSize=42)

                end = time.time()
                # if args.display:
                #     cv2.imshow("test", ori_im)
                #     cv2.waitKey(1)

                # if args.save_path:
                #     writer.write(ori_im)

                # save results
                write_results(save_results_path, results, 'mot')

                # logging
                logger.info("time: {:.03f}s, fps: {:.03f}, detection numbers: {}, tracking numbers: {}" \
                                 .format(end - start, 1 / (end - start), new_bbox.shape[0], len(outputs)))


        #camera = cv2.VideoCapture(upload_path)
        size = (int(vdo.get(cv2.CAP_PROP_FRAME_WIDTH)/2), int(vdo.get(cv2.CAP_PROP_FRAME_HEIGHT)/2))
    # i=1
    # fps=0.0
    # while True:
    #     t1 = time.time()
    #     retval, im = camera.read()
    #     #im = cv2.resize(im, (0, 0), fx=args.scale, fy=args.scale, interpolation=cv2.INTER_CUBIC)
    #     bboxes = create_mtcnn_net(im, args.mini_lp, device, p_model_path=r'D:\Target_project\flask_face_detection-master\flask_face_detection-master\Licensee\MTCNN\weights\pnet_Weights',
    #                               o_model_path=r'D:\Target_project\flask_face_detection-master\flask_face_detection-master\Licensee\MTCNN\weights\onet_Weights')
    #
    #     for i in range(bboxes.shape[0]):
    #         bbox = bboxes[i, :4]
    #         x1, y1, x2, y2 = [int(bbox[j]) for j in range(4)]
    #         w = int(x2 - x1 + 1.0)
    #         h = int(y2 - y1 + 1.0)
    #         img_box = np.zeros((h, w, 3))
    #         img_box = im[y1:y2 + 1, x1:x2 + 1, :]
    #         im1 = cv2.resize(img_box, (94, 24), interpolation=cv2.INTER_CUBIC)
    #         im1 = (np.transpose(np.float32(im1), (2, 0, 1)) - 127.5) * 0.0078125
    #         data = torch.from_numpy(im1).float().unsqueeze(0).to(device)  # torch.Size([1, 3, 24, 94])
    #         transfer = STN(data)
    #         preds = lprnet(transfer)
    #         preds = preds.cpu().detach().numpy()  # (1, 68, 18)
    #         labels, pred_labels = decode(preds, CHARS)
    #
    #         cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), 1)
    #         im = cv2ImgAddText(im, labels[0], (x1, y1 - 12), textColor=(255, 255, 0), textSize=15)
    #     #     # 读取某一帧
    #     # 格式转变，BGRtoRGB
    #     im = cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
    #     # 转变成Image
    #     im = Image.fromarray(np.uint8(im))
    #     # 进行检测
    #     im = np.array(yolo.detect_image(im))
    #     # RGBtoBGR满足opencv显示格式
    #     im = cv2.cvtColor(im,cv2.COLOR_RGB2BGR)
    #
    #     fps  = ( fps + (1./(time.time()-t1)) ) / 2
    #     print("fps= %.2f"%(fps))
    #     im = cv2.putText(im, "fps= %.2f"%(fps), (0, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # if retval:
        #     # im = cv2.resize(im, size)
        #     imgencode=cv2.imencode('.jpg',im)[1]
        #     stringData=imgencode.tostring()
        #     yield (b'--frame\r\n'
        #         b'Content-Type: text/plain\r\n\r\n'+stringData+b'\r\n')
        #     i+=1
        # else:
        #     camera.release()
        if ret:
            ori_im = cv2.resize(ori_im, size)
            imgencode = cv2.imencode('.jpg', ori_im)[1]
            stringData = imgencode.tostring()
            yield (b'--frame\r\n'
                   b'Content-Type: text/plain\r\n\r\n' + stringData + b'\r\n')

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1] in ALLOWED_EXTENSIONS

app = Flask(__name__)
#设置文件过期时间
app.send_file_max_age_default = timedelta(seconds=1)

@app.route('/', methods=['POST','GET'])
def upload():
    if request.method == 'POST':
        # f = request.files['file']
        # if not (f and allowed_file(f.filename)):
        #     return jsonify({"error": 1001, "msg": "请检查上传的图片类型，仅限于png、PNG、jpg、JPG、bmp、ts"})
        #
        # user_input = request.form.get("name") #超超超开心
        #
        # basepath = os.path.dirname(__file__)  # 当前文件所在路径
        # global upload_path  #
        # #upload_path = os.path.join(basepath, 'static/images',secure_filename(f.filename))  #注意：没有的文件夹一定要先创建，不然会提示没有该路径
        # upload_path = os.path.join(basepath, 'static/images',f.filename)  #注意：没有的文件夹一定要先创建，不然会提示没有该路径
        # print ("name is %s, path is %s"%(f.filename,upload_path))
        # f.save(upload_path)
        # print ("finished upload")
        '''''
        img = cv2.imread(upload_path)
        cv2.imwrite(os.path.join(basepath, 'static/images', 'test.jpg'), img)
        return render_template('upload_ok.html',userinput=user_input,val1=time.time())
        '''''
        return render_template('upload_ok_video.html', val1=time.time())
        # 使用Opencv转换一下图片格式和名称

    return  render_template('upload1_video.html')
upload_path ="./static/images/cut.mkv"
@app.route('/video_feed')
def video_feed():
    return Response(get_frame(upload_path), mimetype='multipart/x-mixed-replace; boundary=frame')
# if __name__ == '__main__':
    #app.run(debug=True)

if __name__ == '__main__':
    #app.run(debug=True)
    app.run(host='172.20.85.45', debug=True)  ####ip和端口的设置，可设置本地ip或者局域网的ip


