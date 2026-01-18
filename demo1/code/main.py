# main.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import cv2
import numpy as np
from ultralytics import YOLO
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import io
from fastapi.responses import StreamingResponse

# ===========================
# 1. 初始化 APP 和 加载模型
# ===========================
app = FastAPI(title="LAMP Detect API", description="YOLOv11 试管检测与颜色提取服务")

# ⚠️ 注意：请确保服务器上也有这个权重文件，或者换成服务器对应的绝对路径
# 在云服务器上通常路径类似: "/home/ubuntu/weights/best.pt"
MODEL_PATH = r"C:\Users\Administrator\PycharmProjects\yolo_1\runs_tube\y11s_tube\weights\best.pt"

try:
    print(f"正在加载模型: {MODEL_PATH} ...")
    model = YOLO(MODEL_PATH)
    print("模型加载成功！")
except Exception as e:
    print(f"模型加载失败: {e}")
    # 在实际生产中，这里可能需要抛出异常停止服务，或者加载备用模型


# 2. 新增跨域配置 (允许所有来源访问)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有 IP
    allow_credentials=True,
    allow_methods=["*"],  # 允许所有方法 (POST, GET)
    allow_headers=["*"],
)

# ===========================
# 2. 核心算法逻辑 (改造版)
# ===========================
def process_image_data(img_bgr):
    """
    输入：OpenCV 格式的图像数组 (img_bgr)
    输出：包含检测结果的列表
    """
    # YOLO 推理
    results = model(img_bgr)[0]
    boxes = results.boxes.xyxy.cpu().numpy()  # [N, 4]
    confs = results.boxes.conf.cpu().numpy()  # [N]
    classes = results.boxes.cls.cpu().numpy()  # [N]

    tube_infos = []

    for (bbox, conf, cls_id) in zip(boxes, confs, classes):
        x1, y1, x2, y2 = map(int, bbox)

        # 边界保护（防止坐标超出图片范围）
        h_img, w_img, _ = img_bgr.shape
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)

        # 试管整体 ROI
        roi_tube = img_bgr[y1:y2, x1:x2]
        h, w, _ = roi_tube.shape
        if h <= 0 or w <= 0:
            continue

        # 在 bbox 内取“中间 + 底部”小矩形 (复用你的逻辑)
        xs = int(w * 0.3)
        xe = int(w * 0.7)
        ys = int(h * 0.7)
        ye = int(h * 0.98)

        roi_liquid = roi_tube[ys:ye, xs:xe]
        if roi_liquid.size == 0:
            continue

        # BGR -> RGB
        roi_rgb = cv2.cvtColor(roi_liquid, cv2.COLOR_BGR2RGB)

        # 计算平均 RGB
        mean_rgb = roi_rgb.reshape(-1, 3).mean(axis=0)

        tube_infos.append({
            "bbox": [x1, y1, x2, y2],  # 转换为 list 以便 JSON 序列化
            "conf": float(conf),  # 转换为 python float
            "rgb": mean_rgb.tolist()  # [R, G, B]
        })

    # 可以按从左到右排序试管 (根据 x1 坐标)，方便后续对应孔位
    tube_infos.sort(key=lambda x: x['bbox'][0])

    return tube_infos


def draw_results(img_bgr, results):
    """
    输入：原图，检测结果列表（包含 bbox, conf, rgb）
    输出：画好框的新图
    """
    # 复制一份，防止修改原图
    draw_img = img_bgr.copy()

    for item in results:
        # 解压 bbox 和 conf
        x1, y1, x2, y2 = item['bbox']
        conf = item['conf']
        # 提取 RGB 值并转为整数
        r, g, b = map(int, item['rgb'])

        # 1. 画矩形框 (绿色, 线宽 2)
        cv2.rectangle(draw_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # 2. 准备显示的文字 (置信度 + RGB值)
        text = f"{conf:.2f} | RGB:({r},{g},{b})"

        # 3. 在框上方画一个实心背景，让文字更清晰
        (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(draw_img, (x1, y1 - text_h - 5), (x1 + text_w, y1), (0, 255, 0), -1)

        # 4. 写文字 (白色)
        cv2.putText(draw_img, text, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return draw_img


# ===========================
# 3. 定义 API 接口
# ===========================

@app.get("/")
def read_root():
    return {"message": "LAMP Detection Server is Running!"}


@app.post("/detect")
async def detect_endpoint(file: UploadFile = File(...)):
    # 1. 读取图片 (不变)
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    # 2. 调用算法逻辑，拿到检测数据 (不变)
    results = process_image_data(img_bgr)

    # ⚠️ 3. 关键修改：调用画图函数
    result_img = draw_results(img_bgr, results)

    # ⚠️ 4. 将画好的图片编码成 JPEG 格式的内存字节流
    _, encoded_img = cv2.imencode('.jpg', result_img)

    # 5. 创建一个内存流对象
    img_stream = io.BytesIO(encoded_img.tobytes())

    # 6. 返回图片流，而不是 JSON
    # media_type="image/jpeg" 告诉浏览器这是一张图片
    return StreamingResponse(img_stream, media_type="image/jpeg")

# 启动命令 (开发时使用):
# uvicorn main:app --reload