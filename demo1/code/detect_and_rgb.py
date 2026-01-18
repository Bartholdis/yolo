import cv2
import numpy as np
from ultralytics import YOLO


# 1. 加载训练好的 YOLOv11 模型
model_path = r"C:\Users\Administrator\PycharmProjects\yolo_1\runs_tube\y11s_tube\weights\best.pt"
model = YOLO(model_path)  # 会自动识别是 detect 模型


def detect_tubes_and_get_rgb(image_path):
    """
    对一张图片：
      1. YOLOv11 检测试管
      2. 在每个试管框中取“中间 + 底部”小区域
      3. 计算平均 RGB
    返回：tube_infos, img_bgr
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"无法读取图片: {image_path}")

    # 2. YOLOv11 推理
    results = model(img_bgr)[0]  # 取第 1 张图的结果
    boxes = results.boxes.xyxy.cpu().numpy()   # [N, 4]
    confs = results.boxes.conf.cpu().numpy()   # [N]
    classes = results.boxes.cls.cpu().numpy()  # [N]

    tube_infos = []

    for (bbox, conf, cls_id) in zip(boxes, confs, classes):
        x1, y1, x2, y2 = map(int, bbox)

        # 试管整体 ROI
        roi_tube = img_bgr[y1:y2, x1:x2]
        h, w, _ = roi_tube.shape
        if h <= 0 or w <= 0:
            continue

        # 在 bbox 内取“中间 + 底部”小矩形作为溶液区域
        xs = int(w * 0.3)
        xe = int(w * 0.7)
        ys = int(h * 0.7)   # 底部约 30% 高度
        ye = int(h * 0.98)

        roi_liquid = roi_tube[ys:ye, xs:xe]
        if roi_liquid.size == 0:
            continue

        # BGR -> RGB
        roi_rgb = cv2.cvtColor(roi_liquid, cv2.COLOR_BGR2RGB)

        # 计算平均 RGB
        mean_rgb = roi_rgb.reshape(-1, 3).mean(axis=0)  # [R, G, B]

        tube_infos.append({
            "bbox": (x1, y1, x2, y2),
            "conf": float(conf),
            "rgb": mean_rgb.tolist()
        })

    return tube_infos, img_bgr


if __name__ == "__main__":
    image_path = r"C:\Users\Administrator\PycharmProjects\你的项目\data\tube\images\val\your_test_image.jpg"

    infos, img_bgr = detect_tubes_and_get_rgb(image_path)

    for i, t in enumerate(infos):
        print(f"Tube {i}: bbox={t['bbox']}, conf={t['conf']:.2f}, mean RGB={t['rgb']}")

    # 把检测结果画出来看看
    for t in infos:
        x1, y1, x2, y2 = t["bbox"]
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img_bgr, f"{t['conf']:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("tubes", img_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
