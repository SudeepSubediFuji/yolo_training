from ultralytics import YOLO

model_path = "/home/user/yolo_train/weightedDataset_cls2only/runs/detect/DoubleFineTuning2/run_stage2/weights/best.pt"
# yolo_model = "yolo26n.pt"
test_img="./test_img"

model= YOLO(model_path)

# results = model.predict(source=test_img,imgsz=640,agnostic_nms=True,conf=0.25,save=True)
# for result in results:
#     print(f"image_metrics: {result.boxes.conf}")


results = model.val(data="training_data.yaml",imgsz=640,agnostic_nms=True,conf=0.25,save=True)

for name,metrics in results.box.image_metrics.items():
    print(f"name :{name}")
    print(f"metrics:{metrics}")

# # Extract only tp, fp, fn per image
# counts_only = {
#     img_name: {"tp": m["tp"], "fp": m["fp"], "fn": m["fn"]}
#     for img_name, m in results.box.image_metrics.items()
# }

# print(counts_only)