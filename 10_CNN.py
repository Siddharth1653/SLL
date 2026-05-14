import cv2

# Load pre-trained model files
config_file = "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
frozen_model = "frozen_inference_graph.pb"

# Load model
model = cv2.dnn_DetectionModel(frozen_model, config_file)

# Model parameters
model.setInputSize(320, 320)
model.setInputScale(1.0 / 127.5)
model.setInputMean((127.5, 127.5, 127.5))
model.setInputSwapRB(True)

# Load image
img = cv2.imread("image.jpg")

# Detect objects
classIds, confs, bbox = model.detect(img, confThreshold=0.5)

# Draw bounding boxes
for classId, confidence, box in zip(classIds.flatten(), confs.flatten(), bbox):

    cv2.rectangle(img, box, color=(0,255,0), thickness=2)

    cv2.putText(img,
                str(classId),
                (box[0], box[1]-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2)

# Show output image
cv2.imshow("Object Detection", img)

cv2.waitKey(0)
cv2.destroyAllWindows()