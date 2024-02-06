# This part is releated to automatic detection of objects with highest possibility of presence

       import cv2
       from detectron2 import model_zoo
       from detectron2.config import get_cfg
       from detectron2.engine import DefaultPredictor
       from detectron2.utils.visualizer import Visualizer
       from detectron2.data import MetadataCatalog

       image_path = 'Woman_at_Beach.png'
       image = cv2.imread(image_path)


       # Create a Detectron 2 configuration
       cfg = get_cfg()

       # to fetch a specific configuration file for a model we get the yaml file
       # object detection, image classification, segmentation, etc. A model zoo helps practitioners-- 
       # -- and researchers by providing them with models that have already been trained and mergers it with current congiguration
       cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))

       # MODEL.ROI_HEADS.SCORE_THRESH_TEST is a configuration parameter commonly used in object detection frameworks like Detectron2
       # ROI_HEADS: Region of Interest (RoI) threshold
       cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.4  # Set a confidence threshold for detections
       cfg.MODEL.DEVICE = 'cpu'  # Use CPU for inference

       # Load the pre-trained Detectron 2 model
       # give the URL to the model.weighs
       # weights associated with the neural network layers, bounding box regression, and object classification
       cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml")
       predictor = DefaultPredictor(cfg)

       # Perform object detection
       outputs = predictor(image)


       # Visualize the results 
       # image[:, :, ::-1] makes RGB, BGR 
       # MetadataCatalog is a utility class that provides access to metadata associated with datasets used for object detection and instance 
       # segmentation
       v = Visualizer(image[:, :, ::-1], MetadataCatalog.get(cfg.DATASETS.TRAIN[0]), scale=1.2)
       out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
       cv2.imshow("Object Detection", out.get_image()[:, :, ::-1])
       cv2.waitKey(0)
       
<img width="1218" alt="Screen Shot 2024-02-06 at 1 24 38 PM" src="https://github.com/mousavibehnam85/Detectron-and-Guided-Identification-of-Objects/assets/154640858/a0bc80a1-7d64-400a-964f-e745ff2ec54f">
cv2.destroyAllWindows()