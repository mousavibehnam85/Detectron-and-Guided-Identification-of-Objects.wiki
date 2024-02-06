# First let's load the library and see what objects there are in it
      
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

      # Load a specific configuration file for a model (faster R-CNN in this case)
      cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))

      # Set a confidence threshold for detections
      cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.05
      cfg.MODEL.DEVICE = 'cpu'  # Use CPU for inference

      # Load the pre-trained Detectron 2 model weights
      cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml")
      predictor = DefaultPredictor(cfg)

      # Perform object detection
      outputs = predictor(image)

      # Print available thing classes
      print("Available Thing Classes:", MetadataCatalog.get(cfg.DATASETS.TRAIN[0]).thing_classes)

<img width="1014" alt="Screen Shot 2024-02-06 at 1 15 21 PM" src="https://github.com/mousavibehnam85/Detectron-and-Guided-Identification-of-Objects/assets/154640858/be36bccd-84ac-4596-a48b-ba452444d7bc">


       # Get instances from the outputs (Looking for Specific Object - Boat)
       instances = outputs["instances"].to("cpu")
       metadata = MetadataCatalog.get(cfg.DATASETS.TRAIN[0])

       # Get class IDs for hat and houses
       # hat_class_id = MetadataCatalog.get(cfg.DATASETS.TRAIN[0]).thing_classes.index("hat")
       boat_class_id = MetadataCatalog.get(cfg.DATASETS.TRAIN[0]).thing_classes.index("boat")

       # Choose the correct class names for hat and houses based on the printed list
       # hat_class_name = "person"  # Replace with the correct class name for the hat
       boat_class_name = "boat"  # Replace with the correct class name for boats

       # Get class IDs for hat and houses
       # hat_class_id = MetadataCatalog.get(cfg.DATASETS.TRAIN[0]).thing_classes.index(hat_class_name)
       boat_class_id = MetadataCatalog.get(cfg.DATASETS.TRAIN[0]).thing_classes.index(boat_class_name)

       # Filter instances for hat and boats 
       # hat_instances = instances[instances.pred_classes == hat_class_id]
       boat_instances = instances[instances.pred_classes == boat_class_id]

       # Visualize the results for hat
       # v_hat = Visualizer(image[:, :, ::-1], metadata, scale=0.2)
       # out_hat = v_hat.draw_instance_predictions(hat_instances)
       # cv2.imshow("Hat Detection", out_hat.get_image()[:, :, ::-1])
       # cv2.waitKey(0)

       # Visualize the results for boats
       v_boats = Visualizer(image[:, :, ::-1], metadata, scale=1.2)
       out_boats = v_boats.draw_instance_predictions(boat_instances)
       cv2.imshow("Boats Detection", out_boats.get_image()[:, :, ::-1])
       #cv2.waitKey(0)

       # Wait for 30 seconds (300000 milliseconds)
       cv2.waitKey(15)

       # Close the window
       cv2.destroyAllWindows() # Still it needs restarting the kernel
<img width="1215" alt="Screen Shot 2024-02-06 at 1 18 53 PM" src="https://github.com/mousavibehnam85/Detectron-and-Guided-Identification-of-Objects/assets/154640858/182af6d8-5f96-45f6-9428-f35642b0d356">

