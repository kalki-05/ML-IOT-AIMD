README: Instructions for Running the Files

Overview:

1.If you are running the iot-aimd file, you can execute it directly without any additional setup.

2.However, if you need to run the iot-ml file, please follow the instructions below in the correct order to avoid issues.

Instructions to Run the iot-ml File:

Step 1: Run ML_file.py
This file initializes the machine learning models and sets them up for prediction.

Step 2: Run predict.py
This script performs predictions using the trained models.

Step 3: Run predict_server.py
This script sets up the prediction server to manage incoming prediction requests.

Step 4: Run Iot-ml.cc
This file integrates the results from the above steps into the main IoT application.