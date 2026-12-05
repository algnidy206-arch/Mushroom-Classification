🍄 Mushroom Edibility Classification
An end-to-end Machine Learning classification project that explores mushroom characteristics and predicts whether a mushroom belongs to the edible or poisonous class. The project includes data preprocessing, exploratory data analysis, comparison of several classification algorithms, and an interactive web interface built with Streamlit.
⚠️ Safety notice: This project is for educational and demonstration purposes only. Its predictions are not a reliable way to identify wild mushrooms and must never be used to decide whether a mushroom is safe to eat. Never eat a mushroom based on this application or an AI prediction.

🚀 Getting Started (Windows)
Follow these steps to set up and run the application on Windows.
Step 1: Install Python
1. Download Python from the official Python website.
2. Run the installer.
3. On the first installation screen, enable Add python.exe to PATH.
4. Select Install Now and wait for the installation to finish.
5. Open Command Prompt and verify the installation:
   python --version
Step 2: Download the Project
You can download the project as a ZIP file:
1. Open this GitHub repository.
2. Select Code → Download ZIP.
3. Once the download finishes, right-click the ZIP file and choose Extract All....
4. Open the extracted Mushroom-Classification-main folder.
Alternatively, if Git is installed, clone the repository and enter its folder:
git clone <repository-url>
cd Mushroom-Classification-main
Step 3: Install the Required Libraries
Open the extracted project folder in File Explorer. Click the address bar, type cmd, and press Enter to open Command Prompt in that folder.

Install the dependencies listed in requirements.txt:
python -m pip install -r requirements.txt
Step 4: Run the Streamlit Application
In the same Command Prompt window, run:
python -m streamlit run app.py
Streamlit will start a local web server. Open the Local URL shown in the terminal (usually http://localhost:8501) in your browser if it does not open automatically.
💡 What This Project Does
The project follows a typical supervised machine-learning workflow:
- Loads the mushroom dataset from mushrooms.csv.
- Inspects the dataset, missing values, duplicated rows, and feature values.
- Handles the ? entries in the stalk-root column by replacing them with missing values and filling them with the column's mode.
- Converts categorical columns into numeric values using LabelEncoder.
- Uses the Interquartile Range (IQR) method to identify and cap outlier values in the feature columns.
- Scales the input features with StandardScaler.
- Splits the data into training and testing sets.
- Trains and compares multiple classification models.
- Saves the XGBoost model and preprocessing objects for use in the Streamlit application.
🧠 Machine Learning Models
The training script (main_code.py) trains and evaluates the following classifiers:
Model	Purpose
Logistic Regression	A linear classification baseline.
Decision Tree	Learns decision rules from feature values.
Random Forest	Combines predictions from multiple decision trees.
AdaBoost	Builds an ensemble by focusing on previously misclassified examples.
Gradient Boosting	Builds an ensemble of sequential decision trees.
XGBoost	Uses an optimized gradient-boosted tree implementation.


Model performance is evaluated using accuracy and classification_report on a held-out test set. The script also displays a bar chart comparing model accuracy. The saved XGBoost model is the one loaded by the Streamlit app.
🖥️ Streamlit Application
The application in app.py provides a simple interactive interface:
1. Loads the saved XGBoost model, scaler, and label encoders.
2. Displays a selection box for each input feature.
3. Converts the selected categorical values using the saved encoders.
4. Scales the input using the saved scaler.
5. Sends the processed values to the model and displays the predicted class.
The interface displays Edible when the model returns class 0, and Poisonous otherwise. This is only the model's dataset label mapping, not a real-world food-safety assessment.
📂 Project Structure
Mushroom-Classification-main/
│
├── app.py              # Streamlit application
├── main_code.py        # Data preprocessing, model training, and evaluation
├── mushrooms.csv       # Mushroom dataset
├── requirements.txt    # Python dependencies
│
├── xgb_model.pkl       # Trained XGBoost model
├── scaler.pkl          # Fitted StandardScaler
└── encoders.pkl        # Fitted LabelEncoder objects
Keep the .pkl files and app.py in the same project folder. The application loads these files using relative paths.
📦 Dependencies
The project uses:
- Python — programming language.
- Pandas — data loading and manipulation.
- NumPy — numerical operations.
- Matplotlib — plotting and visualization.
- Seaborn — statistical data visualization.
- Scikit-learn — preprocessing, model training, and evaluation.
- XGBoost — gradient-boosted classification model.
- Joblib — saving and loading trained objects.
- Streamlit — interactive web application.
🔁 Train the Models Again (Optional)
The repository already includes the trained model and preprocessing files, so you do not need to train the models just to launch the application.

If you want to run the training and comparison workflow again, make sure the dependencies are installed and execute:
python main_code.py
The script reads mushrooms.csv and saves the fitted XGBoost model and preprocessing objects in the project folder.
📝 Notes
- Run commands from the project directory so that the CSV and .pkl files can be found.
- If Windows does not recognize the streamlit command, use python -m streamlit run app.py as shown above.
- Predictions depend on the dataset, preprocessing steps, and trained model. They should not be interpreted as professional or safety-critical advice.
Built with Python, Pandas, Scikit-learn, XGBoost, and Streamlit.
