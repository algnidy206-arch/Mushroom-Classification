# 🍄 Mushroom Edibility Classification

An end-to-end **Machine Learning classification project** that explores mushroom characteristics and predicts whether a mushroom belongs to the **edible** or **poisonous** class. The project includes data preprocessing, exploratory data analysis, comparison of several classification algorithms, and an interactive web interface built with Streamlit.

> **⚠️ Safety Notice:** This project is for educational and demonstration purposes only. Its predictions are not a reliable way to identify wild mushrooms and must never be used to decide whether a mushroom is safe to eat. Never eat a mushroom based on this application or an AI prediction.

---

## 🚀 How to Download and Run (Windows)

You don't need any prior Python experience to run this project. Just follow these four steps on Windows:

### Step 1: Install Python

1. Go to the official Python website: [https://www.python.org/downloads/](https://www.python.org/downloads/)
2. Click the Download Python button and run the installer.
3. Important: On the first screen of the installer, make sure to check the box at the bottom that says **"Add python.exe to PATH"**, then click **Install Now**.
4. Wait until the installation is complete.
5. Open Command Prompt and verify the installation:

```bash
python --version
```

### Step 2: Download This Project

Choose either of the two methods below:

**Option A — Download as a ZIP (Easiest):**

1. Open this GitHub repository.
2. Click the green **<> Code** button at the top of the page.
3. Click **Download ZIP**.
4. Right-click the downloaded `.zip` file and choose **Extract All...** to unzip it into a folder.
5. Open the extracted project folder.

**Option B — Using Git (if you have Git installed):**

```bash
git clone <repository-url>
cd Mushroom-Classification-main
```

### Step 3: Install the Required Libraries

This project requires Python libraries for data processing, machine learning, visualization, and running the web application.

1. Open the extracted project folder in File Explorer.
2. Click the address bar at the top of the folder window.
3. Type `cmd` and press Enter. This opens Command Prompt directly inside the project folder.
4. Run the following command to install all required libraries:

```bash
python -m pip install -r requirements.txt
```

### Step 4: Run the Application

In the same Command Prompt window, type:

```bash
python -m streamlit run app.py
```

The Streamlit application will start automatically.

Open the following address in your browser if it does not open automatically:

```text
http://localhost:8501
```

The application window will appear, allowing you to enter mushroom characteristics and get a model prediction!

---

## 💡 What This Project Does

This project uses Machine Learning techniques to classify mushrooms into two categories:

- 🍄 **Edible:** Mushrooms labeled as edible in the dataset.
- ☠️ **Poisonous:** Mushrooms labeled as poisonous in the dataset.

The project follows a complete Machine Learning workflow:

- Loading and exploring the mushroom dataset.
- Checking missing values and duplicated records.
- Handling missing values in the `stalk-root` column.
- Converting categorical features into numerical values using Label Encoding.
- Detecting and handling outliers using the Interquartile Range (IQR) method.
- Scaling numerical features using StandardScaler.
- Splitting the dataset into training and testing sets.
- Training multiple Machine Learning classification algorithms.
- Evaluating and comparing model performance.
- Saving the trained XGBoost model and preprocessing objects.
- Building an interactive prediction interface using Streamlit.

---

## 🧠 Machine Learning Models Implemented

The project implements and compares several classification algorithms:

### 1. Logistic Regression

A classification algorithm that estimates the probability of a sample belonging to a particular class.

### 2. Decision Tree Classifier

A tree-based algorithm that makes predictions using a sequence of decision rules based on feature values.

### 3. Random Forest Classifier

An ensemble learning algorithm that combines multiple decision trees to improve prediction performance.

### 4. AdaBoost Classifier

An ensemble algorithm that combines multiple weak learners, giving more attention to previously misclassified samples.

### 5. Gradient Boosting Classifier

A boosting algorithm that builds models sequentially, where each new model attempts to correct errors made by previous models.

### 6. XGBoost Classifier

An optimized gradient boosting algorithm designed to provide high performance and efficient model training.

### Model Evaluation

The models are evaluated using:

- **Accuracy Score:** Measures the percentage of correctly classified samples.
- **Classification Report:** Provides precision, recall, and F1-score for each class.
- **Accuracy Comparison Chart:** Visualizes the performance of the different classification algorithms.

The trained XGBoost model is saved and used by the Streamlit application for predictions.

---

## 🖥️ Streamlit Web Application

The project includes an interactive web application developed using Streamlit.

The application allows users to:

1. Select mushroom characteristics using interactive dropdown menus.
2. Enter the required mushroom features.
3. Click the **Predict** button.
4. Get a prediction from the trained XGBoost model.
5. Display the predicted class as either Edible or Poisonous.

### How Prediction Works

When the user clicks the Predict button:

1. The selected features are collected into a Pandas DataFrame.
2. Label Encoders convert categorical values into numerical values.
3. StandardScaler transforms the input features.
4. The processed input is passed to the trained XGBoost model.
5. The model generates a prediction.
6. Streamlit displays the prediction result.

---

## 📂 Project Structure

The project is organized into the following files:

```text
Mushroom-Classification-main/
│
├── app.py              # Streamlit web application
│
├── main_code.py        # Data preprocessing, model training, and evaluation
│
├── mushrooms.csv       # Mushroom dataset
│
├── requirements.txt    # Required Python libraries
│
├── xgb_model.pkl       # Trained XGBoost model
│
├── scaler.pkl          # Saved StandardScaler object
│
└── encoders.pkl        # Saved Label Encoders
```

---

## 📊 Dataset Description

The project uses a mushroom dataset containing different categorical characteristics of mushrooms.

These features are used as input variables to train the classification models.

The target variable is:

- `class`: Represents the mushroom category.

The dataset is used to train and evaluate the classification algorithms and build the final prediction model.

---

## ⚙️ Technologies and Libraries Used

| Technology | Description |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning algorithms and preprocessing |
| XGBoost | Gradient Boosting classification |
| Matplotlib | Data visualization |
| Seaborn | Statistical data visualization |
| Joblib | Saving and loading trained models |
| Streamlit | Building the interactive web application |

---

## 🔁 Train the Models Again (Optional)

The project already includes the trained XGBoost model and preprocessing files.

Therefore, you do not need to train the models again just to run the application.

However, if you want to execute the training process again, open Command Prompt inside the project folder and run:

```bash
python main_code.py
```

This script performs data preprocessing, trains the classification models, evaluates their performance, and saves the trained XGBoost model and preprocessing objects.

---

## 📝 Important Notes

- Make sure all project files are located in the same folder.
- Do not delete the `.pkl` files because the Streamlit application needs them to make predictions.
- Install all required libraries before running the application.
- Run the commands from inside the project directory.
- If Windows does not recognize the `streamlit` command, use `python -m streamlit run app.py` instead.
- The model predictions depend on the dataset and training process.
- This project is intended for educational purposes and must not be used for real-world mushroom safety decisions.

---

## 👨‍💻 Project Information

**Project Name:** Mushroom Edibility Classification

**Project Type:** Machine Learning Classification

**Programming Language:** Python

**Interface:** Streamlit

**Main Algorithm:** XGBoost

---

**Built with ❤️ using Python, Pandas, Scikit-learn, XGBoost, and Streamlit.**
