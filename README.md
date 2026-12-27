# DiaNova — Educational diabetes classification using an artificial neural network.

**DiaNova** is an educational Deep Learning web application that demonstrates binary classification on health-related inputs using an Artificial Neural Network (ANN). The app displays the model labels **Diabetic or Not Diabetic**, which are not medical diagnoses.

The application provides instant predictions along with model confidence and diabetes risk scores through a modern, interactive, and user-friendly interface.

🌐 **Live Application:** https://annmodel-project-1.onrender.com/

## Application Preview

![Live application interface](assets/application-preview.jpg)

## ✨ Key Features

- 🧠 **ANN-Based Prediction:** Uses a trained Artificial Neural Network for diabetes classification.
- 🩺 **Health Profile Analysis:** Analyzes 8 health-related input fields.
- 👤 **Personal Details:** Includes gender and age information.
- ❤️ **Medical History:** Considers relevant medical history and health parameters.
- ⚡ **Instant Results:** Generates diabetes predictions immediately.
- 📊 **Model Confidence:** Displays the confidence percentage of the prediction.
- 📈 **Diabetes Score:** Shows the estimated diabetes score.
- **Educational demo:** Use fictional sample values instead of personal health information.
- 🎨 **Modern UI:** Features a clean healthcare-inspired design with interactive elements and visual feedback.

## 🧠 Deep Learning Model – Artificial Neural Network (ANN)

DiaNova uses an **Artificial Neural Network (ANN)**, a Deep Learning algorithm inspired by the structure of the human brain.

The model learns patterns from diabetes-related data during training and uses those learned patterns to classify user health profiles.

**Prediction Categories:**
- **Diabetic:** The model predicts a higher likelihood of diabetes.
- **Not Diabetic:** The model predicts a lower likelihood of diabetes.

## Model architecture and evaluation

The application's code documents a Keras Sequential network with eight inputs, Dense layers of eight and seven ReLU units, and one sigmoid output. The eight input fields are gender, age, hypertension, heart disease, smoking history, BMI, HbA1c and blood glucose.

The runtime uses Keras with its NumPy backend. Categorical codes must match the original training encodings. The training dataset source, train/test split and held-out performance metrics are not documented in this README. These should be recorded before relying on model performance. The sigmoid output is a model score, not a clinically calibrated probability or diagnosis.

## 📊 Prediction Output

The application provides:

- **Prediction Result:** Diabetic or Not Diabetic.
- **Model Confidence:** Confidence percentage associated with the prediction.
- **Diabetes Score:** Estimated diabetes risk score.
- **Health Insight:** A brief interpretation of the prediction.

## 🛠️ Technologies Used

- Python
- Deep Learning – Artificial Neural Network (ANN)
- Pandas
- NumPy
- Scikit-learn
- Flask

## ⚙️ How It Works

1. Open the DiaNova web application.
2. Enter the required health details in the form.
3. Provide personal information and medical history.
4. Submit the details for prediction.
5. The trained ANN model processes the input data.
6. View the prediction result, model confidence, and diabetes score.

## 🎯 Project Objective

The main objective of DiaNova is to explore and implement Deep Learning concepts using an Artificial Neural Network in the healthcare domain.

This project demonstrates how neural networks can learn from health-related datasets and provide predictions through an interactive web application.

## 🌐 Live Demo

Experience DiaNova here:

https://annmodel-project-1.onrender.com/

## ⚠️ Disclaimer

DiaNova is developed for educational and informational purposes only. Its predictions are not medical diagnoses and should not replace professional medical consultation, laboratory testing, or healthcare advice.

---

**Developed with 💜 | Powered by Deep Learning & Artificial Neural Networks (ANN)**
