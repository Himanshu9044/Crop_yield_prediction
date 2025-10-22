# # from flask import Flask, request, render_template
# # import numpy as np
# # import pickle
# # import sklearn
# # print(sklearn.__version__)

# # # Loading models
# # dtr = pickle.load(open('F:/Crop-Yield-Prediction-Using-Machin-Learning-Python-main/Crop-Yield-Prediction-Using-Machin-Learning-Python-main', 'rb'))
# # preprocessor = pickle.load(open('preprocessor.pkl', 'rb'))

# # # Flask app
# # app = Flask(__name__)

# # @app.route('/')
# # def index():
# #     return render_template('index.html')

# # @app.route("/predict", methods=['POST'])
# # def predict():
# #     if request.method == 'POST':
# #         Year = request.form['Year']
# #         average_rain_fall_mm_per_year = request.form['average_rain_fall_mm_per_year']
# #         pesticides_tonnes = request.form['pesticides_tonnes']
# #         avg_temp = request.form['avg_temp']
# #         Area = request.form['Area']
# #         Item = request.form['Item']

# #         features = np.array([[Year, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp, Area, Item]], dtype=object)
# #         transformed_features = preprocessor.transform(features)
# #         prediction = dtr.predict(transformed_features).reshape(1, -1)

# #         return render_template('index.html', prediction=prediction[0][0])

# # if __name__ == "__main__":
# #     app.run(debug=True)
# from flask import Flask, request, render_template
# import numpy as np
# import pickle
# import os
# import tempfile
# import pandas as pd
# # Flask app setup
# app = Flask(__name__)

# # Load models in a try-except block to handle file not found or permission errors
# try:
#     with tempfile.TemporaryDirectory() as temp_dir:
#         # Copy 'dtr.pkl' and 'preprocessor.pkl' to the temporary directory
#         model_path = os.path.join(temp_dir, 'dtr.pkl')
#         preprocessor_path = os.path.join(temp_dir, 'preprocessor.pkl')

#         # Load the models
#         dtr = pickle.load(open('model.pkl', 'rb'))
#         # dtr = pickle.load(open('F://Crop-Yield-Prediction-Using-Machin-Learning-Python-main//Crop-Yield-Prediction-Using-Machin-Learning-Python-main', 'rb'))
#         preprocessor = pickle.load(open('preprocessor.pkl', 'rb'))
# except FileNotFoundError as e:
#     print(f"Error loading model files: {e}")
#     raise
# except PermissionError as e:
#     print(f"Permission error: {e}")
#     raise

# # Route for the main page
# @app.route('/')
# def index():
#     return render_template('index.html')

# # Prediction route
# @app.route("/predict", methods=['POST'])


# def predict():
#     if request.method == 'POST':
#         # Get data from form
#         Year = request.form['Year']
#         average_rain_fall_mm_per_year = request.form['average_rain_fall_mm_per_year']
#         pesticides_tonnes = request.form['pesticides_tonnes']
#         avg_temp = request.form['avg_temp']
#         Area = request.form['Area']
#         Item = request.form['Item']

#         # Prepare features for prediction
#         features = pd.DataFrame(
#         [[Year, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp, Area, Item]],
#         columns=['Year', 'average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp', 'Area', 'Item']
#     )

#         # Preprocess input data
#         transformed_features = preprocessor.transform(features)

#         # Make prediction
#         prediction = dtr.predict(transformed_features)

#         # Return the result to the front-end
#         return render_template('index.html', prediction=prediction[0])

# if __name__ == "__main__":
#     app.run(debug=True)




from flask import Flask, request, render_template
import numpy as np
import pandas as pd
import pickle

# Flask app setup
app = Flask(__name__)

# Load models
try:
    # Load the trained Decision Tree Regressor model
    dtr = pickle.load(open('model.pkl', 'rb'))
    # Load the preprocessor
    preprocessor = pickle.load(open('preprocessor.pkl', 'rb'))
except FileNotFoundError as e:
    print(f"Error: Model files not found - {e}")
    raise
except PermissionError as e:
    print(f"Error: Permission denied when accessing model files - {e}")
    raise

# Route for the main page
@app.route('/')
def index():
    return render_template('index.html')

# Prediction route
@app.route("/predict", methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # Get data from form inputs
            Year = request.form['Year']
            average_rain_fall_mm_per_year = request.form['average_rain_fall_mm_per_year']
            pesticides_tonnes = request.form['pesticides_tonnes']
            avg_temp = request.form['avg_temp']
            Area = request.form['Area']
            Item = request.form['Item']

            # Prepare features as a DataFrame
            features = pd.DataFrame(
                [[Year, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp, Area, Item]],
                columns=['Year', 'average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp', 'Area', 'Item']
            )

            # Preprocess input data
            transformed_features = preprocessor.transform(features)

            # Make prediction
            prediction = dtr.predict(transformed_features)

            # Return the result to the front-end
            return render_template('index.html', prediction=round(prediction[0], 2))
        except Exception as e:
            print(f"Error during prediction: {e}")
            return render_template('index.html', error="An error occurred during prediction. Please try again.")

if __name__ == "__main__":
    app.run(debug=True)
