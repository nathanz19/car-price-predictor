from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Image Uploads
UPLOAD_FOLDER = os.path.join('static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the AI 
models_dir = os.path.join(os.getcwd(), "ml", "models")
best_rf = joblib.load(os.path.join(models_dir, "car_model.pkl"))
expected_columns = joblib.load(os.path.join(models_dir, "model_features.pkl"))

# Global List for Listings 
user_listings = []

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        # Grab all text inputs
        prod_year = int(request.form['prod_year'])
        manufacturer = request.form['manufacturer']
        model_name = request.form['car_model'].title() 
        mileage = int(request.form['mileage'])
        engine_volume = float(request.form['engine_volume'])
        airbags = int(request.form['airbags'])
        gear_box = request.form['gear_box']
        fuel_type = request.form['fuel_type']
        leather = request.form['leather']

        # Handle Image Upload
        image_url = ""
        file = request.files.get('car_image')
        if file and file.filename != '':
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            image_url = f"/static/uploads/{filename}"

        # Run the AI Prediction
        my_car = pd.DataFrame(0, index=[0], columns=expected_columns)
        
        dataset_collection_year = 2026
        car_age = max(0, dataset_collection_year - prod_year)
        miles_per_year = mileage / (car_age + 1)
        
        if 'Car Age' in my_car.columns: my_car['Car Age'] = car_age
        if 'Mileage' in my_car.columns: my_car['Mileage'] = mileage
        if 'Engine volume' in my_car.columns: my_car['Engine volume'] = engine_volume
        if 'Miles_Per_Year' in my_car.columns: my_car['Miles_Per_Year'] = miles_per_year
        if 'Airbags' in my_car.columns: my_car['Airbags'] = airbags
        
        if f'Manufacturer_{manufacturer}' in my_car.columns: my_car[f'Manufacturer_{manufacturer}'] = 1
        if f'Gear box type_{gear_box}' in my_car.columns: my_car[f'Gear box type_{gear_box}'] = 1
        if f'Fuel type_{fuel_type}' in my_car.columns: my_car[f'Fuel type_{fuel_type}'] = 1
        if leather == "Yes" and 'Leather interior_Yes' in my_car.columns: my_car['Leather interior_Yes'] = 1
        if f'Model_{model_name}' in my_car.columns: my_car[f'Model_{model_name}'] = 1

        raw_price = best_rf.predict(my_car)[0]
        error_margin = 4484.90
        
        lower_bound = max(0, raw_price - error_margin)
        upper_bound = raw_price + error_margin
        
        # Save everything to a dictionary
        new_car = {
            "year": prod_year,
            "make": manufacturer.title(),
            "model": model_name,
            "mileage": mileage,
            "engine_volume": engine_volume,
            "airbags": airbags,
            "gear_box": gear_box,
            "fuel_type": fuel_type,
            "leather": leather,
            "price": f"{raw_price:,.2f}",
            "lower": f"{lower_bound:,.2f}",
            "upper": f"{upper_bound:,.2f}",
            "image_url": image_url
        }

        # Append the new car to our global list
        user_listings.append(new_car)

        return redirect(url_for('home'))

    return render_template('index.html', listings=user_listings)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)