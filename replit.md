# Car Price Predictor

This project is a Flask web app that estimates a used-car price from vehicle details.

## Run the app

Use the **Start application** workflow, which runs:

```bash
python app.py
```

The app is served on port 5000 and opens in the Replit web preview.

## Generated model files

The trained model is intentionally ignored by Git. It has been generated locally from
the included dataset. If the model needs to be rebuilt, run these commands from the
project root:

```bash
python ml/preprocessing.py
python ml/train_models.py
```

The first command creates the processed feature data; the second trains and saves the
model at `ml/models/car_model.pkl`.