# Car Price Predictor

A machine learning web application that predicts car prices using Linear Regression.

---

## About

This project uses the **CarPrice Assignment dataset** to train a Linear Regression model that predicts the price of a car based on its technical specifications. On the original test split of 21 cars, R² is **0.963**. Cross-validation gives a lower average of about **0.80** (see [Results](#results)).

The web interface is built with **Flask + HTML/CSS** and allows users to input car parameters and get an instant price prediction.

---

## Model

- **Algorithm:** Linear Regression (scikit-learn)
- **Features used (13):**
  - `enginesize`, `horsepower`, `curbweight`, `carwidth`, `carlength`
  - `cylindernumber`, `boreratio`, `brand`, `highwaympg`
  - `stroke`, `carheight`, `drivewheel`, `aspiration`

- **Removed columns:** `CarName` was replaced with `brand` (first word only). Columns like `fueltype`, `enginetype`, `fuelsystem`, `doornumber`, `wheelbase`, `citympg` were excluded due to low correlation with price or redundancy.

---

## Results

| Check | R² | Mean absolute error |
|---|---|---|
| Original split: 184 training cars, 21 test cars (`random_state=42`) | 0.963 | $1,450 |
| Repeated 5-fold cross-validation: 10 repeats, 50 splits (`random_state=42`) | 0.80 ± 0.09 | $2,391 |

- R² shows how much of the price variation the model explains. It is not a percentage of correct predictions.
- The original test set is small, so its result depends strongly on which cars are in it. The cross-validation average is a more reliable estimate.
- ± is the standard deviation across the 50 splits. The average car price is $13,277.
- Cross-validation was run separately and is not part of `train_model.py`. As in that script, text columns were label-encoded before splitting.

---

## Project Structure

```
car-price-predictor/
├── app.py                   # Flask server + model loading + /predict endpoint
├── car_price_model.pkl      # Trained Linear Regression model
├── CarPrice_Assignment.csv  # Dataset
├── train_model.py           # Model training script
├── templates/
│   └── index.html           # Web interface (Stage 3)
└── README.md
```

---

## How to Run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Train the model (if needed)**
```bash
python train_model.py
```

**3. Start the Flask server**
```bash
python app.py
```

**4. Open in browser**
```
http://127.0.0.1:5000
```

---

## Web Interface

- Displays the **R² score** on the original 21-car test set
- Shows the **predicted vs actual price scatter plot**
- Displays **10 sample rows** from the dataset with preprocessing notes
- **Input form** with all 13 features
- Clicking **"Предсказать цену"** returns the predicted price instantly

---

## Dataset

- **Source:** CarPrice Assignment (UCI / Kaggle)
- **Rows:** 205 cars
- **Target variable:** `price` (USD)
- **Train/Test split:** 90% / 10%

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3 |
| ML | scikit-learn, pandas, numpy |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript, Chart.js |

---

## Author

Made as part of a Machine Learning course project (Stage 1–3).
