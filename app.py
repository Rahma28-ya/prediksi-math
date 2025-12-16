from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import joblib
import pandas as pd

app = FastAPI(title="Prediksi Nilai Matematika Siswa")

templates = Jinja2Templates(directory="templates")

# Load model & encoder
model = joblib.load("rf_math_model.pkl")
encoders = joblib.load("label_encoders.pkl")


@app.get("/", response_class=HTMLResponse)
def form_input(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request}
    )


@app.post("/predict", response_class=HTMLResponse)
def predict(request: Request,
            gender: str,
            race_ethnicity: str,
            parental_level_of_education: str,
            lunch: str,
            test_preparation_course: str,
            reading_score: int,
            writing_score: int):

    data = pd.DataFrame([{
        "gender": gender,
        "race/ethnicity": race_ethnicity,
        "parental level of education": parental_level_of_education,
        "lunch": lunch,
        "test preparation course": test_preparation_course,
        "reading score": reading_score,
        "writing score": writing_score
    }])

    # Encoding
    for col, encoder in encoders.items():
        data[col] = encoder.transform(data[col])

    prediction = model.predict(data)[0]

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "prediction": round(float(prediction), 2)
        }
    )
