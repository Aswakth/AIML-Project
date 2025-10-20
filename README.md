# Retail Pricing App - Setup

Windows (cmd.exe) setup and run steps

1. Create a virtual environment and activate it

```
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies

```
pip install -r requirements.txt
```

3. Preprocess data

```
python retail_pricing_preprocess.py
```

4. Train model (saves `retail_pricing_model.pkl`)

```
python retail_pricing_model.py
```

5. Run recommender (generates `retail_final_recommendations.csv`)

```
python retail_pricing_recommender.py
```

6. Run Streamlit app

```
python -m streamlit run retail_pricing_app.py
```

If you run into import errors, confirm you're in the activated venv and that `pip install -r requirements.txt` completed without errors.
