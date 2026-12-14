import joblib, pandas as pd
from flask import Flask, request, render_template_string

app = Flask(__name__)
model = joblib.load("model.joblib")
# name: (label, default, min, max)
FIELDS = {"longitude": ("Longitude", -118.49, -124.4, -114.3), "latitude": ("Latitude", 34.26, 32.5, 42),
    "housing_median_age": ("Median house age (years)", 29, 1, 52), "total_rooms": ("Total rooms in district", 2127, 1, 40000),
    "total_bedrooms": ("Total bedrooms in district", 435, 1, 7000), "population": ("District population", 1166, 1, 36000),
    "households": ("Households", 409, 1, 6100), "median_income": ("Median income (×$10,000)", 3.5, 0.5, 15)}
AREAS = ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"]
PAGE = """<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1"><title>California House Value Estimator</title>
<style>body{font:16px system-ui;max-width:28rem;margin:2rem auto;padding:0 1rem}label{display:block;margin-top:.7rem}input,select,button{width:100%;padding:.5rem;box-sizing:border-box}button{margin-top:1rem}</style>
<h1>House Value Estimator</h1><p>Median value of a California district, in 1990 dollars.</p>
{% if result %}<h2>Estimate: ${{ result }}</h2>{% endif %}{% if error %}<p role="alert"><b>{{ error }}</b></p>{% endif %}
<form method="post">{% for k, f in fields.items() %}<label>{{ f[0] }}<input type="number" step="any" name="{{ k }}" min="{{ f[2] }}" max="{{ f[3] }}" value="{{ form.get(k, f[1]) }}" required></label>{% endfor %}
<label>Ocean proximity<select name="ocean_proximity">{% for a in areas %}<option {% if form.get('ocean_proximity') == a %}selected{% endif %}>{{ a }}</option>{% endfor %}</select></label>
<button>Predict</button></form>"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            row = {k: float(request.form[k]) for k in FIELDS}
            for k, (label, _, lo, hi) in FIELDS.items():
                if not lo <= row[k] <= hi:
                    raise ValueError(f"{label} must be between {lo} and {hi}")
            area = request.form["ocean_proximity"]
            if area not in AREAS:
                raise ValueError("Unknown ocean proximity")
            row["ocean_proximity"] = area
            result = f"{model.predict(pd.DataFrame([row]))[0]:,.0f}"
        except (ValueError, KeyError) as e:
            error = f"Check your input: {e}"
    return render_template_string(PAGE, fields=FIELDS, areas=AREAS, form=request.form, result=result, error=error)

if __name__ == "__main__":
    app.run()
