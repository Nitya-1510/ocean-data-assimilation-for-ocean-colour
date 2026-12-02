"""source_text.py -- the page text says what the data really is (synthetic vs real), so it never claims the wrong thing."""

REAL = [
    ("Synthetic data, one trained model, one seed",
     "Real Bay of Bengal data: the truth is Copernicus Marine model chlorophyll (2022 to 2026), the clouds are added by the code, "
     "and values are normalised log-chlorophyll anomalies, not mg/m³. One trained model, one run"),
    (" · research prototype · maps and numbers come from synthetic data and a single seed",
     " · research prototype · maps and numbers come from Copernicus Marine model fields and a single training run"),
    ("Everything on this page runs on CPU with the synthetic dataset",
     "The demo maps on this page run on a laptop CPU, using the Bay of Bengal dataset"),
    ("At 80–90% cloud cover the simple Linear Kalman filter can win",
     "Copying yesterday's map (persistence) is a strong baseline and beats LKLG when cloud cover is 50% or less"),
    ("Real-data download scripts are written but not yet tested on live servers.",
     "NOAA VIIRS had only 75 usable days, so real satellite pixels are barely used."),
]


def adapt(html: str, source: str) -> str:
    if source != "real":
        return html
    for a, b in REAL:
        html = html.replace(a, b)
    return html
