# Cassava Mosaic Disease Prediction System

Source code for the study *Prediction of Cassava Mosaic Disease Using Machine Learning*.

```
cassava_cmd/
├── training/train_cassava_cmd.ipynb   Google Colab notebook (same code as train_cassava_cmd.py): trains EfficientNet-B0 + SVM, evaluates, exports models
├── app/                            Flask web application
│   ├── app.py                      routes, security (CSRF, lockout, rate limit, headers)
│   ├── predictor.py                PredictionModel class (EfficientNet feature extractor + SVM)
│   ├── db.py                       SQLite schema (6 tables of the ERD) and helpers
│   ├── advice.py                   disease classes and advice messages
│   ├── manage.py                   create database / administrator
│   ├── templates/  static/         web pages and stylesheet
├── models/                         put the trained model files here (from Colab)
├── tests/                          automated tests (pytest)
└── requirements.txt
```

## Part A: Train the model in Google Colab (about 3 to 5 hours on a free T4 GPU)

1. Go to https://colab.research.google.com, choose **File > Upload notebook**, and upload
   `training/train_cassava_cmd.ipynb`. (The same code is in `train_cassava_cmd.py` for reading.)
2. **Runtime > Change runtime type > T4 GPU**, then Save.
3. Kaggle access (one time):
   - Sign in at https://www.kaggle.com and open
     https://www.kaggle.com/competitions/cassava-leaf-disease-classification
   - Click **Join Competition / I Understand and Accept** to accept the rules.
   - Go to **Settings > API > Create New Token**. A file `kaggle.json` downloads.
4. **Runtime > Run all**. When cell 2 asks, upload `kaggle.json`.
5. At the end, `cassava_cmd_output.zip` downloads. It contains:
   - `results/metrics.json` and `results/*.csv`: every number for Section 4.7 of Chapter Four
   - `results/figures/*.png`: training curves, confusion matrices, ROC curve
   - `models/`: `effnet_feature_extractor.keras`, `svm_pipeline.joblib`, `svm_binary_pipeline.joblib`, `model_info.json`

If Colab disconnects, re-run from the top; the dataset download is skipped once it is present.
Optional: to run the external test (cell 15), download the Divyanth et al. (2021) dataset from
https://doi.org/10.17632/3832tx2cb2.1, upload and unzip it to `/content/external`, and edit `FOLDER_TO_CMD`.

## Part B: Run the web application on your computer

Requires Python 3.10 to 3.12 (TensorFlow does not yet support every newer Python version).

```bash
cd cassava_cmd
python -m venv venv
venv\Scripts\activate            # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
# copy the four files from the Colab output "models" folder into cassava_cmd/models/
cd app
python manage.py create-admin admin "System Administrator"
python app.py
```

Open http://127.0.0.1:5000 in a browser. Register a farmer account, or log in as the administrator.

## Part C: Run the tests

```bash
cd cassava_cmd
python -m pytest tests -v
```

The tests use a stand-in for the trained model, so they run without TensorFlow or the model files.

## Part D: Deploy on a Linux server (summary)

```bash
sudo apt install python3-venv nginx certbot python3-certbot-nginx
git clone <your repository> && cd cassava_cmd && python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt && cp <model files> models/
cd app && python manage.py create-admin admin "System Administrator"
export SECRET_KEY=$(python -c "import secrets;print(secrets.token_hex(32))") SESSION_COOKIE_SECURE=1
gunicorn -w 2 -b 127.0.0.1:8000 "app:create_app()"
```

Then configure nginx as a reverse proxy to 127.0.0.1:8000, set `client_max_body_size 10M;`, and run
`sudo certbot --nginx` to enable HTTPS. Chapter Four, Section 4.6, gives the full procedure.
