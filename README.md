# Claimwise — Vehicle Claim Prediction & Management

Flask web app for customer registration, vehicle-profile claim scoring, assessment history, admin review, analytics, audit records, and CSV reports. Admins can also record whether a claim actually occurred (Yes/No/Not recorded); this observed outcome is stored separately from the model score.

## Run locally on Windows

1. Install Python 3.13.
2. Double-click `start.bat` or run it from PowerShell:

   ```powershell
   .\start.bat
   ```

3. The app opens at <http://127.0.0.1:5000>.
4. Register a customer account, or use the local admin account below.

`start.bat` creates a virtual environment and installs the pinned dependencies on the first run. The project includes the trained model and dropdown metadata, so the source CSV is not needed to start the app. If you retrain, run:

```powershell
python train_model.py "D:\ML Project (insurance detection)\Insurance claims data.csv" --output .
```

The script saves `claim_model.joblib`, `model_metadata.json`, and `model_validation_results.csv`. Oversampling duplicates positive rows only in the training partitions. The held-out test set keeps the dataset's original class balance.

## Local admin account

- Name: Purvesh Tapkir
- Email: `admin@claimwise.local`
- Password: the one supplied for this local demo

The password is stored as a hash in the local SQLite database. The database file is excluded from Git. If it is deleted or you are setting up a fresh checkout, create an admin using:

```powershell
flask --app app create-admin
```

Choose the admin name, email, and password when prompted. For any internet deployment, remove the demo database and create a new unique admin password and Flask `SECRET_KEY` through environment variables.

## What the model predicts

In this dataset, `claim_status = 1` means a claim was made, and `0` means no claim was made. The model estimates claim occurrence from eight policyholder/vehicle fields. It **does not predict approval or rejection** of a filed claim. Admin review status is stored separately and never determined by the model.

The held-out evaluation from the supplied data gave ROC-AUC 0.641 and average precision 0.102. These results are modest; scores are educational decision support, not reliable insurance decisions. The form shows the model score, and the training report compares thresholds without selecting one automatically.

## Internet hosting

The app currently runs locally. To share it on the public internet, deploy it to a hosting service and configure a persistent database, HTTPS, a unique secret key, and new admin credentials. Do not expose the local demo admin account or development server publicly.
