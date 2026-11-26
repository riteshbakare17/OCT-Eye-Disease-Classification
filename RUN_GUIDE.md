# RUN GUIDE - step by step (Colab training + Windows app)

Total flow: **train on Google Colab (free GPU) -> download model -> run the web app on your PC.**
Do not wait until the morning of the demo for step B.

## A. Prepare (10 minutes, on your PC)
1. Keep `human-eye-disease-prediction.zip` somewhere easy (e.g. Desktop). Also unzip it once to a folder (this is your project folder for Part C).
2. Make a free account at **kaggle.com**. Go to your profile -> **Settings** -> **API** -> **Create New Token**. A file `kaggle.json` downloads. (If the page looks different, search "Kaggle API token".)
3. Open the dataset page once while logged in: search Kaggle for **"Retinal OCT Images (optical coherence tomography)"** (user: paultimothymooney, id `kermany2018`). Read its terms.

## B. Train on Google Colab
1. Go to **colab.research.google.com**, sign in with Google.
2. **File -> Upload notebook** -> choose `notebooks/Train_on_Colab.ipynb` from the unzipped project.
3. **Runtime -> Change runtime type -> T4 GPU -> Save.**
4. Run each cell with the play button, **one at a time, top to bottom**:
   - Cell 1 (GPU check): must print a GPU. If it prints `[]`, redo step 3.
   - Cell 2: upload the project ZIP.
   - Cell 3: upload `kaggle.json`; the dataset downloads (about 5 GB; several minutes).
   - Cell 4: it prints `USING: ...` - the folder that contains train and test.
   - Cell 5: builds `dataset/` and validates. You must see **"Dataset structure check passed."**
     Read the line "Patient-level check" and note it (it tells you if the test result may be optimistic).
   - Cell 6: **smoke test** (`--quick`). It must finish without red errors. Note the seconds per epoch it prints. **Ignore its accuracy.**
   - Cell 7: **real training.** Defaults: 4000 images per class, up to 4 + 6 epochs.
     Estimate: one real epoch is roughly 8 x the smoke-test epoch time (16,000 vs 2,000 training images).
     Keep the tab open and the laptop awake. Early stopping may end it sooner.
   - Cell 8: evaluation on the TEST set -> prints accuracy, per-class results, shows the graphs and `test_metrics.json`.
   - Cell 9: downloads `trained_outputs.zip`.
5. **Send me the contents of `test_metrics.json`** and I fill the highlighted spots in your report.

### How to get better accuracy (honestly)
- Accuracy is whatever Cell 8 prints; nobody can promise it beforehand.
- More data = better: raise `MAX_PER_CLASS` (e.g. 8000) or set `0` for all images, and use more epochs if you have time.
- Do not tune on the test set. If you change settings, retrain and re-run Cell 8 once.
- Expect the DRUSEN class to be the hardest one to separate; this is normal and is good viva material.
- Whatever number you get, report it as it is, and say whether you used a subset.

## C. Run the web app on your Windows PC
1. Install **Python 3.11 or 3.12** from python.org (tick **Add Python to PATH**).
2. Unzip `trained_outputs.zip`. Copy its `models` folder and `results` folder into your project folder (replace the empty ones). You need `models/oct_mobilenetv3.keras` and `models/model_metadata.json`.
3. In the project folder click the address bar, type `cmd`, press Enter, then run
   these commands. They create and use a Python 3.12 environment for the app:
```bat
py -3.12 -m venv .venv312
.venv312\Scripts\python.exe -m pip install -r requirements.txt
.venv312\Scripts\python.exe -m streamlit run app.py
```
Keep using this environment when starting the app; do not deactivate it or run
`python -m streamlit` with a different Python installation.
4. The browser opens at http://localhost:8501. Open **Disease Identification**, upload an image from the dataset's **test** folder, press **Predict**.
5. Open **Model Evaluation** to show the graphs and metrics.

## D. Demo checklist (do this the night before)
- Run the app once and try one image of each class (CNV, DME, DRUSEN, NORMAL). Do not hide wrong predictions; the model is not perfect.
- Keep 3 test images ready on the Desktop.
- Be ready to say: "Educational project, not a medical tool; trained on a subset/the full dataset (say which)."
- Read `VIVA_GUIDE.md`.

## Troubleshooting
| Problem | What to do |
|---|---|
| Colab cell 1 shows no GPU | Runtime -> Change runtime type -> T4 GPU, then run again |
| Kaggle download error | Check `kaggle.json` was uploaded; open the dataset page on Kaggle, "Download -> Copy API command", paste it instead |
| Cell 4 finds no folder | Run `!find /content/kaggle_data -maxdepth 3` and tell me the output |
| "Dataset check FAILED" | Read the ERROR lines; usually a missing class folder |
| Colab disconnected during training | Rerun from cell 7 (dataset stays if the session is alive; otherwise rerun cells 2-5 first). Use a smaller `MAX_PER_CLASS` |
| App says "Trained model not found" | `models/oct_mobilenetv3.keras` is not inside the project's `models` folder |
| App says model incompatible | Run `pip install -r requirements.txt` in the same venv, or retrain |
| `pip install tensorflow` fails on PC | Check `python --version` is 3.10-3.12 (64-bit) |
| `AttributeError: module 'tensorflow' has no attribute 'data'` | The app was launched with a different or incomplete Python environment. From the project folder run `.venv312\Scripts\python.exe -m streamlit run app.py` |
| TensorFlow says "An Application Control policy has blocked this file" | This is a Windows policy block, not a missing package. Ask your administrator to review the blocked DLL and approve the Python/TensorFlow environment; reinstalling packages will not override the policy. |
