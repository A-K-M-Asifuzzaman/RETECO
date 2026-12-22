# Running the RETECO Phase 2C notebooks on your Kaggle account

Thank you for contributing compute. This page says exactly what to run, what you will need, and what to send back. It should take a few minutes of your time per notebook. The GPU work itself runs unattended.

## What you will not be asked for

You never need to share your Kaggle password, API token (`kaggle.json`) or any other key. The notebooks need no secrets at all, because the code (GitHub), the data and the models (Hugging Face) are all public. If anyone asks you for a credential in connection with this project, decline.

## Before you start

- **A Kaggle account with phone verification.** Kaggle requires it for GPU and internet access.
- **GPU quota:**
  - Only the pilot is planned for now. It uses at most 3.5 GPU-hours of your quota, and is designed to use under 3. Anything after it is asked for separately.
  - A GPU T4 x2 run counts against the quota at about two GPU-hours per hour of running time, because it uses two GPUs.
  - You can see your remaining quota on your Kaggle profile, under Settings or Quotas.
- **Before the first run, please confirm three things to Asif in writing** (a message is enough):
  1. your account is phone-verified, and GPU T4 x2 with Internet On is available to you;
  2. how many GPU-hours you have left this week;
  3. that you agree to share the notebook outputs with Asif (as a viewer share, or by sending the files).
- **The pilot stops itself.** It ends after about 70 minutes of running time, whatever happens, so the whole session stays under 80 minutes.
- **Wait for the go-ahead.** Asif tells you when to start and which notebook to run. Please don't run a later notebook before you're asked to: each one depends on results being checked first.

## Running one notebook (web browser, no tools needed)

1. Download the notebook file Asif sends you, for example `reteco-p2c-pilot.ipynb`. It is also in the repository under `notebooks/kaggle/<name>/`.
2. On kaggle.com, go to **Create**, then **New Notebook**.
3. In the notebook editor, open **File** and choose **Import Notebook**. Upload the `.ipynb` file.
4. Rename the notebook to exactly the file name without `.ipynb` (for example `reteco-p2c-pilot`).
5. In the right-hand **Settings** panel:
   - **Accelerator:** GPU T4 x2.
   - **Internet:** On.
   - **Persistence:** none needed.
6. **Only for `reteco-p2c-eval` and `reteco-p2c-j1`:**
   - Click **Add Input**, then **Your Work**, or search **Notebooks**.
   - Add the output of your finished `reteco-p2c-gen` notebook.
7. **Just before you start, read your GPU quota**, with the date and time: hours used, hours remaining, and when it refreshes.
   - In the browser: your quota display on Kaggle.
   - Or, if you already use the Kaggle command-line tool on your own computer: `kaggle quota` (read-only; your token stays on your machine).
   - **Do not start if fewer than 3.5 GPU-hours remain, or if the refresh time falls within the next 2 hours.** Tell Asif instead.
8. Click **Save Version**, choose **Save & Run All (Commit)**, and confirm.
   - The run continues on Kaggle's servers. You can close the browser.
   - The pilot takes at most about 80 minutes.
   - Please don't edit the code cell. It checks that it runs the exact approved code and data, and stops if anything differs.

## When it finishes

Do one of these:
- **Share the notebook (preferred):** on the notebook page, click **Share** and add the Kaggle user `asifzaman2743` as a viewer. Asif can then download the output directly.
- **Send the output:** open the notebook's **Output** tab, download everything, and send the archive to Asif.

Also send Asif three things:
- your quota reading (used, remaining, refresh time) **before** the run (step 7) and again **after** it has finished, each with its date and time. Only these numbers are needed. They show what the run really cost your quota;
- the `wall_hours` and `estimated_charged_gpu_hours` values from `out/session_meta.json`;
- whether the run ended as Complete or Error.

If a run shows **Error**, please don't rerun it. Send the log, from the notebook's **Logs** tab, and Asif decides what happens next.

## Optional: command-line instead of the browser

Only if you already use the Kaggle command-line tool on your own computer.
- Your token stays in your own `~/.kaggle/kaggle.json`. Never send it to anyone.
- In `kernel-metadata.json`, set `"id"` to `<your-username>/<notebook-name>`, and in `kernel_sources` replace the username part the same way. Asif can also prepare these files with your username already filled in.
- Then run `kaggle kernels push -p notebooks/kaggle/<notebook-name>`.

## What the notebooks do

**Steps in each notebook:**
1. Install pinned packages.
2. Download the public RETECO **training** files and document collection. Development and test files are never downloaded; the notebook stops if any appear.
3. Check every file against a list of SHA-256 hashes.
4. Clone the public RETECO repository at one fixed commit.
5. Run public open-weight language models to write and grade answers.

**Not done:** nothing is uploaded anywhere, and no account other than yours is used.

**Credit:** the compute you contribute is acknowledged in the paper if you agree.
