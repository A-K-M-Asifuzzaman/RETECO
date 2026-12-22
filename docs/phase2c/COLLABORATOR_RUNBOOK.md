# Running the RETECO Phase 2C notebooks on your Kaggle account

Thank you for contributing compute. This page says exactly what to run, what you will need, and what to send back. It should take a few minutes of your time per notebook. The GPU work itself runs unattended.

## What you will not be asked for

You never need to share your Kaggle password, API token (`kaggle.json`) or any other key. The notebooks need no secrets at all, because the code (GitHub), the data and the models (Hugging Face) are all public. If anyone asks you for a credential in connection with this project, decline.

## Before you start

- **A Kaggle account with phone verification.** Kaggle requires it for GPU and internet access.
- **GPU quota:**
  - Only the pilot is planned for now. Please have at least 3.5 GPU-hours left. Anything after the pilot is asked for separately.
  - It will probably use about 1 to 1.75 GPU-hours. On Asif's account, a GPU T4 x2 run was charged about one GPU-hour per hour of running time.
  - The 3.5 leaves room in case Kaggle counts both GPUs, which would double the charge. Kaggle decides the exact figure, so we can't promise it.
  - You can see your remaining quota on your Kaggle profile, under Settings or Quotas.
- **Before the first run, please confirm four things to Asif in writing** (a message is enough):
  1. your account is phone-verified, and GPU T4 x2 with Internet On is available to you;
  2. how many GPU-hours you have left this week;
  3. that you agree to run the pilot on your own account;
  4. that you agree to share the notebook outputs with Asif (as a viewer share, or by sending the files).
- **The pilot stops itself.** It ends its work after at most 87 minutes. The whole session should be over within about 100 minutes, and a separate timer is set to force an exit at about 105. If it is still running after 110 minutes, please stop it yourself (open the notebook's running version and choose **Cancel Run**) and tell Asif.
- **Wait for the go-ahead.** Asif tells you when to start and which notebook to run. Please don't run a later notebook before you're asked to: each one depends on results being checked first.

## Running one notebook (web browser, no tools needed)

**Shortcut for the pilot:** while signed in to Kaggle, open [this import link](https://www.kaggle.com/kernels/welcome?src=https://github.com/A-K-M-Asifuzzaman/RETECO/blob/a88869ba703e4d98fac2ab5001204d199d421f3d/notebooks/kaggle/reteco-p2c-pilot/reteco-p2c-pilot.ipynb). It loads the approved notebook, and you can go straight to step 4.

1. Download the notebook file Asif sends you, for example `reteco-p2c-pilot.ipynb`. It is also in the repository under `notebooks/kaggle/<name>/`.
2. On kaggle.com, go to **Create**, then **New Notebook**.
3. In the notebook editor, open **File** and choose **Import Notebook**. Upload the `.ipynb` file.
4. Rename the notebook to exactly the file name without `.ipynb` (for example `reteco-p2c-pilot`).
5. **Read your GPU quota now, before you turn the GPU on**, with the date and time: hours used, hours remaining, and when it refreshes.
   - In the browser: your quota display on Kaggle.
   - Or, if you already use the Kaggle command-line tool on your own computer: `kaggle quota` (read-only; your token stays on your machine).
   - **Do not start if fewer than 3.5 GPU-hours remain, or if the refresh time falls within the next 2 hours.** Tell Asif instead.
6. In the right-hand **Settings** panel:
   - **Accelerator:** GPU T4 x2.
   - **Internet:** On.
   - **Persistence:** none needed.
7. **Only for `reteco-p2c-eval` and `reteco-p2c-j1`:**
   - Click **Add Input**, then **Your Work**, or search **Notebooks**.
   - Add the output of your finished `reteco-p2c-gen` notebook.
8. **Don't run the cell in the editor.** With the GPU on, the editor has its own session, which uses your quota and which the notebook's timer does not control.
9. Click **Save Version**, choose **Save & Run All (Commit)**, and confirm.
   - The run continues on Kaggle's servers.
   - Then stop the editor session (the power button, **Stop session**) if one is running, and close the browser.
   - The pilot takes roughly 75 to 100 minutes.
   - Please don't edit the code cell. It checks that it runs the exact approved code and data, and stops if anything differs.

## When it finishes

Do one of these:
- **Share the notebook (preferred):** on the notebook page, click **Share** and add the Kaggle user `asifzaman2743` as a viewer. Asif can then download the output directly.
- **Send the output:** open the notebook's **Output** tab, download everything, and send the archive to Asif.

Also send Asif these three things:
- your quota reading (used, remaining, refresh time) **before** the run (step 5) and again **after** it has finished, each with its date and time. Only these numbers are needed. They show what the run really cost your quota;
- the `complete`, `wall_hours` and `estimated_charged_gpu_hours` values from `out/session_meta.json`;
- whether Kaggle shows the run as Complete or Error. Kaggle can show Complete even when the pilot ran out of time, so the `complete` value above matters more.

If a run shows **Error**, or `complete` is `false`, please don't rerun it. Send the log, from the notebook's **Logs** tab, and Asif decides what happens next.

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
