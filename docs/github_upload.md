# Uploading this project to GitHub from the terminal

These steps assume you have Git installed and are logged into GitHub in your browser.

## 1. Unzip and enter the project folder

```bash
unzip MRI-to-PET-Like-Synthesis.zip
cd MRI-to-PET-Like-Synthesis
```

## 2. Initialize Git

```bash
git init
git add .
git commit -m "Initial commit: MRI to PET-like synthesis FYP"
```

## 3. Create an empty GitHub repository

On GitHub:

1. Click **New repository**.
2. Name it something like `MRI-to-PET-Like-Synthesis`.
3. Keep it empty. Do not add a README, license, or `.gitignore` from GitHub, because this ZIP already includes them.
4. Copy the repository URL.

## 4. Connect local folder to GitHub

Replace `YOUR_USERNAME` with your GitHub username:

```bash
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/MRI-to-PET-Like-Synthesis.git
git push -u origin main
```

## 5. For future updates

```bash
git status
git add .
git commit -m "Describe your update"
git push
```

## Optional: use GitHub CLI

If you have the GitHub CLI installed:

```bash
gh repo create MRI-to-PET-Like-Synthesis --public --source=. --remote=origin --push
```

Use `--private` instead of `--public` if you do not want the repository visible to everyone.
