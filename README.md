# 1. Initialize git
git init

# 2. Stage all files
git add .

# 3. First commit
git commit -m "Initial commit: Phone Addiction Predictor ML app"

# 4. Rename branch to main (standard)
git branch -M main

# 5. Connect to your GitHub repo (create an empty repo on github.com first)
git remote add origin https://github.com/YOUR_USERNAME/PhoneAddictionApp.git

# 6. Push
git push -u origin main