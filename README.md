# AI Subject Chatbot

## Run (Windows, VS Code terminal, inside this folder)
    python -m venv venv
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    Copy-Item .env.example .env      (then add your Groq API key in .env)
    python test_bot.py
    streamlit run app.py

## Add more material
Put notes (PDF or Word) in the `docs` folder and restart the app.
Keep the word "Syllabus" in the syllabus file name.
