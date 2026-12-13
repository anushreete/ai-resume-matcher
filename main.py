import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY is missing in .env")

client = genai.Client(api_key=api_key)
app = FastAPI(title="AI Resume Analyzer API")

class AnalyzeRequest(BaseModel):
    resume_text: str
    job_description: str

class AnalysisResult(BaseModel):
    match_score: int
    matched_skills: list[str]
    missing_skills: list[str]
    summary: str

@app.get("/")
def health_check():
    return {"status": "running", "message": "AI Resume Analyzer is ready"}

@app.post("/analyze", response_model=AnalysisResult)
def analyze_resume(data: AnalyzeRequest):
    prompt = f"""
    Compare this resume against the job description and return a realistic fit assessment.

    Resume:
    {data.resume_text}

    Job Description:
    {data.job_description}
    """

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=AnalysisResult,
                temperature=0.2,
            ),
        )
        return AnalysisResult.model_validate_json(response.text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"AI analysis failed: {exc}")
