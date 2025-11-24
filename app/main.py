from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.models.schemas import (
    TextProcessRequest, TextProcessResponse,
    CategorizeRequest, CategorizeResponse,
    VisualizeRequest, VisualizeResponse
)
from app.utils.text_processor import TextProcessor
from app.utils.categorizer import Categorizer
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="ThinkClear AI Service", version="1.0.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize processors with llama3.1:latest
text_processor = TextProcessor(model_name="mistral:instruct")
categorizer = Categorizer(model_name="mistral:instruct")

@app.get("/")
async def root():
    return {"message": "ThinkClear AI Service", "status": "running", "model": "mistral:instruct"}
@app.get("/health")
async def health():
    return {"status": "ok", "model": "mistral:instruct"}

@app.post("/api/process", response_model=TextProcessResponse)
async def process_text(request: TextProcessRequest):
    """
    Main endpoint: Clean text, extract keywords, categorize
    """
    try:
        logger.info(f"Processing text: {request.text[:50]}...")
        
        # Step 1: Clean text
        clean_text, insight = text_processor.clean_text(request.text)
        logger.info(f"Cleaned text: {clean_text[:50]}...")
        
        # Step 2: Extract keywords
        keywords = text_processor.extract_keywords(clean_text)
        logger.info(f"Keywords: {keywords}")
        
        # Step 3: Categorize
        category, subcategory, theme, icon = categorizer.categorize(clean_text)
        logger.info(f"Category: {category}, Subcategory: {subcategory}")
        
        return TextProcessResponse(
            cleanText=clean_text,
            keywords=keywords,
            category=category,
            subcategory=subcategory,
            theme=theme,
            icon=icon,
            insight=insight
        )
        
    except Exception as e:
        logger.error(f"Error processing text: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/categorize", response_model=CategorizeResponse)
async def categorize_note(request: CategorizeRequest):
    """
    Categorize a note
    """
    try:
        category, subcategory, _, _ = categorizer.categorize(request.text)
        
        return CategorizeResponse(
            category=category,
            subcategory=subcategory,
            confidence=0.85
        )
    except Exception as e:
        logger.error(f"Error categorizing: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/visualize", response_model=VisualizeResponse)
async def generate_visual(request: VisualizeRequest):
    """
    Generate concept map data
    """
    try:
        visual_data = categorizer.generate_visual_data(
            request.text, 
            request.keywords
        )
        
        return VisualizeResponse(
            nodes=visual_data['nodes'],
            edges=visual_data['edges']
        )
    except Exception as e:
        logger.error(f"Error generating visual: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
