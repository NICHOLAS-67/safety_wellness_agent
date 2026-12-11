# safety_wellness_agent
A safety wellness agent for CareBot

I created an API for the anonymizer and DeBerta V3 model, which uses Natural Language Inference (NLI) 
and deterministic protocols and semantic searches.

The API is created via FastAPI and Uvicorn, with port 8000 through https://127.0.0.1:8000/docs 
local host.

Code 200 and 422 responses were returned for POST requests with successful execution and
empty Unprocessable Entity due to the lack of PII entities (name, car registration, postal code, etc.)

The anonymizer is deployed through Presidio Analyzer to mask names and locations, and the schemas 
are implemented via Pydantic to generate JSON responses for each request. 
