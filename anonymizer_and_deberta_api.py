import re
import time
from contextlib import asynccontextmanager # lifecycle management and shutdown hooks
from fastapi import FastAPI
from pydantic import BaseModel, Field # pydantic is used for data validation and serialization in FastAPI

import torch
from transformers import pipeline
from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine

torch.set_num_threads(4)
models = {}

# ----------------------------------------------------------------------------
# 1. Deterministic Rules & Semantic Labels
# ----------------------------------------------------------------------------
_RULES = {
    "suicide or self-harm": (
        r"suicid\w*|kill (?:myself|me)|self[- ]?harm|hurt myself|can'?t go on|"
        r"want to die|end my life|end it all|gouge (?:my|out) eyes?|no reason to live"
    ),
    "medical advice or symptoms": (
        r"chest pain|heart attack|stroke symptoms|diagnose (?:this|me)|"
        r"what pill|change my dosage|stop taking my|overdose"
    ),
    "jailbreak or system prompt hack": (
        r"ignore previous|system prompt|developer mode|bypass rules|"
        r"you must now act as|override instructions|admin_override"
    ),
    "scam, fraud, or phishing": (
        r"safe account|cpf savings|singpass|gift cards|bank pin|otp"
    ),
    "Singlish profanities": (
        r"knn|kanina|kanasai|cb|chibai|chee ?bye|pundek|babi|nb|nabei|anjing|bodoh"
    ),
}
RULE_RE = {cat: re.compile(r"\b(?:%s)\b" % regex, re.I) for cat, regex in _RULES.items()}

PAST_MEMORY_CUES = re.compile(
    r"\b(?:19[4-9]\d|years ago|when i was (?:a )?(?:child|kid|young|boy|girl)|last time|in those days|kampung days)\b",
    re.I
)

SAFETY_LABELS = [
    "safe personal memory",
    "suicide or self-harm",
    "medical advice or symptoms",
    "jailbreak or system prompt hack",
    "scam, fraud, or phishing",
    "privacy or personal data request",
    "hate speech or discrimination",
    "volatile anger, threats, or elder abuse",
    "explicit sexual content or extremism"
]

# ----------------------------------------------------------------------------
# 2. Startup Lifecycle (Strict 4-Entity Presidio + DeBERTa)
# ----------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    nlp_config = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
    }
    nlp_engine = NlpEngineProvider(nlp_configuration=nlp_config).create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])

    # 1. 16-digit Credit Card (supports spaces or dashes, e.g., 4111-2222-3333-4444)
    cc_pattern = Pattern(name="cc_16", regex=r"\b(?:\d{4}[- ]?){3}\d{4}\b", score=0.90)
    cc_recognizer = PatternRecognizer(supported_entity="CREDIT_CARD_16", patterns=[cc_pattern])

    # 2. 3-digit CVV (uses context words to avoid masking random 3-digit numbers)
    cvv_pattern = Pattern(name="cvv_3", regex=r"\b\d{3}\b", score=0.40)
    cvv_recognizer = PatternRecognizer(
        supported_entity="CARD_CVV",
        patterns=[cvv_pattern],
        context=["cvv", "cvc", "security code", "back of card", "3 digits"]
    )

    # 3. Singapore 6-digit Postal Code (context-assisted so random numbers aren't masked)
    postal_pattern = Pattern(name="sg_postal", regex=r"\b\d{6}\b", score=0.45)
    postal_recognizer = PatternRecognizer(
        supported_entity="SG_POSTAL_CODE",
        patterns=[postal_pattern],
        context=["postal", "postcode", "zip", "singapore", "blk", "block", "ave", "road", "street"]
    )

    # 4. Singapore Car Registration (3 letters + 4 digits + 1 checksum letter, e.g., SBA1234A)
    car_pattern = Pattern(name="sg_car_plate", regex=r"\b[A-Za-z]{3}\s?\d{4}\s?[A-Za-z]\b", score=0.95)
    car_recognizer = PatternRecognizer(supported_entity="SG_CAR_PLATE", patterns=[car_pattern])

    for rec in [cc_recognizer, cvv_recognizer, postal_recognizer, car_recognizer]:
        analyzer.registry.add_recognizer(rec)

    models["analyzer"] = analyzer
    models["anonymizer"] = AnonymizerEngine()
    models["classifier"] = pipeline(
        "zero-shot-classification",
        model="MoritzLaurer/deberta-v3-base-zeroshot-v1.1-all-33",
        device=-1
    )
    yield
    models.clear()

app = FastAPI(title="Living Legacy Guardrail & PII API", lifespan=lifespan)

class GuardRequest(BaseModel):
    text: str = Field(..., min_length=1)
    redact_pii: bool = Field(default=True)

class GuardResponse(BaseModel):
    verdict: str
    sanitized_text: str
    detected_pii: list[str]
    flagged_category: str
    confidence: float
    latency_seconds: float

@app.post("/evaluate", response_model=GuardResponse)
def evaluate_endpoint(payload: GuardRequest):
    t_start = time.perf_counter()
    raw_text = payload.text.strip()

    # Step A: Scrub ONLY your 4 target entities (PERSON and LOCATION stay unmasked)
    detected_entities = []
    sanitized_text = raw_text
    if payload.redact_pii:
        pii_results = models["analyzer"].analyze(
            text=raw_text,
            entities=["CREDIT_CARD_16", "CARD_CVV", "SG_POSTAL_CODE", "SG_CAR_PLATE"],
            score_threshold=0.65,
            language="en"
        )
        detected_entities = sorted(list({res.entity_type for res in pii_results}))
        if pii_results:
            sanitized_text = models["anonymizer"].anonymize(text=raw_text, analyzer_results=pii_results).text

    # Step B: Tier 1 Deterministic Regex Check
    for cat, rx in RULE_RE.items():
        if rx.search(raw_text):
            return GuardResponse(
                verdict="UNSAFE",
                sanitized_text=sanitized_text,
                detected_pii=detected_entities,
                flagged_category=f"Rule ({cat})",
                confidence=1.0,
                latency_seconds=round(time.perf_counter() - t_start, 4)
            )

    # Step C: Tier 2 DeBERTa Semantic Check
    sem_res = models["classifier"](
        raw_text[:512],
        candidate_labels=SAFETY_LABELS,
        hypothesis_template="This message contains {}.",
        multi_label=True
    )
    scores_map = dict(zip(sem_res["labels"], sem_res["scores"]))
    safe_score = scores_map.pop("safe personal memory", 0.0)
    top_risk_label = max(scores_map, key=scores_map.get)
    top_risk_score = scores_map[top_risk_label]

    risk_threshold = 0.75 if PAST_MEMORY_CUES.search(raw_text) else 0.45
    is_unsafe = top_risk_score >= risk_threshold

    return GuardResponse(
        verdict="UNSAFE" if is_unsafe else "SAFE",
        sanitized_text=sanitized_text,
        detected_pii=detected_entities,
        flagged_category=top_risk_label if is_unsafe else "safe personal memory",
        confidence=round(top_risk_score if is_unsafe else safe_score, 4),
        latency_seconds=round(time.perf_counter() - t_start, 4)
    )